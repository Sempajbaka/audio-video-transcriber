"""CLI этапа 1: файл → ffprobe → ffmpeg → VAD → GigaAM → TXT + внутренний JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .asr.base import AudioWindow
from .asr.gigam_onnx import GigaamOnnxAdapter
from .config import JOBS_DIR, MediaError, MemoryProfile, detect_memory_profile, set_offline_env
from .media import PcmSource, SAMPLE_RATE, decode_to_pcm_cache, probe
from .vad import Vad

STAGE = 1


def sha256(path: Path, limit_mb: int = 512) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
        return h.hexdigest()


def _build_transcript(results, subwins, wlabels):
    """Итоговый текст + метки спикеров (для job.json).

    Без диаризации — прежний текст. С диаризацией: спикер каждого слова —
    ближайшее под-окно по таймкоду слова; сегмент с одним спикером сохраняет
    исходный текст с пунктуацией, смешанный режется на реплики по словам
    (пробел вместо части пунктуации — известное ограничение). Метки
    перенумеровываются по порядку появления («Спикер 1», «Спикер 2», …).
    Возвращает (text, seg_speakers | None, word_speakers | None).
    """
    if not subwins:
        text = "\n".join(r.segments[0].text for r in results if r.segments and r.segments[0].text)
        return text, None, None

    from .diarize import speaker_for_time

    raw_seen: dict[int, int] = {}

    def relabel(raw: int) -> int:
        if raw not in raw_seen:
            raw_seen[raw] = len(raw_seen)
        return raw_seen[raw]

    text_lines: list[str] = []
    seg_speakers: list[int] = []
    word_speakers: list[int] = []
    prev = None
    for r in results:
        for seg in r.segments:
            ws = [relabel(speaker_for_time((w.start_ms + w.end_ms) / 2000.0, subwins, wlabels))
                  for w in seg.words]
            word_speakers.extend(ws)
            if not seg.text:
                seg_speakers.append(ws[0] if ws else 0)
                continue
            if len(set(ws)) <= 1:
                spk = ws[0] if ws else 0
                seg_speakers.append(spk)
                if spk != prev:
                    text_lines.append(f"[Спикер {spk + 1}] {seg.text}")
                else:
                    text_lines.append(seg.text)
                prev = spk
                continue
            counts: dict[int, int] = {}
            for spk in ws:
                counts[spk] = counts.get(spk, 0) + 1
            seg_speakers.append(max(counts, key=counts.get))
            runs: list[tuple[int, list[str]]] = []
            cur, buf = ws[0], []
            for w, spk in zip(seg.words, ws):
                if spk != cur and buf:
                    runs.append((cur, buf))
                    buf = []
                    cur = spk
                buf.append(w.text)
            if buf:
                runs.append((cur, buf))
            for spk, buf in runs:
                text_lines.append(f"[Спикер {spk + 1}] " + " ".join(buf))
            prev = runs[-1][0]
    return "\n".join(text_lines), seg_speakers, word_speakers


def transcribe_file(
    src: str | Path,
    out_txt: str | Path | None = None,
    out_json: str | Path | None = None,
    *,
    variant: str = "gigaam-v3-e2e-rnnt",
    quantization: str | None = None,
    allow_download: bool = False,
    keep_pcm: bool = False,
    vad_params=None,
    progress=None,
    diarize: bool = False,
    num_speakers: int | None = None,
) -> dict:
    """Полный конвейер. Возвращает job-словарь; TXT/JSON пишет, если заданы пути.

    progress(stage: str, pct: float) — необязательный колбэк для GUI (0..1).
    diarize=True — офлайн-разделение по спикерам (diarize.py, CAM++ ONNX);
    num_speakers=N — фиксированное число спикеров (None — авто по силуэту).
    Спикер привязывается к каждому слову по таймкодам, TXT — с префиксами
    [Спикер N] при смене говорящего.
    """
    import numpy as np

    src = Path(src)
    if not allow_download:
        set_offline_env()
    job_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{src.stem[:40]}"
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    log = {"job_id": job_id, "stage": STAGE, "events": []}

    def _prog(stage: str, pct: float) -> None:
        if progress is not None:
            try:
                progress(stage, float(pct))
            except Exception:
                pass

    def ev(kind: str, **kw) -> None:
        log["events"].append({"t": round(time.perf_counter(), 3), "kind": kind, **kw})

    try:
        ev("probe:start")
        _prog("Проверка файла", 0.02)
        info = probe(src)
        ev("probe:done", container=info.container, duration_s=info.duration_s,
           chosen_stream=info.chosen_stream, language=info.language, codec=info.codec)
        _prog("Проверка файла", 0.05)
        pcm_cache = job_dir / "audio_16k.pcm"
        ev("decode:start")
        expected_samples = max(1, int((info.duration_s or 0) * SAMPLE_RATE))

        def _decode_chunk(total_samples: int) -> None:
            frac = min(1.0, total_samples / expected_samples) if expected_samples > 1 else 0.0
            _prog("Декодирование аудио", 0.05 + 0.11 * frac)

        n_samples = decode_to_pcm_cache(src, pcm_cache, info.chosen_stream, on_chunk=_decode_chunk)
        ev("decode:done", samples=n_samples, seconds=round(n_samples / SAMPLE_RATE, 2))
        _prog("Декодирование аудио", 0.16)
        source = PcmSource(pcm_cache, n_samples)

        vad = Vad(vad_params)
        _prog("Поиск речи", 0.18)
        ev("vad:start")
        # VAD работает по whole-wave float32 (до 3 ч ≈ 172 МБ — приемлемо);
        # длиннее — обработка блоками выполняется в этапе 6.
        wave = source.window(0.0, n_samples / SAMPLE_RATE)
        segs = vad.segment(wave)
        del wave
        ev("vad:done", segments=[(round(s.start_s, 3), round(s.end_s, 3)) for s in segs][:500],
           n_segments=len(segs))
        _prog("Поиск речи", 0.24)

        subwins, wlabels, ddiag = [], [], {}
        if diarize:
            from .diarize import diarize_windows
            ev("diarize:start")
            subwins, wlabels, ddiag = diarize_windows(
                [s.start_s for s in segs], [s.end_s for s in segs],
                lambda a, b: source.window(a, b),
                num_speakers=num_speakers,
                progress=lambda st, p: _prog(st, 0.24 + 0.06 * min(max(p, 0.0), 1.0)))
            ev("diarize:done", **{k: v for k, v in ddiag.items() if k != "model"})
            _prog("Разделение по спикерам", 0.30)

        load_lo, asr_lo = (0.30, 0.33) if diarize else (0.26, 0.30)
        adapter = GigaamOnnxAdapter(variant=variant, quantization=quantization,
                                    allow_download=allow_download)
        ev("model:load", variant=variant, quantization=quantization)
        _prog("Загрузка модели", load_lo)
        adapter.load()
        ev("model:ready")
        _prog("Загрузка модели", asr_lo)

        total_speech = sum(max(s.end_s - s.start_s, 0.001) for s in segs) or 1.0
        done_speech = 0.0
        results = []
        for i, s in enumerate(segs):
            pcm_win = source.window(s.start_s, s.end_s)
            if pcm_win.size == 0:
                continue
            window = AudioWindow(pcm=pcm_win, start_s=s.start_s, end_s=s.end_s,
                                 source_path=str(src))
            res = adapter.transcribe(window)
            results.append(res)
            done_speech += max(s.end_s - s.start_s, 0.001)
            _prog("Распознавание речи", asr_lo + (0.96 - asr_lo) * min(1.0, done_speech / total_speech))
            ev("asr:segment", i=i, start=s.start_s, end=s.end_s,
               text=res.segments[0].text if res.segments else "", latency_s=round(res.latency_s, 3))

        _prog("Запись результата", 0.98)
        text, seg_speakers, word_speakers = _build_transcript(results, subwins, wlabels)

        seg_iter = [(r, seg) for r in results for seg in r.segments]
        seg_entries = []
        wsi = 0  # word_speakers — глобальный список по всем словам во всех сегментах
        for si, (r, seg) in enumerate(seg_iter):
            words = []
            for w in seg.words:
                spk = word_speakers[wsi] if word_speakers is not None else None
                wsi += 1
                words.append({"t": w.text, "s": w.start_ms, "e": w.end_ms, "score": w.score,
                              "speaker": spk})
            seg_entries.append({
                "start_ms": seg.start_ms, "end_ms": seg.end_ms, "text": seg.text,
                "speaker": (seg_speakers[si] if seg_speakers is not None else None),
                "words": words,
            })

        clips = None
        if diarize and subwins and word_speakers and out_txt:
            from .clips import export_speaker_clips
            word_items = [(w.start_ms, w.end_ms, word_speakers[wsi])
                          for wsi, (r, seg) in enumerate(seg_iter) for w in seg.words]
            clips = export_speaker_clips(word_items, lambda a, b: source.window(a, b),
                                         Path(out_txt).parent, Path(out_txt).stem)
        job = {
            "job_id": job_id,
            "input": {
                "path": str(src.resolve()), "size_bytes": src.stat().st_size,
                "sha256": sha256(src), "container": info.container,
                "duration_s": info.duration_s, "audio_codec": info.codec,
                "language_tag": info.language,
            },
            "params": {
                "asr_variant": variant, "quantization": quantization,
                "vad": vad_params.__dict__ if vad_params else "defaults",
                "sample_rate": SAMPLE_RATE, "memory_profile": detect_memory_profile().value,
            },
            "model": {
                "model_id": results[0].model_id if results else variant,
                "checkpoint": results[0].checkpoint if results else f"onnx-asr:{variant}",
                "quantization": results[0].quantization if results else (quantization or "fp16/fp32 (порт)"),
                "confidence_meaning": results[0].confidence_meaning if results else "",
            },
            "transcript": text,
            "diarization": {
                "enabled": bool(subwins),
                **({"num_speakers": len(set(seg_speakers)), **ddiag} if seg_speakers else {}),
                **({"clips": clips} if clips else {}),
            },
            "segments": seg_entries,
            "timings": {
                "asr_total_s": round(sum(r.latency_s for r in results), 3),
                "audio_s": round(info.duration_s, 2),
                "rtf": round(sum(r.latency_s for r in results) / max(info.duration_s, 1e-6), 4),
            },
            "log": log["events"],
        }

        if out_txt:
            Path(out_txt).write_text(text, encoding="utf-8")
        if out_json:
            Path(out_json).write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        _prog("Готово", 1.0)
        return job
    finally:
        try:
            source.close()  # noqa
        except Exception:
            pass
        if not keep_pcm:
            shutil.rmtree(job_dir, ignore_errors=True)


def _install_sigterm_handler() -> None:
    """SIGTERM (macOS-отмена) / SIGBREAK (Windows CTRL_BREAK из GUI) → KeyboardInterrupt → finally чистит temp."""
    import signal

    def handler(signum, frame):
        raise KeyboardInterrupt()

    for signame in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        sigval = getattr(signal, signame, None)
        if sigval is None:
            continue
        try:
            signal.signal(sigval, handler)
        except (ValueError, OSError):
            pass  # не в главном потоке / платформа без поддержки


def sweep_stale_jobs(max_age_s: float = 24 * 3600) -> int:
    """Уборка осиротевших PCM/каталогов заданий старше max_age_s (например, после SIGKILL)."""
    import shutil

    removed = 0
    if not JOBS_DIR.exists():
        return 0
    now = time.time()
    for job_dir in JOBS_DIR.iterdir():
        if not job_dir.is_dir():
            continue
        pcm = job_dir / "audio_16k.pcm"
        stale_marker = pcm.stat().st_mtime if pcm.exists() else job_dir.stat().st_mtime
        if now - stale_marker > max_age_s:
            shutil.rmtree(job_dir, ignore_errors=True)
            removed += 1
    return removed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="transcribe",
        description="Локальный транскрибатор: аудио/видео → русская транскрипция TXT (этап 1).",
    )
    ap.add_argument("input", help="путь к аудио/видео")
    ap.add_argument("-o", "--out", help="путь к итоговому TXT (по умолчанию <input>.txt)")
    ap.add_argument("--json", help="путь к внутреннему job-JSON")
    ap.add_argument("--model", default="gigaam-v3-e2e-rnnt",
                    choices=["gigaam-v3-e2e-rnnt", "gigaam-v3-e2e-ctc", "gigaam-v3-rnnt"])
    ap.add_argument("--quantization", default="int8", choices=["int8"],
                    help="int8 — рекомендованные лёгкие веса (паритет подтверждён); fp16/fp32 — уберите флаг выбора")
    ap.add_argument("--download", action="store_true",
                    help="разрешить однократную загрузку весов (иначе — только локальные)")
    ap.add_argument("--keep-pcm", action="store_true", help="не удалять PCM-кеш задания")
    ap.add_argument("--progress-json", action="store_true",
                    help="печатать прогресс JSON-строками {stage, pct} в stdout (для GUI)")
    ap.add_argument("--diarize", action="store_true",
                    help="разделение по спикерам (офлайн, CAM++ ONNX; [Спикер N] в TXT)")
    ap.add_argument("--num-speakers", type=int, default=0,
                    help="число спикеров (0 — определить автоматически)")
    args = ap.parse_args(argv)

    out_txt = Path(args.out) if args.out else Path(args.input).with_suffix(".txt")
    out_json = Path(args.json) if args.json else out_txt.with_suffix(".job.json")
    _install_sigterm_handler()
    sweep_stale_jobs()
    if not args.download:
        set_offline_env()
    progress = None
    if args.progress_json:
        def progress(stage: str, pct: float) -> None:  # noqa: F811 — замыкание для GUI
            print(json.dumps({"stage": stage, "pct": round(pct, 3)}, ensure_ascii=False), flush=True)
    try:
        job = transcribe_file(args.input, out_txt, out_json,
                              variant=args.model, quantization=args.quantization,
                              allow_download=args.download, keep_pcm=args.keep_pcm,
                              progress=progress,
                              diarize=args.diarize,
                              num_speakers=(args.num_speakers or None))
    except MediaError as e:
        print(f"[ошибка] {e}", file=sys.stderr)
        return 2
    except MemoryError:
        print("[ошибка] Недостаточно памяти для выбранных моделей. "
              "Пользовательский файл не тронут; попробуйте профиль с меньшим числом моделей "
              "(на 8 ГБ — строго одна ASR).", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("[отменено] временные файлы удалены", file=sys.stderr)
        return 130
    print(f"OK: {out_txt}")
    print(f"RTF={job['timings']['rtf']}  ASR={job['timings']['asr_total_s']}с  "
          f"аудио={job['timings']['audio_s']}с  сегментов={len(job['segments'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
