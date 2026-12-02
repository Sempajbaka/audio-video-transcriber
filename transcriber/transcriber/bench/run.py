"""Этап 2: воспроизводимый замер WER/CER и критических классов на корпусе.

Запуск:
  python -m transcriber.bench.run --manifest corpus/manifest.json \
      --models gigaam-v3-e2e-rnnt,gigaam-v3-rnnt --out bench_results/run01 \
      [--limit N] [--quantization int8] [--split test]

Выход: results.csv, results.json, REPORT.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import jiwer
import numpy as np

from ..asr.base import AsrResult, AudioWindow
from ..asr.gigam_onnx import GigaamOnnxAdapter
from ..config import PROJECT_ROOT
from .align_utils import lev_ops, wer_parts
from .normalize import merge_number_sequences, normalize_verbatim

NEGATIONS = {"не", "ни", "нет", "без", "нельзя", "никогда", "ничего", "никто", "никак", "нигде"}


@dataclass
class Utterance:
    uid: str
    path: Path
    ref_text: str
    duration_s: float
    split: str


@dataclass
class RunRow:
    model: str
    uid: str
    wer: float
    cer: float
    subs: int = 0
    dels: int = 0
    ins: int = 0
    hits: int = 0
    cer_subs: int = 0
    cer_dels: int = 0
    cer_ins: int = 0
    cer_hits: int = 0
    neg_total: int = 0
    neg_ok: int = 0
    num_total: int = 0
    num_ok: int = 0
    latency_s: float = 0.0
    mean_logprob: float | None = None
    hyp_text: str = ""
    ref_toks: str = ""


def load_manifest(path: Path, split: str, limit: int | None) -> list[Utterance]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    data = doc["utterances"] if isinstance(doc, dict) else doc
    items = [u for u in data if u.get("split") == split]
    if limit:
        items = items[:limit]
    return [Utterance(uid=u["id"], path=Path(u["path"]), ref_text=u["ref"],
                      duration_s=float(u.get("duration_s", 0)), split=split) for u in items]


def align_stats(ref_toks: list[str], hyp_toks: list[str]) -> dict:
    """Точный WER (послова) и CER (посимвольно) через Левенштейн-выравнивание."""
    subs, dels, ins, hits = wer_parts(ref_toks, hyp_toks)
    wer = (subs + dels + ins) / max(hits + subs + dels, 1)
    ref_chars = [ch for w in ref_toks for ch in w if not ch.isspace()]
    hyp_chars = [ch for w in hyp_toks for ch in w if not ch.isspace()]
    csubs, cdels, cins, chits = wer_parts(ref_chars, hyp_chars)
    return {
        "wer": wer, "cer": (csubs + cdels + cins) / max(chits + csubs + cdels, 1),
        "subs": subs, "dels": dels, "ins": ins, "hits": hits,
        "cer_subs": csubs, "cer_dels": cdels, "cer_ins": cins, "cer_hits": chits,
    }


def critical_on_alignment(ref_toks: list[str], hyp_toks: list[str]) -> tuple[int, int, int, int]:
    """Отрицания и числа: считаем по точному Левенштейн-выравниванию."""
    neg_t = neg_ok = num_t = num_ok = 0
    for tag, i, j in lev_ops(ref_toks, hyp_toks):
        if i is None:
            continue
        r = ref_toks[i]
        h = hyp_toks[j] if j is not None else None
        is_neg = r in NEGATIONS
        is_num = any(ch.isdigit() for ch in r)
        if is_neg:
            neg_t += 1
            if h == r:
                neg_ok += 1
        if is_num:
            num_t += 1
            if h == r:
                num_ok += 1
    return neg_t, neg_ok, num_t, num_ok


def run_model(model_name: str, utts: list[Utterance], quantization: str | None,
              tmp_pcm: Path, allow_download: bool = False) -> tuple[list[RunRow], dict]:
    from ..asr import get_adapter
    from ..media import PcmSource, decode_to_pcm_cache
    from ..vad import Vad, VadParams

    adapter = get_adapter(model_name, quantization=quantization, allow_download=allow_download)
    adapter.load()
    vad = Vad(VadParams())
    rows: list[RunRow] = []
    total_audio_s = 0.0
    total_asr_s = 0.0
    rss_seen: list[float] = []
    for u in utts:
        try:
            info_probe_path = u.path
            from ..media import probe

            info = probe(info_probe_path)
            n = decode_to_pcm_cache(info_probe_path, tmp_pcm, info.chosen_stream)
            src = PcmSource(tmp_pcm, n)
            segs = vad.segment(src.window(0.0, n / 16000))
            windows = []
            for s in segs:
                windows.append(AudioWindow(pcm=src.window(s.start_s, s.end_s),
                                           start_s=s.start_s, end_s=s.end_s,
                                           source_path=str(u.path)))
            if not windows:
                windows = [AudioWindow(pcm=src.window(0.0, u.duration_s or n / 16000),
                                       start_s=0.0, end_s=n / 16000, source_path=str(u.path))]
            texts, scores = [], []
            lat = 0.0
            for w in windows:
                r: AsrResult = adapter.transcribe(w)
                lat += r.latency_s
                for seg in r.segments:
                    if seg.text.strip():
                        texts.append(seg.text)
                scores += [w.score for seg in r.segments for w in seg.words if w.score is not None]
            src.close()
            total_audio_s += u.duration_s
            total_asr_s += lat
            hyp = " ".join(texts)
            ref_toks = merge_number_sequences(normalize_verbatim(u.ref_text))
            hyp_toks = merge_number_sequences(normalize_verbatim(hyp))
            st = align_stats(ref_toks, hyp_toks)
            nt, no, numt, numo = critical_on_alignment(ref_toks, hyp_toks)
            cer = None
            try:
                cer = jiwer.wer(u.ref_text.replace(" ", ""), hyp.replace(" ", "")) if False else None
            except Exception:
                pass
            rows.append(RunRow(
                model=model_name, uid=u.uid, wer=round(st["wer"], 4), cer=round(st["cer"], 4),
                subs=st["subs"], dels=st["dels"], ins=st["ins"], hits=st["hits"],
                cer_subs=st["cer_subs"], cer_dels=st["cer_dels"],
                cer_ins=st["cer_ins"], cer_hits=st["cer_hits"],
                neg_total=nt, neg_ok=no, num_total=numt, num_ok=numo,
                latency_s=round(lat, 3),
                mean_logprob=(sum(scores) / len(scores)) if scores else None,
                hyp_text=hyp[:400],
                ref_toks="|".join(ref_toks)[:2000],
            ))
        except Exception as exc:  # noqa: BLE001 — честно фиксируем сбой по utterance
            rows.append(RunRow(model=model_name, uid=u.uid, wer=1.0, cer=1.0,
                               hyp_text=f"ERROR: {type(exc).__name__}: {exc}"))
    adapter.unload()
    meta = {
        "audio_s": round(total_audio_s, 1),
        "asr_s": round(total_asr_s, 1),
        "rtf": round(total_asr_s / max(total_audio_s, 1e-6), 4),
    }
    return rows, meta


def aggregate(rows: list[RunRow]) -> dict:
    ok = [r for r in rows if not r.hyp_text.startswith(("ERROR", "MODEL_ERROR"))]
    # корпусные метрики из ТОЧНЫХ сумм выравнивания (без обратных формул)
    subs = sum(r.subs for r in ok)
    dels = sum(r.dels for r in ok)
    ins = sum(r.ins for r in ok)
    hits = sum(r.hits for r in ok)
    total_words = hits + subs + dels
    cer_errs = sum(r.cer_subs + r.cer_dels + r.cer_ins for r in ok)
    cer_total = sum(r.cer_hits + r.cer_subs + r.cer_dels for r in ok)
    return {
        "n_utts": len(rows),
        "n_errors_rows": len(rows) - len(ok),
        "corpus_wer": round((subs + dels + ins) / max(total_words, 1), 4),
        "corpus_subs": subs,
        "corpus_dels": dels,
        "corpus_ins": ins,
        "neg_acc": round(sum(r.neg_ok for r in ok) / max(sum(r.neg_total for r in ok), 1), 4),
        "num_acc": round(sum(r.num_ok for r in ok) / max(sum(r.num_total for r in ok), 1), 4),
        "ins_total": ins,
        "corpus_cer": round(cer_errs / max(cer_total, 1), 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="corpus/manifest.json")
    ap.add_argument("--models", default="gigaam-v3-e2e-rnnt")
    ap.add_argument("--quantization", default="int8", choices=["int8", "none"],
                    help="int8 — лёгкие веса; none — базовые fp32/fp16 файлы порта")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="bench_results/run")
    args = ap.parse_args(argv)

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    utts = load_manifest(manifest_path, args.split, args.limit)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "uids.json").write_text(json.dumps([u.uid for u in utts]), encoding="utf-8")

    all_results: dict[str, dict] = {}
    for model_name in args.models.split(","):
        model_name = model_name.strip()
        print(f"[bench] model={model_name} utts={len(utts)}", flush=True)
        try:
            quant = None if args.quantization == "none" else args.quantization
            rows, meta = run_model(model_name, utts, quant,
                                   out_dir / f"_tmp_{model_name.replace('/', '_')}.pcm")
        except Exception as exc:  # noqa: BLE001 — фиксируем отказ модели честно, продолжаем
            print(f"[bench] MODEL FAILED: {model_name}: {type(exc).__name__}: {str(exc)[:200]}",
                  flush=True)
            rows = [RunRow(model=model_name, uid=u.uid, wer=1.0, cer=1.0,
                           hyp_text=f"MODEL_ERROR: {type(exc).__name__}: {str(exc)[:160]}")
                    for u in utts]
            meta = {"audio_s": 0, "asr_s": 0, "rtf": None, "failed": True}
        agg = aggregate(rows)
        agg.update(meta)
        all_results[model_name] = {"agg": agg, "rows": [r.__dict__ for r in rows]}
        csv_path = out_dir / f"results_{model_name.replace('/', '_')}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].__dict__.keys()))
            wr.writeheader()
            wr.writerows(r.__dict__ for r in rows)
        print(f"[bench] {model_name}: {agg}")

    (out_dir / "results.json").write_text(
        json.dumps({
            "env": {"python": platform.python_version(), "platform": platform.platform(),
                    "note": "Windows dev CPU, НЕ M3"},
            "manifest": str(manifest_path), "split": args.split,
            "limit": args.limit, "quantization": args.quantization,
            "models": all_results,
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = [f"# Bench {args.split} (Windows dev, не M3)\n"]
    for m, d in all_results.items():
        a = d["agg"]
        lines.append(
            f"- **{m}**: corpus WER={a['corpus_wer']:.3f}, CER={a['corpus_cer']:.3f} "
            f"({a['n_utts']} utt, ошибочных строк {a['n_errors_rows']}), "
            f"S/D/I={a['corpus_subs']}/{a['corpus_dels']}/{a['corpus_ins']}, "
            f"NegAcc={a['neg_acc']:.3f}, NumAcc={a['num_acc']:.3f}, вставок {a['ins_total']}, "
            f"RTF={a['rtf']} (audio {a['audio_s']}с / asr {a['asr_s']}с)"
        )
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[bench] saved:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
