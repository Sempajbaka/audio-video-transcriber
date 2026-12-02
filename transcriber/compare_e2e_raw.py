"""Сравнение дословности: gigaam-v3-e2e-rnnt (нормализованный) vs gigaam-v3-rnnt (посимвольный).

Эталонов нет — сравнение показывает РАЗЛИЧИЯ ФОРМЫ вывода на одинаковых записях.
Качество (WER) не утверждается. Результаты: bench_results/e2e_vs_raw_stage1.md
"""

from __future__ import annotations

import difflib
import json
import re
import time
from pathlib import Path

from transcriber.asr.base import AudioWindow
from transcriber.asr.gigam_onnx import GigaamOnnxAdapter
from transcriber.config import PROJECT_ROOT, TESTS_MEDIA_DIR, VadParams
from transcriber.media import PcmSource, decode_to_pcm_cache, probe
from transcriber.vad import Vad

MEDIA_DIR = TESTS_MEDIA_DIR
OUT = PROJECT_ROOT / "bench_results" / "e2e_vs_raw_stage1.md"


def canon(w: str) -> str:
    return re.sub(r"[^\wа-яё]+", "", w.lower().replace("ё", "е"))


def run_variant(adapter: GigaamOnnxAdapter, src: Path, vad: Vad, pcm: PcmSource, segs):
    adapter.load()
    results = []
    for s in segs:
        win = AudioWindow(pcm=pcm.window(s.start_s, s.end_s), start_s=s.start_s,
                          end_s=s.end_s, source_path=str(src))
        results.append(adapter.transcribe(win))
    return results


def main() -> int:
    files = sorted(p for p in MEDIA_DIR.glob("*.og*") if p.suffix.lower() in (".oga", ".ogg"))
    OUT.parent.mkdir(exist_ok=True)
    lines = ["# Сравнение e2e_rnnt vs rnnt (этап 1, dev-машина Windows, не M3)\n"]
    for src in files:
        info = probe(src)
        tmp = Path(PROJECT_ROOT / "jobs") / "cmp_tmp.pcm"
        n = decode_to_pcm_cache(src, tmp, info.chosen_stream)
        pcm = PcmSource(tmp, n)
        vad = Vad(VadParams())
        segs = vad.segment(pcm.window(0, n / 16000))
        outs = {}
        for variant in ("gigaam-v3-e2e-rnnt", "gigaam-v3-rnnt"):
            ad = GigaamOnnxAdapter(variant=variant, quantization="int8")
            t0 = time.perf_counter()
            res = run_variant(ad, src, vad, pcm, segs)
            outs[variant] = res
            ad.unload()
            print(src.name, variant, "done", round(time.perf_counter() - t0, 1), "s")

        e2e_text = " ".join(r.segments[0].text for r in outs["gigaam-v3-e2e-rnnt"])
        raw_text = " ".join(r.segments[0].text for r in outs["gigaam-v3-rnnt"])
        e2e_words = e2e_text.split()
        raw_words = raw_text.split()
        e2e_canon = [canon(w) for w in e2e_words]
        raw_canon = [canon(w) for w in raw_words]
        sm = difflib.SequenceMatcher(None, e2e_canon, raw_canon, autojunk=False)
        diffs = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            diffs.append({
                "tag": tag,
                "e2e": e2e_words[i1:i2],
                "raw": raw_words[j1:j2],
                "ctx": " ".join(e2e_words[max(0, i1 - 4):min(len(e2e_words), i2 + 4)]),
            })
        lines.append(f"## {src.name} ({info.duration_s:.0f} с, {len(segs)} сегментов)\n")
        lines.append(f"- слов: e2e {len(e2e_words)} vs raw {len(raw_words)}; различий (не-equal блоков): {len(diffs)}\n")
        lines.append("```text")
        for d in diffs[:40]:
            lines.append(f"[{d['tag']}] e2e={d['e2e']} raw={d['raw']}  | контекст: {d['ctx']}")
        if len(diffs) > 40:
            lines.append(f"... ещё {len(diffs) - 40}")
        lines.append("```\n")
        pcm.close()
        (tmp).unlink(missing_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("saved:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
