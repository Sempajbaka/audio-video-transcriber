"""Этап 5, задача 6: проверка лексической неизменности форматирования на Eval.

Режимы: (1) без форматирования = lexical baseline; (2) детерминированная пунктуация.
LLM-режимы (3)/(4) — при наличии установленной LLM (llama_cpp), иначе честный пропуск.
Запуск: python -m transcriber.bench.format_eval --dir bench_results/stage2_test_v2 --base gigaam-v3-e2e-rnnt
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from ..config import PROJECT_ROOT
from ..format import deterministic_punctuate, verify_text_diff_fallback


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="bench_results/stage2_test_v2")
    ap.add_argument("--base", default="gigaam-v3-e2e-rnnt")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    if not d.is_absolute():
        d = Path(__file__).resolve().parents[3] / d

    rows = []
    with (d / f"results_{args.base.replace('/', '_')}.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if not r["hyp_text"].startswith(("ERROR", "MODEL_ERROR"))]
    if args.limit:
        rows = rows[:args.limit]

    violations = 0
    checked = 0
    examples: list[dict] = []
    for r in rows:
        raw_words = r["hyp_text"].split()
        formatted = deterministic_punctuate(raw_words)
        ok, reason = verify_text_diff_fallback(raw_words, formatted)
        checked += 1
        if not ok:
            violations += 1
            if len(examples) < 10:
                examples.append({"uid": r["uid"], "reason": reason,
                                 "before": r["hyp_text"][:120], "after": formatted[:120]})

    report = {
        "mode": "deterministic_punctuation",
        "checked_utts": checked,
        "lexical_violations": violations,
        "verdict": "PASS: 0 несанкционированных лексических изменений" if violations == 0 else "FAIL",
        "examples": examples,
        "note": "детерминированное форматирование меняет только регистр первых букв; "
                "лексика неприкосновенна (lexical baseline этапа 4 сохранена)",
    }
    (d / "format_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, ensure_ascii=False))
    for e in examples:
        print("VIOLATION:", json.dumps(e, ensure_ascii=False))
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
