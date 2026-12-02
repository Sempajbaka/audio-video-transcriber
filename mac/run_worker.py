"""run_worker.py — точка входа воркера для SwiftUI (macOS).

Запускается встроенным Python внутри .app; печатает JSON-строки прогресса.
SIGTERM (кнопка «Отменить» в GUI) → KeyboardInterrupt → finally чистит temp.
Реальная сборка/проверка — только на Mac (этап 7, см. mac/README.md).
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _sigterm_handler(signum, frame):
    raise KeyboardInterrupt()


def _install_handlers():
    for sig in ("SIGTERM", "SIGHUP"):
        sigval = getattr(signal, sig, None)
        if sigval is not None:
            try:
                signal.signal(sigval, _sigterm_handler)
            except (ValueError, OSError):
                pass


def emit(stage: str, pct: float) -> None:
    print(json.dumps({"stage": stage, "pct": round(pct, 3)}), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-txt", required=True)
    ap.add_argument("--json-progress", default=None,
                    help="зарезервировано: путь к файлу прогресса (сейчас — stdout JSON)")
    args = ap.parse_args()

    _install_handlers()

    from transcriber.cli import transcribe_file

    emit("Декодирование аудио", 0.10)
    job = transcribe_file(args.input, args.output_txt, None, variant="gigaam-v3-e2e-rnnt",
                          quantization="int8", allow_download=False)
    emit("Готово", 1.0)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(json.dumps({"stage": "Отменено", "pct": 0.0}), flush=True)
        raise SystemExit(130)
