"""Длинный файл + замер пиковой RSS: python measure_rss.py <media> <out_txt>

Запускает transcribe_file в дочернем процессе и опрашивает RSS каждую секунду.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: measure_rss.py <media> <out_txt> [extra CLI args...]")
        return 2
    media, out = sys.argv[1], sys.argv[2]
    extra = sys.argv[3:]
    venv_py = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
    proc = subprocess.Popen(
        [str(venv_py), "-m", "transcriber.cli", media, "-o", out, *extra],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    p = psutil.Process(proc.pid)
    peak = 0
    stop = False

    def sample() -> None:
        nonlocal peak
        while not stop:
            try:
                for pr in [p, *p.children(recursive=True)]:
                    try:
                        peak = max(peak, pr.memory_info().rss / 2**20)
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            time.sleep(1.0)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.perf_counter()
    out_bytes, _ = proc.communicate()
    wall = time.perf_counter() - t0
    stop = True
    th.join(timeout=2)
    text = (out_bytes or b"").decode("utf-8", "replace")
    print(text[-600:])
    print(f"PEAK_RSS_MB={peak:.0f}  WALL_S={wall:.1f}  EXIT={proc.returncode}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
