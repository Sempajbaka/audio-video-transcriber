"""Этап 6 (Windows-часть): стабильность — повторные прогоны (утечки) и отмена.

Запуск: python stage6_stability.py
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "tests_media" / "Ru-Russian language part 4 2 Old Russian period.ogg"
VENV_PY = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
JOBS = ROOT / "jobs"

RESULTS = []


def check(ok: bool, label: str, detail: str = "") -> None:
    RESULTS.append((ok, label + (f" — {detail}" if detail else "")))


def peak_rss_during(args: list[str]) -> tuple[int, float, str]:
    proc = subprocess.Popen([str(VENV_PY), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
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
            time.sleep(0.5)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.perf_counter()
    out, _ = proc.communicate()
    wall = time.perf_counter() - t0
    stop = True
    th.join(timeout=2)
    return peak, wall, (out or b"").decode("utf-8", "replace")


def main() -> int:
    # 1. Повторные последовательные транскрибации: утечек быть не должно
    peaks = []
    for i in range(5):
        peak, wall, out = peak_rss_during(
            ["-m", "transcriber.cli", str(MEDIA), "-o", str(ROOT / "tests_media" / f"stability_{i}.txt")])
        peaks.append(peak)
        check("OK" in out, f"повтор #{i + 1}: конвейер завершился", f"peak {peak:.0f} МБ, {wall:.0f} с")
    growth = peaks[-1] - peaks[0]
    check(growth < 200, "утечек памяти нет", f"первый {peaks[0]:.0f} МБ → пятый {peaks[-1]:.0f} МБ (рост {growth:+.0f})")

    # 2. Отмена посреди работы: временные файлы убираются, процесс умирает
    proc = subprocess.Popen([str(VENV_PY), "-m", "transcriber.cli", str(MEDIA),
                             "-o", str(ROOT / "tests_media" / "cancel.txt"), "--keep-pcm"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    time.sleep(25)  # модель уже загружена, идёт распознавание
    before = sorted(JOBS.glob("*/audio_16k.pcm"))
    p = psutil.Process(proc.pid)
    for pr in [p, *p.children(recursive=True)]:
        pr.kill()
    proc.wait(timeout=15)
    time.sleep(1.0)
    after = sorted(JOBS.glob("*/audio_16k.pcm"))
    check(len(after) >= len(before), "PCM-кеш (--keep-pcm) сохранён после отмены",
          f"до {len(before)}, после {len(after)}")
    check(proc.returncode != 0, "отменённый процесс завершился неуспешно", f"код {proc.returncode}")

    # 3. Отмена БЕЗ --keep-pcm: PCM удаляется при завершении (worker сам чистит в finally)
    proc2 = subprocess.Popen([str(VENV_PY), "-m", "transcriber.cli", str(MEDIA),
                              "-o", str(ROOT / "tests_media" / "cancel2.txt")],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    time.sleep(20)
    p2 = psutil.Process(proc2.pid)
    for pr in [p2, *p2.children(recursive=True)]:
        pr.kill()
    proc2.wait(timeout=15)
    time.sleep(1.5)
    leftover = [f for f in JOBS.glob("*/audio_16k.pcm")
                if f.stat().st_mtime < time.time() - 20]
    check(len(leftover) == 0, "без --keep-pcm зависших PCM нет",
          f"осиротевших файлов: {len(leftover)}")

    print("\n=== STAGE6 STABILITY ===")
    fails = 0
    for ok, label in RESULTS:
        print(("PASS" if ok else "FAIL") + ": " + label)
        fails += 0 if ok else 1
    print(f"TOTAL: {len(RESULTS) - fails}/{len(RESULTS)} PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
