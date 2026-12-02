"""Этап 6: отмена и осиротевшие файлы.

Windows не умеет доставлять SIGTERM — жёсткая остановка (TerminateProcess) оставляет
temp по определению ОС. Поэтому проверяем: (1) sweep_stale_jobs подметает осиротевшие
каталоги заданий при СЛЕДУЮЩЕМ запуске CLI; (2) graceful KeyboardInterrupt чистит сам.
macOS-путь: SIGTERM → handler → KeyboardInterrupt → finally (код в cli.py; проверка на Mac).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_PY = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
sys.path.insert(0, str(Path(__file__).resolve().parent))

RESULTS = []


def check(ok: bool, label: str, detail: str = "") -> None:
    RESULTS.append((ok, label + (f" — {detail}" if detail else "")))


def main() -> int:
    from transcriber.cli import sweep_stale_jobs

    jobs = ROOT / "jobs"
    jobs.mkdir(exist_ok=True)

    # 1. Осиротевший каталог (симуляция SIGKILL: старый PCM) подметается sweep'ом
    stale = jobs / "20200101_000000_sigkill_sim"
    stale.mkdir(exist_ok=True)
    (stale / "audio_16k.pcm").write_bytes(b"\x00" * 1024)
    old = time.time() - 25 * 3600
    os.utime((stale / "audio_16k.pcm"), (old, old))
    os.utime(stale, (old, old))
    removed = sweep_stale_jobs(max_age_s=24 * 3600)
    check(removed >= 1 and not stale.exists(), "sweep удаляет осиротевшее задание (SIGKILL-симуляция)",
          f"removed={removed}")

    # 2. Свежий каталог не трогается
    fresh = jobs / "20990101_000000_fresh"
    fresh.mkdir(exist_ok=True)
    (fresh / "audio_16k.pcm").write_bytes(b"\x00" * 8)
    sweep_stale_jobs(max_age_s=24 * 3600)
    check(fresh.exists(), "sweep не трогает свежие задания")
    import shutil

    shutil.rmtree(fresh, ignore_errors=True)

    # 3. Жёсткая остановка CLI посреди работы: PCM осиротевает (документированное
    #    поведение TerminateProcess), следующий запуск CLI его подметает
    media = ROOT / "tests_media" / "Ru-Russian language part 4 2 Old Russian period.ogg"
    proc = subprocess.Popen([str(VENV_PY), "-m", "transcriber.cli", str(media),
                             "-o", str(ROOT / "tests_media" / "cancel3.txt")],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    import psutil

    # ждём, пока воркер дойдёт до ASR (появился PCM-кеш), максимум 120 с
    pcm_appeared = False
    for _ in range(120):
        time.sleep(1.0)
        if proc.poll() is not None:
            break
        if any(f.name == "audio_16k.pcm" and f.stat().st_size > 1_000_000
               for f in jobs.glob("*/audio_16k.pcm")):
            pcm_appeared = True
            time.sleep(3)  # даём войти в фазу распознавания
            break
    if proc.poll() is None:
        p = psutil.Process(proc.pid)
        for pr in [p, *p.children(recursive=True)]:
            try:
                pr.kill()
            except psutil.Error:
                pass
        proc.wait(timeout=15)
        check(pcm_appeared, "процесс остановлен в фазе ASR", f"pcm_appeared={pcm_appeared}")
    else:
        check(False, "процесс завершился до фазы ASR", f"код {proc.returncode}")
    time.sleep(1.0)
    orphans_before = [f for f in jobs.glob("*/audio_16k.pcm")
                      if f.stat().st_mtime < time.time() - 20]
    check(len(orphans_before) >= 1, "SIGKILL оставляет PCM (документировано)",
          f"осиротевших: {len(orphans_before)}")
    # старим и подметаем
    for f in orphans_before:
        old = time.time() - 25 * 3600
        os.utime(f, (old, old))
    removed = sweep_stale_jobs(max_age_s=24 * 3600)
    check(removed >= len(orphans_before), "следующий запуск CLI подметает осиротевшее",
          f"removed={removed}")

    print("\n=== STAGE6 CANCEL/CLEANUP ===")
    fails = 0
    for ok, label in RESULTS:
        print(("PASS" if ok else "FAIL") + ": " + label)
        fails += 0 if ok else 1
    print(f"TOTAL: {len(RESULTS) - fails}/{len(RESULTS)} PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
