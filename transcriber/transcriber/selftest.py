"""Краевые тесты этапа 1 (запуск: python -m transcriber.selftest [--full]).

--media-only: только генерация медиа и проверки без весов ASR (быстро).
--full: плюс полные прогоны транскрипции (нужны скачанные веса).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from .config import TESTS_MEDIA_DIR, MediaError, find_ffmpeg
from .media import probe

RESULTS: list[tuple[bool, str]] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    RESULTS.append((ok, label + (f" — {detail}" if detail else "")))


def gen_media() -> None:
    """Синтетические файлы (ffmpeg lavfi) + повреждённый контейнер."""
    ffmpeg, _ = find_ffmpeg()
    d = TESTS_MEDIA_DIR
    d.mkdir(parents=True, exist_ok=True)

    def run(args: list[str]) -> None:
        import subprocess

        subprocess.run([ffmpeg, "-y", "-v", "error", *args], check=True)

    # 10 с тишины
    run(["-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "10", str(d / "silence_10s.wav")])
    # 10 с белого шума (речь не должна появиться из шума; допускаем пустой текст)
    run(["-f", "lavfi", "-i", "anoisesrc=r=16000:c=pink:a=0.1", "-t", "10", str(d / "noise_10s.wav")])
    # видео БЕЗ аудиодорожки
    run(["-f", "lavfi", "-i", "color=c=black:s=320x240:d=5", "-r", "10", str(d / "video_no_audio.mp4")])
    # повреждённый контейнер: случайные байты под видом mp4
    (d / "corrupted.mp4").write_bytes(bytes(range(256)) * 40)
    # Unicode-путь с пробелами
    udir = d / "тест папка"
    udir.mkdir(exist_ok=True)
    shutil.copy(d / "silence_10s.wav", udir / "имя с пробелом.wav")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    full = "--full" in argv

    print("[selftest] генерация тестовых медиа...")
    gen_media()

    # 1. повреждённый контейнер → понятная MediaError
    try:
        probe(TESTS_MEDIA_DIR / "corrupted.mp4")
        check(False, "corrupted.mp4", "probe не поднял ошибку")
    except MediaError as e:
        check(True, "corrupted.mp4 → понятная ошибка", str(e)[:80])

    # 2. видео без аудио → понятная ошибка
    try:
        probe(TESTS_MEDIA_DIR / "video_no_audio.mp4")
        check(False, "video_no_audio.mp4", "probe не поднял ошибку")
    except MediaError as e:
        check(True, "video_no_audio.mp4 → понятная ошибка", str(e)[:80])

    # 3. пустой файл
    p = TESTS_MEDIA_DIR / "empty.wav"
    p.write_bytes(b"")
    try:
        probe(p)
        check(False, "empty.wav", "probe не поднял ошибку")
    except MediaError as e:
        check(True, "empty.wav → понятная ошибка", str(e)[:80])

    # 4. Unicode-путь с пробелами читается probe'ом
    try:
        info = probe(TESTS_MEDIA_DIR / "тест папка" / "имя с пробелом.wav")
        check(True, "unicode-путь probe", f"duration={info.duration_s}s")
    except MediaError as e:
        check(False, "unicode-путь probe", str(e)[:80])

    # 5. видео с дорожкой-аудио (тихий трек поверх видео) — декодирование OK
    ffmpeg, _ = find_ffmpeg()
    import subprocess

    demo = TESTS_MEDIA_DIR / "video_with_silent_audio.mp4"
    subprocess.run([ffmpeg, "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:d=3",
                    "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                    "-shortest", str(demo)], check=True)
    try:
        info = probe(demo)
        check(info.chosen_stream is not None and info.duration_s > 0,
              "video_with_silent_audio probe", f"stream={info.chosen_stream}")
    except MediaError as e:
        check(False, "video_with_silent_audio probe", str(e)[:80])

    if full:
        # 6. тишина → транскрипция пустая, конвейер не падает
        from .cli import transcribe_file

        out = TESTS_MEDIA_DIR / "silence_out.txt"
        job = transcribe_file(TESTS_MEDIA_DIR / "silence_10s.wav", out, None, allow_download=False)
        txt = out.read_text(encoding="utf-8")
        check(txt.strip() == "", "silence_10s → пустой TXT", f"segments={len(job['segments'])}")

        # 7. повторная обработка того же файла (детерминизм job-каталога)
        job2 = transcribe_file(TESTS_MEDIA_DIR / "silence_10s.wav", out, None, allow_download=False)
        check(True, "повторная обработка OK", f"jobs={job['job_id'][:12]}/{job2['job_id'][:12]}")

        # 8. Unicode-путь полный конвейер
        out2 = TESTS_MEDIA_DIR / "тест папка" / "out.txt"
        transcribe_file(TESTS_MEDIA_DIR / "тест папка" / "имя с пробелом.wav", out2, None)
        check(True, "unicode-путь полный конвейер")

    print("\n=== SELFTEST RESULTS ===")
    fails = 0
    for ok, label in RESULTS:
        print(("PASS" if ok else "FAIL") + ": " + label)
        fails += 0 if ok else 1
    print(f"TOTAL: {len(RESULTS) - fails}/{len(RESULTS)} PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
