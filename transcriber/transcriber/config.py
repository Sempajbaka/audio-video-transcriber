"""Конфигурация путей, ffmpeg и профилей памяти.

Портируемость (этап 7): внутри .app на macOS воркер живёт в
Contents/Resources/{python,transcriber,ffmpeg} — пути определяются по
расположению sys.executable, а не только по раскладке репозитория.
Каталог заданий переопределяется переменной TRANSCRIBER_JOBS.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

# Корень проекта = каталог репозитория (папка transcriber внутри него)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = PROJECT_ROOT / "tools"
TESTS_MEDIA_DIR = PROJECT_ROOT / "tests_media"


def _bundle_resource_dir() -> Path | None:
    """Contents/Resources внутри запущенного .app (macOS), если мы в бандле."""
    if ".app" not in str(sys.executable):
        return None
    return Path(sys.executable).resolve().parents[2]


def _default_jobs_dir() -> Path:
    env = os.environ.get("TRANSCRIBER_JOBS")
    if env:
        return Path(env)
    bundle = _bundle_resource_dir()
    if bundle is not None:
        # внутри .app бандла запись в /Applications может быть read-only → пользовательский каталог
        return Path.home() / "Library" / "Application Support" / "Transcriber" / "jobs"
    return PROJECT_ROOT / "jobs"


JOBS_DIR = _default_jobs_dir()


class MediaError(Exception):
    """Понятная пользователю ошибка входного медиафайла."""


def find_ffmpeg() -> tuple[str, str]:
    """Вернуть (ffmpeg, ffprobe): бандл .app → tools/ → PATH."""
    candidates: list[Path] = []
    bundle = _bundle_resource_dir()
    if bundle is not None:
        candidates.append(bundle / "ffmpeg" / "bin")
    candidates.append(TOOLS_DIR / "ffmpeg" / "bin")
    for bin_dir in candidates:
        ff, ffp = bin_dir / "ffmpeg.exe", bin_dir / "ffprobe.exe"
        if ff.is_file() and ffp.is_file():
            return str(ff), str(ffp)
        ff, ffp = bin_dir / "ffmpeg", bin_dir / "ffprobe"
        if ff.is_file() and ffp.is_file():
            return str(ff), str(ffp)
    ff, ffp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ff and ffp:
        return ff, ffp
    raise MediaError(
        "ffmpeg/ffprobe не найдены. Ожидается локальная копия в Contents/Resources/ffmpeg/bin "
        "(внутри .app), tools/ffmpeg/bin или установленный в PATH ffmpeg."
    )


class MemoryProfile(str, Enum):
    """Профиль по объёму RAM (этап 6 уточнит пороги замерами)."""

    S = "S"  # 8 ГБ: строго последовательные модели
    M = "M"  # 16 ГБ: адаптивный каскад
    L = "L"  # 24+ ГБ: резидентное удержание при доказанной стабильности


def detect_memory_profile(total_ram_gb: float | None = None) -> MemoryProfile:
    import psutil

    ram = total_ram_gb if total_ram_gb is not None else psutil.virtual_memory().total / 2**30
    if ram < 12:
        return MemoryProfile.S
    if ram < 22:
        return MemoryProfile.M
    return MemoryProfile.L


def set_offline_env() -> None:
    """Запретить сетевые обращения библиотек (весы уже на диске)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def allow_network_env() -> None:
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(k, None)


@dataclass(frozen=True)
class VadParams:
    """Консервативные параметры VAD (исследования 00 §5, 05 §18)."""

    threshold: float = 0.40          # повышенный порог против галлюцинаций на шуме
    speech_pad_ms: float = 300.0     # широкие отступы: не резать тихие «не/в/к»
    min_silence_ms: float = 450.0
    min_speech_ms: float = 250.0
    max_speech_s: float = 20.0       # запас до 25 с лимита GigaAM
