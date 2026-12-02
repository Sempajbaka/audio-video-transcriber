"""Медиа: ffprobe-валидация и потоковое декодирование в PCM 16 кГц mono s16le.

Файл никогда не распаковывается целиком в RAM: декодер пишет сырой PCM-кеш
в каталог задания, окна читаются через numpy.memmap.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import MediaError, find_ffmpeg

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class MediaInfo:
    container: str
    duration_s: float
    audio_streams: list[dict]
    chosen_stream: int | None
    language: str | None
    codec: str | None


def probe(path: str | Path) -> MediaInfo:
    """Валидация файла через ffprobe. Ошибки — MediaError с понятным текстом."""
    path = Path(path)
    if not path.exists():
        raise MediaError(f"Файл не найден: {path}")
    if path.stat().st_size == 0:
        raise MediaError(f"Файл пустой: {path}")
    _, ffprobe = find_ffmpeg()
    cmd = [
        ffprobe, "-v", "error", "-show_entries",
        "format=format_name,duration:stream=index,codec_type,codec_name,"
        "channels,sample_rate,duration:stream_tags=language",
        "-of", "json", str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffprobe не ответил за 60 с: {path}") from exc
    if proc.returncode != 0 or not proc.stdout.strip():
        tail = (proc.stderr or "").strip().splitlines()[-1:] or ["неизвестная ошибка ffprobe"]
        raise MediaError(f"Файл не читается или повреждён: {path}. ffprobe: {tail[0]}")
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio:
        raise MediaError(f"В файле нет аудиодорожки: {path}")

    # Выбор дорожки: язык rus/ru, иначе первая аудио
    chosen, lang = None, None
    for s in audio:
        tags = s.get("tags") or {}
        sl = (tags.get("language") or "").lower()
        if sl in ("rus", "ru") and chosen is None:
            chosen, lang = int(s["index"]), sl or None
    if chosen is None:
        chosen = int(audio[0]["index"])
        tags = audio[0].get("tags") or {}
        lang = (tags.get("language") or "").lower() or None
    duration = float(data.get("format", {}).get("duration") or audio[0].get("duration") or 0.0)
    return MediaInfo(
        container=str(data.get("format", {}).get("format_name", "?")),
        duration_s=duration,
        audio_streams=audio,
        chosen_stream=chosen,
        language=lang,
        codec=audio[0].get("codec_name"),
    )


def decode_to_pcm_cache(src: str | Path, pcm_path: str | Path, chosen_stream: int | None = None,
                        on_chunk=None) -> int:
    """Потоково декодировать в mono 16 кГц s16le; вернуть число сэмплов.

    Читает ffmpeg stdout чанками и пишет на диск — RAM не растёт от длины файла.
    on_chunk(total_samples) вызывается после каждого записанного блока (для прогресса GUI).
    """
    ffmpeg, _ = find_ffmpeg()
    cmd = [ffmpeg, "-v", "error", "-err_detect", "ignore_err", "-i", str(src)]
    if chosen_stream is not None:
        cmd += ["-map", f"0:{chosen_stream}"]
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-acodec", "pcm_s16le",
            "-f", "s16le", "-"]
    pcm_path = Path(pcm_path)
    total_samples = 0
    with pcm_path.open("wb") as out, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        try:
            while True:
                block = proc.stdout.read(1 << 20)  # 1 MiB
                if not block:
                    break
                out.write(block)
                total_samples += len(block) // 2
                if on_chunk is not None:
                    try:
                        on_chunk(total_samples)
                    except Exception:
                        pass
        finally:
            proc.stdout.close()
            stderr = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", "replace")
            code = proc.wait()
        if code != 0 and total_samples == 0:
            tail = (stderr or "").strip().splitlines()[-1:] or [f"код выхода {code}"]
            raise MediaError(f"Не удалось декодировать аудио: {src}. ffmpeg: {tail[0]}")
    return total_samples


class PcmSource:
    """Доступ к 16 кГц моно PCM через memmap: окна режутся без загрузки всего файла."""

    def __init__(self, pcm_path: str | Path, n_samples: int):
        self.path = Path(pcm_path)
        self.n_samples = n_samples
        self._mm = np.memmap(self.path, dtype="<i2", mode="r", shape=(n_samples,))

    def window(self, start_s: float, end_s: float, pad_s: float = 0.0) -> np.ndarray:
        """float32 моно 16 кГц для окна [start-pad, end+pad] с обрезкой границ."""
        a = max(0, int((start_s - pad_s) * SAMPLE_RATE))
        b = min(self.n_samples, int((end_s + pad_s) * SAMPLE_RATE))
        if b <= a:
            return np.zeros(0, dtype=np.float32)
        return self._mm[a:b].astype(np.float32) / 32768.0

    def close(self) -> None:
        del self._mm
