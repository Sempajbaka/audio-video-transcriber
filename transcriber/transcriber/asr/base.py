"""Базовые структуры данных и контракт ASR-адаптеров (стабильный интерфейс этапа 3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class AudioWindow:
    """Вырезанное окно ИСХОДНОГО аудио (повторное распознавание — всегда из оригинала)."""

    pcm: object            # np.ndarray float32 mono 16 кГц
    start_s: float
    end_s: float
    source_path: str


@dataclass
class Word:
    text: str
    start_ms: int
    end_ms: int
    score: float | None = None      # смысл score описывает AsrResult.confidence_meaning


@dataclass
class Segment:
    start_ms: int
    end_ms: int
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class AsrResult:
    segments: list[Segment]
    model_id: str
    checkpoint: str
    quantization: str
    confidence_meaning: str
    latency_s: float
    peak_rss_mb: float | None = None


class AsrAdapter(Protocol):
    name: str

    def load(self) -> None: ...
    def unload(self) -> None: ...
    def transcribe(self, window: AudioWindow) -> AsrResult: ...


def tokens_to_words(
    tokens: list[str],
    timestamps_s: list[float] | None,
    logprobs: list[float] | None,
    win_start_s: float,
    win_end_s: float,
) -> tuple[str, list[Word]]:
    """Собрать слова из подсловных токенов ('\u2581' уже заменён на пробел upstream).

    Начало слова — токен с ведущим пробелом; конец — старт следующего токена
    (или конец окна для последнего). Возвращает (текст, слова с абсолютным временем).
    """
    pieces: list[tuple[str, float | None, float | None]] = []
    for i, tok in enumerate(tokens):
        ts = timestamps_s[i] if timestamps_s is not None and i < len(timestamps_s) else None
        lp = logprobs[i] if logprobs is not None and i < len(logprobs) else None
        pieces.append((tok, ts, lp))

    words: list[Word] = []
    cur: list[str] = []
    cur_start: float | None = None
    cur_last_ts: float | None = None
    cur_scores: list[float] = []

    def flush(next_ts: float | None) -> None:
        nonlocal cur, cur_start, cur_scores
        if not cur:
            return
        text = "".join(cur).strip()
        if text:
            start = win_start_s + (cur_start if cur_start is not None else 0.0)
            end = win_start_s + (next_ts if next_ts is not None else cur_last_ts or 0.0)
            if end < start:
                end = start
            score = (sum(cur_scores) / len(cur_scores)) if cur_scores else None
            words.append(Word(text=text,
                              start_ms=int(start * 1000),
                              end_ms=int(end * 1000),
                              score=score))
        cur, cur_start, cur_scores = [], None, []

    for tok, ts, lp in pieces:
        starts_word = tok.startswith(" ")
        if starts_word:
            flush(ts)
            cur_start = ts
            cur.append(tok.strip())
        else:
            if not cur:
                cur_start = ts
            cur.append(tok)
        if ts is not None:
            cur_last_ts = ts
        if lp is not None:
            cur_scores.append(lp)
    flush(None)

    text = " ".join(w.text for w in words)
    return text, words


def segments_from_windows(results: list[AsrResult]) -> list[Segment]:
    """Собрать плоский список сегментов по окнам (глобальные таймкоды)."""
    out: list[Segment] = []
    for r in results:
        out.extend(r.segments)
    return out
