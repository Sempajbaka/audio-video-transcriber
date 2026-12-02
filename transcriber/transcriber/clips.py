"""Экспорт характерных фрагментов речи по спикерам (послушать и подписать).

Для каждого спикера выбираются самые длинные непрерывные отрезки его слов
(пауза внутри отрезка < GAP_MS), режутся до MAX_CLIP_S и пишутся в WAV рядом
с итоговым TXT: `<stem>_speakerN_K.wav`. Список — в job['diarization']['clips'].
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

GAP_MS = 700
MAX_CLIP_S = 6.0
MAX_CLIPS = 3
MIN_SPAN_S = 1.0


def contiguous_spans(word_items: list[tuple[int, int, int]],
                     speaker: int) -> list[tuple[int, int]]:
    """Отрезки [start_ms, end_ms] слов данного спикера (стык, если пауза < GAP_MS)."""
    spans: list[list[int]] = []
    for a, b, spk in word_items:
        if spk != speaker:
            continue
        if spans and a - spans[-1][1] < GAP_MS:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return [(a, b) for a, b in spans if (b - a) / 1000 >= MIN_SPAN_S]


def export_speaker_clips(word_items: list[tuple[int, int, int]],
                         pcm_window_fn, out_dir: Path, stem: str,
                         sr: int = 16000,
                         max_clip_s: float = MAX_CLIP_S,
                         max_clips: int = MAX_CLIPS,
                         max_total_s: float = 12.0) -> dict[str, list[str]]:
    """Писать WAV-фрагменты по каждому спикеру; вернуть {\"1\": [имена файлов]}.

    pcm_window_fn(start_s, end_s) -> float32 моно 16 кГц (из PcmSource или памяти).
    Выбираются длиннейшие отрезки спикера (до max_clips штук, суммарно ≤ max_total_s).
    """
    out_dir = Path(out_dir)
    speakers = sorted({spk for _, _, spk in word_items})
    clips: dict[str, list[str]] = {}
    for spk in speakers:
        spans = sorted(contiguous_spans(word_items, spk),
                       key=lambda ab: ab[1] - ab[0], reverse=True)
        picked: list[tuple[int, int]] = []
        total = 0.0
        for a, b in spans:
            if len(picked) >= max_clips or total >= max_total_s:
                break
            end = min(b, a + int(max_clip_s * 1000))
            total += (end - a) / 1000
            picked.append((a, end))
        files: list[str] = []
        for i, (a_ms, b_ms) in enumerate(sorted(picked), start=1):
            pcm = pcm_window_fn(a_ms / 1000.0, b_ms / 1000.0)
            if pcm.size == 0:
                continue
            fname = f"{stem}_speaker{spk + 1}_{i}.wav"
            pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767).astype("<i2")
            with wave.open(str(out_dir / fname), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm16.tobytes())
            files.append(fname)
        if files:
            clips[str(spk + 1)] = files
    return clips
