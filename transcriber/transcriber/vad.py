"""Сегментация речи: Silero VAD (ONNX, локально) + сшивка, обработка блоками."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import VadParams


@dataclass(frozen=True)
class SpeechSegment:
    start_s: float
    end_s: float


class Vad:
    """Обёртка над silero-VAD из onnx-asr с консервативными параметрами.

    Обработка блоками по 600 с с контекстом ±2 с: RAM не растёт от длительности
    файла, стыки блоков не рвут сегменты.
    """

    def __init__(self, params: VadParams | None = None):
        self.params = params or VadParams()
        self._vad = None

    def load(self) -> None:
        if self._vad is None:
            import onnx_asr

            self._vad = onnx_asr.load_vad("silero")

    def segment(self, pcm: np.ndarray, sample_rate: int = 16_000) -> list[SpeechSegment]:
        """pcm — float32 mono. Возврат: речевые интервалы ≤ max_speech_s (сплит без
        overlap; спорные швы ловит детектор рисков этапа 4, окна режутся из оригинала)."""
        self.load()
        assert self._vad is not None
        if pcm.size == 0:
            return []
        p = self.params
        block_s, ctx_s = 600.0, 2.0
        segs: list[SpeechSegment] = []
        total_s = pcm.shape[0] / sample_rate
        for base in range(0, max(int(total_s), 1), int(block_s)):
            a = max(0.0, base - ctx_s)
            b = min(total_s, base + block_s + ctx_s)
            if b - a <= 0.05:
                continue
            chunk = pcm[int(a * sample_rate):int(b * sample_rate)][None, :].astype(np.float32)
            lens = np.asarray([chunk.shape[1]], dtype=np.int64)
            raw = self._vad.segment_batch(
                chunk, lens, sample_rate=sample_rate,
                min_speech_duration_ms=p.min_speech_ms,
                max_speech_duration_s=p.max_speech_s,
                min_silence_duration_ms=p.min_silence_ms,
                speech_pad_ms=p.speech_pad_ms,
            )
            for it in raw:
                for s in it:
                    sa, sb = (s.start, s.end) if hasattr(s, "start") else (s[0], s[1])
                    # глобальные секунды; клип по блоку без двойного учёта контекста
                    g0 = max(a + sa / sample_rate, float(base))
                    g1 = min(a + sb / sample_rate, float(base) + block_s, total_s)
                    if g1 - g0 > 0.05:
                        segs.append(SpeechSegment(start_s=round(g0, 4), end_s=round(g1, 4)))
        return segs
