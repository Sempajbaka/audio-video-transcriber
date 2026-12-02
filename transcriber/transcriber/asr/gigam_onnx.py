"""Адаптер GigaAM v3 (SberDevices, MIT) через onnx-asr / ONNX Runtime.

Варианты: gigaam-v3-e2e-rnnt | gigaam-v3-e2e-ctc | gigaam-v3-rnnt (посимвольный, дословный).
Квантование: None (fp16/fp32 исходник порта) или "int8".
"""

from __future__ import annotations

import os
import time

import numpy as np

from ..asr.base import AsrResult, AudioWindow, Segment, tokens_to_words
from ..config import allow_network_env, set_offline_env

CONF_MEANING = "средний logprob токенов CTC/RNN-T; сравнивать ТОЛЬКО внутри семейства GigaAM"


class GigaamOnnxAdapter:
    name: str

    def __init__(self, variant: str = "gigaam-v3-e2e-rnnt", quantization: str | None = None,
                 allow_download: bool = False):
        self.name = variant + (f"/{quantization}" if quantization else "")
        self.variant = variant
        self.quantization = quantization
        self.allow_download = allow_download
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        import onnx_asr

        if self.allow_download:
            allow_network_env()
        else:
            set_offline_env()
        base = onnx_asr.load_model(self.variant, quantization=self.quantization)
        self._model = base.with_timestamps()

    def unload(self) -> None:
        self._model = None  # release ONNX-сессии и память

    def transcribe(self, window: AudioWindow) -> AsrResult:
        assert self._model is not None, "адаптер не загружен"
        t0 = time.perf_counter()
        pcm = window.pcm if isinstance(window.pcm, np.ndarray) else np.asarray(window.pcm)
        res = self._model.recognize(pcm, sample_rate=16_000)
        text, words = tokens_to_words(
            tokens=list(res.tokens or []),
            timestamps_s=list(res.timestamps or []) if res.timestamps is not None else None,
            logprobs=list(res.logprobs or []) if res.logprobs is not None else None,
            win_start_s=window.start_s,
            win_end_s=window.end_s,
        )
        seg = Segment(
            start_ms=int(window.start_s * 1000),
            end_ms=int(window.end_s * 1000),
            text=text,
            words=words,
        )
        latency = time.perf_counter() - t0
        try:
            import psutil

            rss = psutil.Process(os.getpid()).memory_info().rss / 2**20
        except Exception:
            rss = None
        return AsrResult(
            segments=[seg],
            model_id=self.variant,
            checkpoint=f"onnx-asr:{self.variant}",
            quantization=self.quantization or "fp16/fp32 (порт)",
            confidence_meaning=CONF_MEANING,
            latency_s=latency,
            peak_rss_mb=rss,
        )
