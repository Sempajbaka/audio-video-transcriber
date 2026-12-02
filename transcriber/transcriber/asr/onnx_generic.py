"""Универсальный адаптер onnx-asr: Whisper (HF onnx-community), NeMo Parakeet/Canary, T-one.

Не сравнивать confidence между семействами: meaning описывается отдельно.
"""

from __future__ import annotations

import time

import numpy as np

from .base import AsrResult, AudioWindow, Segment, tokens_to_words
from ..config import allow_network_env, set_offline_env

CONF_BY_FAMILY = {
    "whisper": "logprob токенов авторегрессионного декодера Whisper; НЕ сравнивать с CTC/RNN-T",
    "nemo": "logprob токенов CTC/RNN-T/TDT NeMo; НЕ сравнивать с Whisper",
    "t-one": "logprob токенов CTC T-one; НЕ сравнивать с Whisper",
}


class OnnxGenericAdapter:
    def __init__(self, model: str, quantization: str | None = None,
                 language: str | None = None, allow_download: bool = False):
        family = "whisper" if "whisper" in model.lower() else ("nemo" if "nemo" in model.lower() else "t-one")
        self.name = model + (f"/{quantization}" if quantization else "")
        self.model = model
        self.quantization = quantization
        self.language = language  # строго "ru" для Whisper по плану
        self.allow_download = allow_download
        self.conf_meaning = CONF_BY_FAMILY[family]
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        import onnx_asr

        if self.allow_download:
            allow_network_env()
        else:
            set_offline_env()
        base = onnx_asr.load_model(self.model, quantization=self.quantization)
        self._model = base.with_timestamps()

    def unload(self) -> None:
        self._model = None

    def transcribe(self, window: AudioWindow) -> AsrResult:
        assert self._model is not None, "адаптер не загружен"
        t0 = time.perf_counter()
        pcm = window.pcm if isinstance(window.pcm, np.ndarray) else np.asarray(window.pcm)
        kwargs = {"language": self.language} if self.language else {}
        res = self._model.recognize(pcm, sample_rate=16_000, **kwargs)
        raw_text = (getattr(res, "text", None) or "")
        if res.tokens:
            text, words = tokens_to_words(
                tokens=list(res.tokens or []),
                timestamps_s=list(res.timestamps or []) if res.timestamps is not None else None,
                logprobs=list(res.logprobs or []) if res.logprobs is not None else None,
                win_start_s=window.start_s,
                win_end_s=window.end_s,
            )
        else:
            # Whisper HF-порт возвращает текст без пословных таймкодов
            text = raw_text.strip()
            words = []
        if not text and raw_text:
            text = raw_text.strip()
        seg = Segment(int(window.start_s * 1000), int(window.end_s * 1000), text, words)
        latency = time.perf_counter() - t0
        try:
            import os

            import psutil

            rss = psutil.Process(os.getpid()).memory_info().rss / 2**20
        except Exception:
            rss = None
        return AsrResult([seg], self.model, f"onnx-asr:{self.model}",
                         self.quantization or "fp32/fp16 (порт)",
                         self.conf_meaning, latency, rss)
