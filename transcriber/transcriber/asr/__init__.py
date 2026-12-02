from .base import AsrAdapter, AsrResult, AudioWindow, Segment, Word  # noqa: F401
from .gigam_onnx import GigaamOnnxAdapter  # noqa: F401
from .onnx_generic import OnnxGenericAdapter  # noqa: F401

SUPPORTED_MODELS = {
    "gigaam-v3-e2e-rnnt": GigaamOnnxAdapter,
    "gigaam-v3-e2e-ctc": GigaamOnnxAdapter,
    "gigaam-v3-rnnt": GigaamOnnxAdapter,
    "gigaam-v3-ctc": GigaamOnnxAdapter,
    "nemo-parakeet-tdt-0.6b-v3": OnnxGenericAdapter,
    "nemo-parakeet-tdt-0.6b-v2": OnnxGenericAdapter,
    "t-tech/t-one": OnnxGenericAdapter,
    "onnx-community/whisper-large-v3-turbo": OnnxGenericAdapter,
}


def get_adapter(model: str, quantization: str | None = None, allow_download: bool = False):
    """Единая фабрика адаптеров (этап 3): одинаковые окна, разные семейства.

    Whisper int8 (onnx-community) подтверждённо возвращает пустой текст на русской
    речи — Whisper по умолчанию идёт в fp16 ( RAM ~2–3 ГБ, укладывается в профили).
    """
    cls = SUPPORTED_MODELS.get(model)
    if cls is None:
        raise KeyError(f"модель не поддерживается адаптерами: {model}")
    if "whisper" in model.lower():
        quantization = None          # int8-вариант Whisper подтверждённо пуст на русской речи
    if "t-one" in model.lower() or "t1" in model.lower():
        quantization = None          # у t-tech/t-one нет int8-весов в репозитории
    if cls is GigaamOnnxAdapter:
        return cls(variant=model, quantization=quantization, allow_download=allow_download)
    # Whisper — строго language="ru" (план §Контроль языкового режима)
    lang = "ru" if "whisper" in model.lower() else None
    return cls(model=model, quantization=quantization, language=lang, allow_download=allow_download)
