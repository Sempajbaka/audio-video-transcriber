"""Этап 3: smoke-тест адаптеров Whisper Turbo / T-one / Parakeet v3 на 30 с русской речи."""
from pathlib import Path

from transcriber.asr import get_adapter
from transcriber.asr.base import AudioWindow
from transcriber.config import PROJECT_ROOT, TESTS_MEDIA_DIR

SRC = TESTS_MEDIA_DIR / "Ru-Russian language part 3 Writing.oga"
MODELS = [
    ("onnx-community/whisper-large-v3-turbo", "int8"),
    ("t-tech/t-one", None),
    ("nemo-parakeet-tdt-0.6b-v3", "int8"),
]

from transcriber.media import PcmSource, decode_to_pcm_cache, probe

info = probe(SRC)
tmp = PROJECT_ROOT / "jobs" / "smoke.pcm"
n = decode_to_pcm_cache(SRC, tmp, info.chosen_stream)
src = PcmSource(tmp, n)
win = AudioWindow(pcm=src.window(60.0, 90.0), start_s=60.0, end_s=90.0, source_path=str(SRC))

for name, q in MODELS:
    try:
        ad = get_adapter(name, quantization=q)
        ad.load()
        res = ad.transcribe(win)
        print(f"--- {name} ({q})")
        print("text:", res.segments[0].text[:220])
        print("words:", len(res.segments[0].words), "conf:", res.confidence_meaning[:60])
        ad.unload()
    except Exception as exc:
        print(f"--- {name} FAILED: {type(exc).__name__}: {str(exc)[:180]}")

src.close()
tmp.unlink(missing_ok=True)
