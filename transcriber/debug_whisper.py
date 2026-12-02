"""Отладка Whisper: сырые текст/токены/таймкоды на 30 с русской речи."""
import onnx_asr
from transcriber.config import TESTS_MEDIA_DIR
from transcriber.media import PcmSource, decode_to_pcm_cache, probe
from transcriber.config import PROJECT_ROOT
from transcriber.asr.base import AudioWindow

SRC = TESTS_MEDIA_DIR / "Ru-Russian language part 3 Writing.oga"
info = probe(SRC)
tmp = PROJECT_ROOT / "jobs" / "dbg.pcm"
n = decode_to_pcm_cache(SRC, tmp, info.chosen_stream)
src = PcmSource(tmp, n)
win = AudioWindow(pcm=src.window(60.0, 90.0), start_s=60.0, end_s=90.0, source_path=str(SRC))

for q in ("int8", None):
    try:
        m = onnx_asr.load_model("onnx-community/whisper-large-v3-turbo", quantization=q)
        ts = m.with_timestamps()
        res = ts.recognize(win.pcm, sample_rate=16000, language="ru")
        print("=== quantization:", q)
        print("text :", (res.text or "")[:200])
        print("tokens:", (res.tokens or [])[:14])
        print("timestamps:", (res.timestamps or [])[:10])
        plain = m.recognize(win.pcm, sample_rate=16000, language="ru")
        print("plain text:", (plain if isinstance(plain, str) else getattr(plain, 'text', ''))[:200])
    except Exception as exc:
        print("=== quantization:", q, "FAILED", type(exc).__name__, str(exc)[:160])

src.close()
tmp.unlink(missing_ok=True)
