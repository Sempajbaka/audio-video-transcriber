"""Однократная загрузка весов второй линии ASR (этап 3)."""
import onnx_asr

for name, q in (
    ("onnx-community/whisper-large-v3-turbo", "int8"),
    ("t-tech/t-one", None),
    ("nemo-parakeet-tdt-0.6b-v3", "int8"),
):
    print("loading", name, q, "...", flush=True)
    try:
        m = onnx_asr.load_model(name, quantization=q)
        print("OK", name, flush=True)
    except Exception as exc:
        print("FAIL", name, type(exc).__name__, str(exc)[:200], flush=True)
        # fallback: без квантования
        try:
            onnx_asr.load_model(name)
            print("OK (без квантования)", name, flush=True)
        except Exception as exc2:
            print("FAIL2", name, type(exc2).__name__, str(exc2)[:200], flush=True)
print("DONE", flush=True)
