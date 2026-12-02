"""Однократная загрузка весов: GigaAM v3 (e2e_rnnt, rnnt) int8 + Silero VAD."""
import onnx_asr

for variant in ("gigaam-v3-e2e-rnnt", "gigaam-v3-rnnt"):
    print("loading", variant, "...", flush=True)
    m = onnx_asr.load_model(variant, quantization="int8")
    print("OK", variant, flush=True)

print("loading silero VAD ...", flush=True)
v = onnx_asr.load_vad("silero")
print("OK vad", flush=True)
print("ALL WEIGHTS READY", flush=True)
