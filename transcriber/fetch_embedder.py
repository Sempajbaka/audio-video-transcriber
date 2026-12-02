"""Загрузка ONNX-модели speaker-эмбеддингов: Wespeaker voxceleb CAM++.

Запуск: python fetch_embedder.py
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "Wespeaker/wespeaker-voxceleb-campplus"
FILES = ["voxceleb_CAM++.onnx", "config.yaml", "README.md"]
DEST = Path(__file__).resolve().parent / "pretrained"


def main() -> int:
    for name in FILES:
        p = hf_hub_download(REPO, name)
        size_mb = Path(p).stat().st_size / 2**20
        print(f"OK {name}: {size_mb:.1f} MB", flush=True)
        if name.endswith(".onnx"):
            import onnxruntime as ort
            sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
            for i in sess.get_inputs():
                print(f"  input: {i.name} shape={i.shape} dtype={i.type}", flush=True)
            for o in sess.get_outputs():
                print(f"  output: {o.name} shape={o.shape} dtype={o.type}", flush=True)
    DEST.mkdir(exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
