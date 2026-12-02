"""Этап 8: собрать версии библиотек, хеши весов и объёмы в docs для релиза.

Запуск: python collect_versions.py  →  VERSIONS.md в корне проекта.
"""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version as pkg_version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "VERSIONS.md"

PIP_PKGS = ["onnx-asr", "onnxruntime", "numpy", "jiwer", "psutil", "huggingface-hub",
            "scikit-learn", "scipy"]

WEIGHT_PATTERNS = [
    "models--istupakov--gigaam-v3-onnx/snapshots/*/*.onnx",
    "models--istupakov--gigaam-v3-onnx/snapshots/*/v3_*vocab.txt",
    "models--istupakov--silero-vad-onnx/snapshots/*/*.onnx",
    "models--onnx-community--whisper-large-v3-turbo/snapshots/**/encoder_model.onnx",
    "models--t-tech--t-one/snapshots/*/model.onnx",
    "models--sonic-speech--parakeet-tdt-0.6b-v3/snapshots/**/encoder-model*.onnx",
    "models--Wespeaker--wespeaker-voxceleb-campplus/snapshots/*/voxceleb_CAM++.onnx",
]

LICENSES = {
    "gigaam-v3-onnx": "MIT (веса ai-sage/GigaAM-v3, порт istupakov)",
    "silero-vad-onnx": "MIT (snakers4/silero-vad)",
    "whisper-large-v3-turbo": "MIT (веса OpenAI; порт onnx-community)",
    "parakeet-tdt-0.6b-v3": "CC-BY-4.0 (NVIDIA) — атрибуция обязательна при дистрибуции",
    "t-one": "Apache-2.0 (t-tech)",
    "wespeaker-voxceleb-campplus": "Apache-2.0 (Wespeaker) — speaker-эмбеддинги для диаризации",
    "onnx-asr / onnxruntime / numpy": "MIT",
    "jiwer": "MIT",
    "psutil": "BSD-3",
    "scikit-learn": "BSD-3 (диаризация: k-means + silhouette)",
    "ffmpeg (dev-сборка Windows)": "GPL-сборка gyan.dev — ТОЛЬКО для разработки; в .app поставлять LGPL-сборку",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    lines = [
        "# VERSIONS.md — зафиксированные версии, хеши весов, лицензии (этап 8, задача 5)",
        "",
        f"Дата фиксации: 2026-11-20 · Среда: {platform.platform()}",
        "",
        "## Библиотеки",
        "",
    ]
    for pkg in PIP_PKGS:
        try:
            lines.append(f"- {pkg} == {pkg_version(pkg)}")
        except Exception:
            lines.append(f"- {pkg} — не установлен")

    ff = ROOT / "tools" / "ffmpeg" / "bin" / "ffprobe.exe"
    if ff.exists():
        lines.append(f"- ffmpeg/ffprobe: 9.0.2-essentials_build-www.gyan.dev (GPL, dev-only)")

    lines += ["", "## Веса моделей (фактические файлы в HF-кеше)", ""]
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    total_mb = 0.0
    for pattern in WEIGHT_PATTERNS:
        for f in sorted(cache.glob(pattern)):
            h = sha256(f)
            mb = f.stat().st_size / 2**20
            total_mb += mb
            lines.append(f"- `{f.relative_to(cache)}` — {mb:.1f} МБ — SHA256 `{h[:16]}…`")
    lines += ["", f"**Суммарный объём зафиксированных весов: {total_mb / 1024:.2f} ГБ.**", ""]

    lines += ["## Лицензии и офлайн-политика", ""]
    for k, v in LICENSES.items():
        lines.append(f"- **{k}** — {v}")
    lines += [
        "",
        "- Офлайн-политика: после однократной загрузки весов устанавливаются `HF_HUB_OFFLINE=1`, "
        "`TRANSFORMERS_OFFLINE=1` (cli.py / adapter.load()); сетевых обращений при транскрибации нет.",
        "- Все логи и job-JSON локальны (`jobs/<uuid>/`), удаляются вместе с каталогом задания; "
        "телеметрии и внешних отправок нет.",
        "- Обновление весов = повторный bench на замороженном Eval (правило плана §5).",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved:", OUT, f"| weights total {total_mb / 1024:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
