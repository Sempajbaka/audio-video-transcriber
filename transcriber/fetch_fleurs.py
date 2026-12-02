"""Этап 2: скачать test/dev сплиты FLEURS ru_ru (человеческие эталоны чтения).

google/fleurs — публичный исследовательский датасет Google (CC-BY-4.0).
"""
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "corpus" / "fleurs_ru"

res = snapshot_download(
    repo_id="google/fleurs",
    repo_type="dataset",
    allow_patterns=[
        "data/ru_ru/audio/test.tar.gz",
        "data/ru_ru/audio/dev.tar.gz",
        "data/ru_ru/test.tsv",
        "data/ru_ru/dev.tsv",
    ],
    local_dir=DST,
    max_workers=4,
)
print("DOWNLOADED:", res)
