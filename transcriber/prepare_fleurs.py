"""Этап 2: распаковать FLEURS ru (test/dev) и собрать corpus/manifest.json.

Манифест: [{id, path, ref, ref_raw, duration_s, split}] + блок _meta (хеши/лицензия).
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "corpus" / "fleurs_ru" / "data" / "ru_ru"


def sha256(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def extract(split: str) -> Path:
    tar_path = BASE / "audio" / f"{split}.tar.gz"
    out_dir = BASE / "audio" / split
    if not out_dir.exists() and tar_path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as t:
            t.extractall(out_dir)
    return out_dir


def load_tsv(split: str) -> list[dict]:
    rows = []
    for line in (BASE / f"{split}.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        uid, fname, transcription, raw = parts[0], parts[1], parts[2], parts[3]
        # колонки FLEURS: id, filename, transcription, raw_transcription,
        # characters(посимвольно), num_samples, gender — num_samples ищем правее raw
        num_samples = None
        for p in parts[4:]:
            p = p.strip()
            if p.isdigit():
                num_samples = int(p)
                break
        if num_samples is None:
            continue
        rows.append({
            "id": f"{split}_{uid}_{fname[:12]}",
            "fname": fname,
            "ref": transcription,
            "ref_raw": raw,
            "duration_s": round(num_samples / 16000, 3),
        })
    return rows


def main() -> int:
    manifest: list[dict] = []
    for split in ("dev", "test"):
        out_dir = extract(split)
        # tar может содержать вложенную папку — ищем wav рекурсивно
        wav_map = {p.name: p for p in out_dir.rglob("*.wav")}
        for r in load_tsv(split):
            wav = wav_map.get(r["fname"])
            if wav is None:
                print("MISSING WAV:", r["fname"])
                continue
            manifest.append({
                "id": r["id"], "path": str(wav.resolve()), "ref": r["ref"],
                "ref_raw": r["ref_raw"], "duration_s": r["duration_s"], "split": split,
            })
        print(split, "utterances:", sum(1 for m in manifest if m["id"].startswith(split)))

    tar_sha = sha256(BASE / "audio" / "test.tar.gz") if (BASE / "audio" / "test.tar.gz").exists() else None
    doc = {
        "_meta": {
            "source": "google/fleurs (HF), язык ru_ru",
            "license": "CC-BY-4.0 (FLEURS)",
            "splits": "dev=калибровка, test=замороженный Eval",
            "test_tar_sha256": tar_sha,
            "note": "эталон = текст чтения (человек); контур A — ref_raw (строчные), контур B — ref (с пунктуацией)",
        },
        "utterances": manifest,
    }
    out = ROOT / "corpus" / "manifest.json"
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("MANIFEST:", out, "utterances:", len(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
