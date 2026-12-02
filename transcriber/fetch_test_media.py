"""Скачать 2 короткие русские аудиозаписи Spoken Wikipedia (Commons, свободные лицензии).

Правило честности: эталонов у нас нет — записи нужны для smoke-прогона ASR и
сравнения вариантов e2e_rnnt vs rnnt (различия выводов), НЕ для метрик WER.
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

MEDIA = Path(__file__).resolve().parents[1] / "tests_media"
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "TranscriberTestMediaFetcher/0.1 (https://example.invalid; local offline ASR dev; contact: none)"}


def open_with_retry(url: str, timeout: int = 180):
    import time

    for attempt in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 2:
                wait = 45 * (attempt + 1)
                print(f"429, waiting {wait}s...")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


def api(params: dict) -> dict:
    import time

    time.sleep(1.0)
    params = dict(params, format="json")
    with open_with_retry(API + "?" + urllib.parse.urlencode(params), timeout=60) as r:
        return json.loads(r.read().decode())


def main() -> int:
    MEDIA.mkdir(exist_ok=True)
    search = api({
        "action": "query", "list": "search", "srnamespace": "6",
        "srsearch": "Spoken Wikipedia Russian filetype:audio", "srlimit": "30",
    })
    files = [m["title"] for m in search["query"]["search"]
             if m["title"].lower().endswith((".ogg", ".oga"))]
    print(f"search hits: {len(files)}")
    picked = []
    for title in files:
        if len(picked) >= 2:
            break
        info = api({"action": "query", "titles": title, "prop": "imageinfo",
                    "iiprop": "url|size|metadata", "formatversion": "2"})
        page = info["query"]["pages"][0]
        ii = (page.get("imageinfo") or [{}])[0]
        url, size = ii.get("url"), ii.get("size", 0)
        if not url or size > 12 * 2**20:  # ≤12 МБ
            continue
        name = title.replace("File:", "").replace("/", "_")
        dest = MEDIA / name
        if not dest.exists():
            import time

            time.sleep(2.0)
            with open_with_retry(url, timeout=300) as r, dest.open("wb") as f:
                shutil.copyfileobj(r, f)
        # длительность локально через ffprobe
        _, ffprobe = None, None
        try:
            from transcriber.config import find_ffmpeg

            _, ffprobe = find_ffmpeg()
        except Exception:
            pass
        dur = 0.0
        if ffprobe:
            out = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
                                  "-of", "json", str(dest)], capture_output=True, text=True)
            try:
                dur = float(json.loads(out.stdout)["format"]["duration"])
            except Exception:
                dur = 0.0
        if dur < 45:
            dest.unlink(missing_ok=True)
            continue
        picked.append({"title": title, "url": url, "size": size, "duration_s": round(dur, 1)})
        print("picked:", title, dur, "s")

    prov = MEDIA / "PROVENANCE.json"
    existing = json.loads(prov.read_text(encoding="utf-8")) if prov.exists() else []
    for p in picked:
        if p["title"] not in [e.get("title") for e in existing]:
            existing.append(p)
    prov.write_text(json.dumps(existing, ensure_ascii=False, indent=1), encoding="utf-8")
    print("PROVENANCE saved; total files:", len(existing))
    return 0 if picked else 1


if __name__ == "__main__":
    import shutil

    sys.exit(main())
