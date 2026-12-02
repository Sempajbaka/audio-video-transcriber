"""Перезапись TXT с именами спикеров по job.json.

Запуск: python -m transcriber.names <job.json> -o out.txt --names "1=Павел,2=Мама"
Имена также подхватываются из <job>.speakers.json (его пишет GUI).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_names(raw: str) -> dict[int, str]:
    """'1=Павел, 2=Мама' → {1: 'Павел', 2: 'Мама'}."""
    out: dict[int, str] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k.strip().isdigit() and v.strip():
            out[int(k.strip())] = v.strip()
    return out


def render_named_txt(job: dict, names: dict[int, str]) -> str:
    """Тот же рендер, что в cli._build_transcript, но с именами и по job-словарю."""
    segments = job.get("segments") or []
    if not segments or segments[0].get("speaker") is None:
        return job.get("transcript", "")

    def name_of(spk: int) -> str:
        return names.get(spk + 1) or f"Спикер {spk + 1}"

    lines: list[str] = []
    prev = None
    for seg in segments:
        spk = seg.get("speaker")
        text = seg.get("text") or ""
        words = seg.get("words") or []
        ws = [w.get("speaker") for w in words]
        if spk is None or not text:
            continue
        if len(set(ws)) <= 1:
            if spk != prev:
                lines.append(f"[{name_of(spk)}] {text}")
            else:
                lines.append(text)
            prev = spk
            continue
        runs: list[tuple[int, list[str]]] = []
        cur, buf = ws[0], []
        for w, s in zip(words, ws):
            if s != cur and buf:
                runs.append((cur, buf))
                buf = []
                cur = s
            buf.append(w.get("t") or "")
        if buf:
            runs.append((cur, buf))
        for s, buf in runs:
            lines.append(f"[{name_of(s)}] " + " ".join(buf))
        prev = runs[-1][0]
    return "\n".join(lines)


def load_names(job_path: Path, extra: dict[int, str] | None = None) -> dict[int, str]:
    """Имена из <job>.speakers.json (если есть) + переданные явно (приоритет)."""
    names: dict[int, str] = {}
    sidecar = Path(job_path).with_suffix(".speakers.json")
    if sidecar.is_file():
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            names = {int(k): str(v) for k, v in data.items() if str(v).strip()}
        except (ValueError, OSError):
            pass
    if extra:
        names.update(extra)
    return names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="transcriber.names",
                                 description="Переписать TXT с именами спикеров")
    ap.add_argument("job", help="путь к job.json")
    ap.add_argument("-o", "--out", required=True, help="куда писать TXT")
    ap.add_argument("--names", default="", help='имена в формате "1=Павел,2=Мама"')
    ap.add_argument("--no-sidecar", action="store_true",
                    help="не подхватывать <job>.speakers.json")
    args = ap.parse_args(argv)

    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    names = {} if args.no_sidecar else load_names(args.job)
    names.update(parse_names(args.names))
    if not names:
        print("[ошибка] имена не заданы: --names или <job>.speakers.json", file=sys.stderr)
        return 2
    text = render_named_txt(job, names)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"OK: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
