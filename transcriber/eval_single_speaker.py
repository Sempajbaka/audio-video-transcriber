"""Негативный контроль: однодикторные записи должны давать 1 спикера (авто-k)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from transcriber.vad import Vad
from transcriber.diarize import diarize_speaker_labels
import eval_diarization as ev


def main() -> int:
    ok = True
    for name, paths in (("wiki", ev.WIKI), ("round", [ev.ROUND_VIDEO])):
        pcm = np.concatenate([ev.pcm_of(p, f"_tmp_single_{name}{i}.pcm")
                              for i, p in enumerate(paths)])
        segs = Vad().segment(pcm)
        starts = [float(s.start_s) for s in segs]
        ends = [float(s.end_s) for s in segs]

        def win_fn(a, b):
            return pcm[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)]

        spk, k, diag = diarize_speaker_labels(starts, ends, win_fn)
        status = "PASS" if k == 1 else "FAIL"
        ok = ok and (k == 1)
        print(f"{name}: {k} спикеров предсказано (ожидался 1) → {status} "
              f"(окон {diag.get('n_windows')})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    from transcriber.media import SAMPLE_RATE
    raise SystemExit(main())
