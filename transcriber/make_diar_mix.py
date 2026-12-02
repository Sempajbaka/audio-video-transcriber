"""Собрать wav-смесь двух дикторов для e2e-теста CLI --diarize."""

import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_diarization as ev  # noqa: E402
from transcriber.media import SAMPLE_RATE  # noqa: E402


def main() -> int:
    wiki_pcm = np.concatenate([ev.pcm_of(p, f"_tmp_m_wiki{i}.pcm") for i, p in enumerate(ev.WIKI)])
    round_pcm = ev.pcm_of(ev.ROUND_VIDEO, "_tmp_m_round.pcm")
    ch_x = ev.vad_chunks(wiki_pcm, 8)
    ch_y = ev.vad_chunks(round_pcm, 8)
    parts = []
    for k in range(max(len(ch_x), len(ch_y))):
        for arr in (ch_x, ch_y):
            if k < len(arr):
                parts.append(arr[k])
                parts.append(np.zeros(int(ev.GAP_S * SAMPLE_RATE), dtype=np.float32))
    mix = np.concatenate(parts)
    out = Path("..") / "tests_media" / "diar_mix_test.wav"
    pcm16 = np.clip(mix, -1.0, 1.0)
    pcm16 = (pcm16 * 32767).astype("<i2")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm16.tobytes())
    print(f"OK: {out.resolve()} ({len(mix) / SAMPLE_RATE:.1f} с)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
