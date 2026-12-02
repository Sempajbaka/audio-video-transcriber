"""Console entry point for the worker bundled with the desktop installers."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave


def prepare_environment() -> None:
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    else:
        root = Path.home() / "Library" / "Application Support"
    os.environ.setdefault("TRANSCRIBER_JOBS", str(root / "Transcriber" / "jobs"))
    ffmpeg_dir = Path(sys.executable).parent / "ffmpeg"
    os.environ["PATH"] = str(ffmpeg_dir) + os.pathsep + os.environ.get("PATH", "")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def verify_runtime() -> None:
    import onnx_asr
    import onnxruntime
    from sklearn.cluster import KMeans
    from transcriber import media

    assert onnx_asr.load_vad and KMeans
    assert "CPUExecutionProvider" in onnxruntime.get_available_providers()
    ffmpeg_dir = Path(sys.executable).parent / "ffmpeg"
    for binary in ("ffmpeg", "ffprobe"):
        executable = ffmpeg_dir / (binary + (".exe" if os.name == "nt" else ""))
        subprocess.run([str(executable), "-version"], check=True, stdout=subprocess.DEVNULL)
    with TemporaryDirectory() as temporary:
        source = Path(temporary) / "Проверка звука.wav"
        pcm = Path(temporary) / "decoded.pcm"
        with wave.open(str(source), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0" * 32000)
        stream = media.probe(source)
        assert media.decode_to_pcm_cache(source, pcm, stream.chosen_stream) == 16000
    print("Transcriber runtime OK")


def main() -> int:
    prepare_environment()
    from transcriber.cli import main as transcribe, sweep_stale_jobs

    if sys.argv[1:] == ["--verify-runtime"]:
        verify_runtime()
        return 0
    if sys.argv[1:] == ["--sweep-stale-jobs"]:
        sweep_stale_jobs(max_age_s=0)
        return 0
    return transcribe(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
