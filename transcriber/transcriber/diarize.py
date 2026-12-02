"""Диаризация: speaker-эмбеддинги (CAM++ ONNX) + агломеративная кластеризация.

Конвейер: VAD-сегменты → под-окна 2 с (шаг 1 с) → fbank80 (kaldi-совместимый, numpy,
dither=0) → ONNX-эмбеддинг 512 (Wespeaker voxceleb CAM++, Apache-2.0, 28 МБ) →
average-linkage по косинусной дистанции (scipy) → метки «Спикер N» по порядку появления.

Честные ограничения (этап прототипа):
- перекрытия голосов не детектируются;
- спикер назначается сегменту VAD целиком (длинные сегменты — голосованием под-окон);
- порог кластеризации калиброван на синтетической смеси двух реальных дикторов
  (eval_diarization.py), на реальных созвонах требует сверки пользователем.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOW_S = 3.0   # калибровка eval_diarization.py: 1.5 с тонут в межканальной разнице
HOP_S = 1.5      # (purity 0.51 → 1.00 на паре «wiki vs кружок»), гранулярность 1.5 с
MIN_SPEECH_S = 0.8
MIN_SILHOUETTE = 0.30  # ниже — считаем всех одним спикером (калибровка: eval_diarization.py)
MERGE_CENTROID_SIM = 0.72  # центроиды кластеров ближе этого косинуса — слияние (oversplit силуэта)


def _mel(f):
    return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def kaldi_fbank(pcm: np.ndarray, sr: int = 16000, num_mel: int = 80,
                frame_len_ms: float = 25.0, frame_shift_ms: float = 10.0) -> np.ndarray:
    """Kaldi-совместимый fbank (эквивалент torchaudio.compliance.kaldi.fbank, dither=0).

    hamming-окно (как в CLI wespeaker), preemphasis 0.97 после удаления DC,
    power-спектр, треугольные mel-фильтры (интерполяция в mel-области),
    log с полом FLT_EPSILON. CMN (вычитание среднего по времени) — в embed().
    """
    frame_len = int(sr * frame_len_ms / 1000)
    frame_shift = int(sr * frame_shift_ms / 1000)
    n_fft = 512
    if len(pcm) < frame_len:
        pcm = np.pad(pcm, (0, frame_len - len(pcm)))
    n_frames = 1 + (len(pcm) - frame_len) // frame_shift
    if n_frames < 1:
        n_frames = 1
    idx = np.arange(frame_len)
    starts = frame_shift * np.arange(n_frames)
    frames = pcm[starts[:, None] + idx[None, :]].astype(np.float64)
    frames = frames - frames.mean(axis=1, keepdims=True)  # remove DC
    pre = np.empty_like(frames)
    pre[:, 0] = frames[:, 0]
    pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]  # preemphasis
    win = 0.54 - 0.46 * np.cos(2 * np.pi * idx / (frame_len - 1))  # hamming (symmetric)
    frames = frames * win[None, :]
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    bin_freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    mel_pts = np.linspace(_mel(20.0), _mel(min(8000.0, sr / 2.0)), num_mel + 2)
    mel_bins = _mel(bin_freqs)[:, None]
    left, center, right = mel_pts[:-2][None, :], mel_pts[1:-1][None, :], mel_pts[2:][None, :]
    up = (mel_bins - left) / np.maximum(center - left, 1e-9)
    down = (right - mel_bins) / np.maximum(right - center, 1e-9)
    weights = np.where((mel_bins >= left) & (mel_bins <= center), up,
                       np.where((mel_bins > center) & (mel_bins <= right), down, 0.0))
    eps = np.finfo(np.float32).eps
    energy = spec @ weights
    return np.log(np.maximum(energy, eps)).astype(np.float32)


def find_embedder_model() -> Path:
    """HF-кеш → transcriber/pretrained/campplus.onnx. MediaError не бросаем — RuntimeError."""
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    for p in sorted(cache.glob("models--Wespeaker--wespeaker-voxceleb-campplus/snapshots/*/voxceleb_CAM++.onnx")):
        return p
    local = Path(__file__).resolve().parents[1] / "pretrained" / "campplus.onnx"
    if local.is_file():
        return local
    raise RuntimeError(
        "Модель speaker-эмбеддингов не найдена. Выполните: python transcriber/fetch_embedder.py "
        "(Wespeaker/wespeaker-voxceleb-campplus, Apache-2.0, ~28 МБ).")


class SpeakerEmbedder:
    """ONNX-эмбеддер голоса: PCM float32 → 512-мерный L2-нормированный вектор."""

    def __init__(self, model_path: str | Path | None = None):
        import onnxruntime as ort

        path = Path(model_path) if model_path else find_embedder_model()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) - 1)
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.model_path = str(path)

    def embed(self, pcm: np.ndarray) -> np.ndarray:
        # wespeaker подаёт аудио в int16-шкале (normalize=False): при log-поле
        # FLT_EPSILON тихие бины в шкале [-1,1] прилипают к полу и CMN это не компенсирует
        feats = kaldi_fbank(pcm * 32768.0)
        feats = feats - feats.mean(axis=0, keepdims=True)  # CMN per window (wespeaker diar_subseg_cmn)
        out = self.sess.run(["embs"], {"feats": feats[None].astype(np.float32)})[0][0]
        n = float(np.linalg.norm(out))
        return out / max(n, 1e-9)


_EMBEDDER: SpeakerEmbedder | None = None


def get_embedder() -> SpeakerEmbedder:
    """Ленивый синглтон: ONNX-сессия создаётся один раз на процесс."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SpeakerEmbedder()
    return _EMBEDDER


@dataclass(frozen=True)
class SubWin:
    seg_index: int
    start_s: float
    end_s: float


def make_subwindows(seg_starts: list[float], seg_ends: list[float],
                    win_s: float = WINDOW_S, hop_s: float = HOP_S) -> list[SubWin]:
    """Разбить VAD-сегменты на под-окна (шаг hop, окно ≤ win; короткий хвост присоединяется)."""
    out: list[SubWin] = []
    for si, (a, b) in enumerate(zip(seg_starts, seg_ends)):
        dur = b - a
        if dur <= 0:
            continue
        if dur <= win_s + 0.25:
            out.append(SubWin(si, a, b))
            continue
        t = a
        while t < b - 1e-6:
            e = min(t + win_s, b)
            if e - t < hop_s and out and out[-1].seg_index == si:
                # хвост короче шага — расширить предыдущее окно до конца сегмента
                prev = out.pop()
                out.append(SubWin(si, prev.start_s, b))
                break
            out.append(SubWin(si, t, e))
            t += hop_s
    return out


def cluster_windows(vectors: np.ndarray, num_speakers: int | None = None,
                    threshold: float | None = None) -> list[int]:
    """Сферический k-means по L2-нормированным векторам + слияние близких центроидов.

    num_speakers=N — ровно N кластеров; иначе k=2..6 выбирается по силуэту (косинус),
    затем кластеры с центроидами ближе MERGE_CENTROID_SIM сливаются (силуэт склонен
    к oversplit'у), при лучшем силуэте ниже MIN_SILHOUETTE — один спикер.
    (AHC average-linkage проверена и отбракована: «цепляется» на разрежённых
    кластерах — debug_windows.py: purity 0.53 против 0.95 у nearest-centroid.)
    """
    del threshold  # совместимость сигнатуры; k-means порог не использует
    n = len(vectors)
    if n == 0:
        return []
    if n == 1:
        return [0]
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    # 1) стартовое разбиение: лучший силуэт по k=2..6 (силуэт склонен к oversplit'у)
    best_k, best_s, best_labels = 1, -1.0, [0] * n
    for k in range(2, min(6, n - 1) + 1):
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(vectors)
        s = float(silhouette_score(vectors, lab, metric="cosine"))
        if s > best_s:
            best_k, best_s, best_labels = k, s, lab
    labels = np.array(best_labels)

    if num_speakers is not None:
        target = max(1, min(int(num_speakers), n))
        if best_k < target:
            # силуэт сказал «меньше спикеров, чем просили» — режем напрямую
            return KMeans(n_clusters=target, n_init=10, random_state=0).fit_predict(vectors).tolist()
    else:
        if best_s < MIN_SILHOUETTE:
            return [0] * n  # уверенного второго голоса нет → один спикер
        target = None

    # 2) слияние ближайших центроидов: авто — пока косинус пары >= MERGE_CENTROID_SIM;
    #    форс — пока кластеров больше запрошенного (единый механизм обоих путей)
    while True:
        uniq = sorted(set(labels.tolist()))
        if len(uniq) <= (target if target is not None else 1):
            break
        cents = np.stack([vectors[labels == c].mean(axis=0) for c in uniq])
        cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-9)
        sims = cents @ cents.T
        np.fill_diagonal(sims, -2.0)
        i, j = np.unravel_index(int(np.argmax(sims)), sims.shape)
        if target is None and float(sims[i, j]) < MERGE_CENTROID_SIM:
            break
        labels[labels == uniq[j]] = uniq[i]
    return labels.tolist()


def assign_speakers(subwins: list[SubWin], labels: list[int],
                    seg_starts: list[float], seg_ends: list[float]) -> tuple[list[int], int]:
    """Голосование под-окон за спикера сегмента + перенумерация по порядку появления."""
    votes: dict[int, dict[int, float]] = {}
    for sw, lab in zip(subwins, labels):
        votes.setdefault(sw.seg_index, {})
        votes[sw.seg_index][lab] = votes[sw.seg_index].get(lab, 0.0) + (sw.end_s - sw.start_s)
    raw: list[int] = []
    for si in range(len(seg_starts)):
        if si in votes:
            raw.append(max(votes[si].items(), key=lambda kv: kv[1])[0])
        else:
            raw.append(0)
    # перенумерация по первому появлению → «Спикер 1..N»
    remap: dict[int, int] = {}
    ordered: list[int] = []
    for lab in raw:
        if lab not in remap:
            remap[lab] = len(remap)
        ordered.append(remap[lab])
    return ordered, len(remap)


def diarize_windows(seg_starts: list[float], seg_ends: list[float],
                    pcm_window_fn, num_speakers: int | None = None,
                    progress=None) -> tuple[list[SubWin], list[int], dict]:
    """Эмбеддинги под-окон по готовым VAD-сегментам + кластеризация.

    pcm_window_fn(start_s, end_s) -> np.ndarray float32 (16 кГц моно).
    Возвращает (под-окна, метки кластеров, диагностика).
    """
    keep = [i for i, (a, b) in enumerate(zip(seg_starts, seg_ends)) if b - a >= MIN_SPEECH_S]
    if not keep:
        return [], [], {"n_windows": 0}
    subwins = make_subwindows([seg_starts[i] for i in keep], [seg_ends[i] for i in keep])
    embedder = get_embedder()
    vecs = np.zeros((len(subwins), 512), dtype=np.float32)
    for wi, sw in enumerate(subwins):
        vecs[wi] = embedder.embed(pcm_window_fn(sw.start_s, sw.end_s))
        if progress is not None:
            try:
                progress("Разделение по спикерам", (wi + 1) / max(len(subwins), 1))
            except Exception:
                pass
    labels = cluster_windows(vecs, num_speakers=num_speakers)
    sim_same, sim_diff = _same_diff_stats(vecs, labels)
    diag = {
        "n_windows": len(subwins),
        "model": embedder.model_path,
        "k_clusters": len(set(labels)),
        "num_speakers_requested": num_speakers,
        "cos_same_mean": round(sim_same, 4),
        "cos_diff_mean": round(sim_diff, 4) if sim_diff is not None else None,
    }
    return subwins, labels, diag


def speaker_for_time(t_s: float, subwins: list[SubWin], labels: list[int]) -> int:
    """Метка кластера для момента времени: ближайшее под-окно по центру."""
    if not subwins:
        return 0
    best_i, best_d = 0, float("inf")
    for i, sw in enumerate(subwins):
        d = abs((sw.start_s + sw.end_s) / 2 - t_s)
        if d < best_d:
            best_i, best_d = i, d
    return labels[best_i]


def diarize_speaker_labels(seg_starts: list[float], seg_ends: list[float],
                           pcm_window_fn, num_speakers: int | None = None,
                           threshold: float | None = None,
                           progress=None) -> tuple[list[int], int, dict]:
    """Совместимость: метки на уровне VAD-сегментов (голосование под-окон)."""
    subwins, labels, diag = diarize_windows(seg_starts, seg_ends, pcm_window_fn,
                                            num_speakers=num_speakers, progress=progress)
    if not subwins:
        return [], 0, diag
    votes: dict[int, dict[int, float]] = {}
    for sw, lab in zip(subwins, labels):
        votes.setdefault(sw.seg_index, {})
        votes[sw.seg_index][lab] = votes[sw.seg_index].get(lab, 0.0) + (sw.end_s - sw.start_s)
    raw = [max(votes[i].items(), key=lambda kv: kv[1])[0] if i in votes else 0
           for i in range(len(seg_starts))]
    remap: dict[int, int] = {}
    ordered = []
    for lab in raw:
        if lab not in remap:
            remap[lab] = len(remap)
        ordered.append(remap[lab])
    return ordered, len(remap), diag


def _same_diff_stats(vecs: np.ndarray, labels: list[int]) -> tuple[float, float | None]:
    sims = vecs @ vecs.T
    same, diff = [], []
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            (same if labels[i] == labels[j] else diff).append(float(sims[i, j]))
    mean_same = float(np.mean(same)) if same else 0.0
    mean_diff = float(np.mean(diff)) if diff else None
    return mean_same, mean_diff


def render_txt(texts: list[str], speakers: list[int] | None) -> str:
    """TXT: с диаризацией — [Спикер N] перед сменой говорящего; без — как раньше."""
    if speakers is None:
        return "\n".join(t for t in texts if t)
    lines: list[str] = []
    cur = -1
    for txt, spk in zip(texts, speakers):
        if not txt:
            continue
        if spk != cur:
            lines.append(f"[Спикер {spk + 1}] {txt}")
            cur = spk
        else:
            lines.append(txt)
    return "\n".join(lines)
