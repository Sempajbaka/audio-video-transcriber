"""Этап 4: детектор рисков (кандидаты на перепроверку второй ASR).

Вход: гипотезы ASR-1 (сегменты со словами, logprob), VAD-сегменты.
Правила (план этапа 4 + исследования 00 §3.3, 04):
 - низкая уверенность (logprob ниже динамического квантиля записи);
 - подозрительно короткий текст при активной речи;
 - лексическое зацикливание;
 - критические классы: числа, отрицания, имена (Заглавные), латиница;
 - длинная пауза на границах сегментов → контекст окна расширяется до пауз.
Пустой текст ASR-2 не считается доказательством тишины (проверяет arbiter).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .asr.base import AsrResult, Segment

LATIN = re.compile(r"[A-Za-z]{2,}")
NEGATIONS = {"не", "ни", "нет", "без", "нельзя", "никогда", "ничего", "никто", "никак", "нигде"}
CAP_WORD = re.compile(r"^[А-ЯЁ][а-яё]+")
NUMBER_WORDS = {
    "ноль", "один", "одна", "два", "две", "три", "четыре", "пять", "шесть", "семь",
    "восемь", "девять", "десять", "одиннадцать", "двенадцать", "тринадцать",
    "четырнадцать", "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать",
    "девятнадцать", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят",
    "семьдесят", "восемьдесят", "девяносто", "сто", "двести", "триста",
    "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот",
    "тысяча", "тысячи", "тысяч", "миллион", "миллиона", "миллионов", "миллиард",
}


@dataclass
class RiskWindow:
    start_s: float
    end_s: float
    reasons: list[str] = field(default_factory=list)
    critical_tokens: list[dict] = field(default_factory=list)


def _quantile(scores: list[float], q: float) -> float | None:
    if len(scores) < 8:
        return None  # мало данных — квантиль ненадёжен
    s = sorted(scores)
    return s[int(q * (len(s) - 1))]


def detect_risks(results: list[AsrResult], vad_segments, cfg: dict | None = None) -> list[RiskWindow]:
    cfg = cfg or {}
    low_q = cfg.get("low_conf_quantile", 0.25)
    loop_repeat = cfg.get("loop_repeat", 3)
    audit_share = cfg.get("audit_share", 0.0)  # доля случайного аудита уверенных (этап 4 п.2)

    scores = [w.score for r in results for seg in r.segments for w in seg.words if w.score is not None]
    q_thr = _quantile(scores, low_q)
    all_segs = [seg for r in results for seg in r.segments]
    risks: list[RiskWindow] = []

    for seg in all_segs:
        words = seg.words
        text = seg.text.strip()
        reasons: list[str] = []
        crit: list[dict] = []

        # 1) низкая уверенность токенов
        if q_thr is not None:
            low = [w for w in words if w.score is not None and w.score < q_thr]
            if low:
                reasons.append(f"low_conf(<q{low_q}): {len(low)} слов")

        # 2) короткий текст при длинном сегменте (потеря речи)
        dur = (seg.end_ms - seg.start_ms) / 1000
        if dur >= 6.0 and len(text.split()) < dur * 1.2:
            reasons.append(f"sparse_text: {len(text.split())} слов за {dur:.1f}с")

        # 3) зацикливание: слово повторяется подряд loop_repeat+ раз
        run_len = 1
        for i in range(1, len(words)):
            if words[i].text.lower() == words[i - 1].text.lower():
                run_len += 1
                if run_len >= loop_repeat:
                    reasons.append("loop")
                    break
            else:
                run_len = 1

        # 4) критические токены
        for w in words:
            lw = w.text.lower()
            is_neg = lw in NEGATIONS or (lw.startswith("не") and len(lw) <= 5 and lw not in {"внешне"})
            if is_neg:
                crit.append({"type": "negation", "text": w.text, "ms": [w.start_ms, w.end_ms]})
            elif any(ch.isdigit() for ch in w.text) or lw in NUMBER_WORDS:
                crit.append({"type": "number", "text": w.text, "ms": [w.start_ms, w.end_ms]})
            elif LATIN.search(w.text):
                crit.append({"type": "latin", "text": w.text, "ms": [w.start_ms, w.end_ms]})
            elif CAP_WORD.match(w.text):
                crit.append({"type": "name", "text": w.text, "ms": [w.start_ms, w.end_ms]})
        if crit:
            reasons.append(f"critical_tokens: {len(crit)}")

        if reasons:
            # расширение окна до ближайших пауз (упрощённо: ±1.5 c, затем refine по VAD)
            start_s = max(0.0, seg.start_ms / 1000 - 1.5)
            end_s = seg.end_ms / 1000 + 1.5
            risks.append(RiskWindow(start_s=start_s, end_s=end_s, reasons=reasons, critical_tokens=crit))

    # 5) случайный аудит уверенных сегментов
    if audit_share > 0:
        import random

        rng = random.Random(12345)  # фиксированный seed — воспроизводимость
        risky_starts = {round(r.start_s, 2) for r in risks}
        confident = [s for s in all_segs if round(s.start_ms / 1000, 2) not in risky_starts]
        k = int(len(confident) * audit_share)
        for seg in rng.sample(confident, min(k, len(confident))):
            risks.append(RiskWindow(start_s=seg.start_ms / 1000, end_s=seg.end_ms / 1000,
                                    reasons=["audit_sample"], critical_tokens=[]))
    return risks
