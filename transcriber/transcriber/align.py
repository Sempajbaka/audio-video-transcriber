"""Этап 4: выравнивание гипотез ASR-1/ASR-2 по времени и словам (time-anchored).

Слои: surface (как произнесено) и canon (нормализация для сравнения).
Ключи фонетического сходства — упрощённо (транслит латиницы ↔ кириллицы).
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass

from .asr.base import Word


def canon_word(w: str) -> str:
    t = w.replace("ё", "е").lower()
    t = re.sub(r"[^\wа-я-]", "", t, flags=re.UNICODE)
    return t


def phonetic_key(w: str) -> str:
    """Грубый фонетический ключ: кириллица ↔ латиница по звучанию (для терминологии)."""
    t = canon_word(w)
    if re.fullmatch(r"[a-z-]+", t):
        # сначала двухсимвольные сочетания, затем односимвольные
        for k, v in (("sch", "щ"), ("sh", "ш"), ("ch", "ч"), ("ts", "ц"), ("ya", "я"), ("yu", "ю")):
            t = t.replace(k, v)
        single = str.maketrans({
            "a": "а", "b": "б", "v": "в", "g": "г", "d": "д", "e": "е", "z": "з",
            "i": "и", "y": "й", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о",
            "p": "п", "r": "р", "s": "с", "t": "т", "u": "у", "f": "ф", "h": "х",
            "c": "к", "w": "в", "j": "й",
        })
        t = t.translate(single).replace("x", "кс").replace("q", "к")
    return t


@dataclass
class AlignedSlot:
    start_ms: int
    end_ms: int
    words: dict[str, Word | None]      # model -> слово (None = пропуск/ε-дуга)
    conflict: bool
    critical_class: str | None         # negation|number|latin|name|None


def time_anchor_align(
    primary: dict[str, list[Word]],
    secondary: dict[str, list[Word]],
    max_gap_ms: int = 400,
) -> list[AlignedSlot]:
    """Выравнивание через общий таймлайн: слова разных моделей сопоставляются
    при перекрытии интервалов (±max_gap_ms по центрам). Это DP-суррогат,
    достаточный для этапа 4: ложные «перескоки времени» исключены по построению."""
    events: list[tuple[int, str, str, Word]] = []
    for model, words in primary.items():
        for w in words:
            events.append((w.start_ms, model, w.text, w))
    for model, words in secondary.items():
        for w in words:
            events.append((w.start_ms, model, w.text, w))
    events.sort(key=lambda e: e[0])

    # кластеризация по перекрытию: группа слов с пересекающимися интервалами
    slots: list[AlignedSlot] = []
    group: list[tuple[str, str, Word]] = []
    g_end = -1
    for start_ms, model, text, w in events:
        end_ms = w.end_ms
        if group and start_ms > min(g_end, end_ms) + max_gap_ms:
            slots.append(_make_slot(group))
            group, g_end = [], -1
        group.append((model, text, w))
        g_end = max(g_end, end_ms)
    if group:
        slots.append(_make_slot(group))
    return slots


def _make_slot(group: list[tuple[str, str, Word]]) -> AlignedSlot:
    words: dict[str, Word | None] = {}
    start_ms = min(w.start_ms for _, _, w in group)
    end_ms = max(w.end_ms for _, _, w in group)
    canon_vals: set[str] = set()
    critical: str | None = None
    for model, text, w in group:
        prev = words.get(model)
        if prev is None:
            words[model] = w
        else:
            # несколько слов одной модели в узле: сохраняем длиннейшее (склейка BPE)
            if len(text) > len(prev.text):
                words[model] = w
        c = canon_word(text)
        if c:
            canon_vals.add(c)
        lw = text.lower()
        if lw in {"не", "ни", "нет"} or lw.startswith("не") and len(lw) <= 5:
            critical = "negation"
        elif any(ch.isdigit() for ch in text):
            critical = "number"
        elif re.fullmatch(r"[A-Za-z-]+", text) and len(text) > 2:
            critical = "latin"
    conflict = len({p for p in (canon_word(words[m].text) for m in words if words[m]) if p}) > 1 \
        or any(words.get(m) is None for m in group_models(words))
    return AlignedSlot(start_ms, end_ms, words, conflict, critical)


def group_models(words: dict[str, Word | None]) -> set[str]:
    return set(words.keys())


def slots_to_nodes(slots: list[AlignedSlot]) -> list[AlignedSlot]:
    return slots


def word_diff_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def strip_combining(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
