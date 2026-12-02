"""Критические классы слов (NegAcc / NumER / TermAcc) — BENCHMARK_PLAN.md §4."""

from __future__ import annotations

import re
from dataclasses import dataclass

NEGATIONS = {"не", "ни", "нет", "без", "нельзя", "никогда", "ничего", "никто", "никак", "нигде"}

DIGITS = re.compile(r"\d")
MONTHS = {
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
}


@dataclass
class CriticalStats:
    neg_total: int = 0
    neg_ok: int = 0
    num_total: int = 0
    num_ok: int = 0
    term_total: int = 0
    term_ok: int = 0


def classify(tokens: list[str]) -> dict[str, set[int]]:
    """Индексы токенов по классам (на нормализованном контуре A)."""
    negs, nums, terms = set(), set(), set()
    for i, t in enumerate(tokens):
        if t in NEGATIONS:
            negs.add(i)
        elif DIGITS.search(t):
            nums.add(i)
        elif t.lower() in MONTHS:
            nums.add(i)  # месяц = часть даты/контекста чисел
    return {"neg": negs, "num": nums}


def critical_match(ref: list[str], hyp: list[str]) -> CriticalStats:
    """Сопоставление по выравниванию jiwer недоступно здесь — используется
    позиционное сравнение после выравнивания в run.py (см. align_stats)."""
    raise NotImplementedError
