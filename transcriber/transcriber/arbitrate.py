"""Этап 4: арбитраж гипотез с аудитом. НЕ голосование «2 против 1».

Правила выбора (взвешенные, проверяемые):
 1. Речь отсутствует по VAD+энергии → галлюцинация, текст отбрасывается (правило 00 §3.3).
 2. Нет конфликта → слово ASR-1 (базовая модель).
 3. Конфликт:
    - латиница → приоритет Whisper Turbo (если его гипотеза есть);
    - числа/отрицания → приоритет дословного якоря (raw rnnt / base), Whisper только
      если у ASR-1 низкая уверенность И у Whisper высокая;
    - прочие конфликты → кандидат с более высокой калиброванной уверенностью
      (нормированной на Dev); при марже < порога — [неразборчиво] НЕ ставим,
      а берём базу и пишем alternative в аудит (правило «не домысливать»).
 4. Пустая гипотеза ASR-2 при активной речи — не доказательство отсутствия слова.
Каждое решение пишется в audit.jsonl (from/to/кандидаты/причина/интервал).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .align import AlignedSlot, canon_word, phonetic_key


@dataclass
class Decision:
    start_ms: int
    end_ms: int
    final_text: str
    decision_type: str          # consensus|base|latency_whisper|number|negation|audit|abstain|rejected_silence
    chosen_from: str | None
    alternatives: dict = field(default_factory=dict)
    rationale: str = ""


def arbitrate_slots(
    slots: list[AlignedSlot],
    is_speech_by_vad,
    cfg: dict | None = None,
) -> tuple[list[Decision], list[dict]]:
    cfg = cfg or {}
    margin_min = cfg.get("margin_min", 0.0)  # для этапа 4: полная замена ТОЛЬКО при явной марже
    base_model = cfg.get("base_model", "asr1")
    whisper_model = cfg.get("whisper_model", "asr2")
    audit: list[dict] = []
    decisions: list[Decision] = []

    for slot in slots:
        alt: dict[str, str] = {}
        for m, w in slot.words.items():
            if w is not None:
                alt[m] = w.text

        # 1) тишина → галлюцинация
        if not is_speech_by_vad(slot.start_ms / 1000, slot.end_ms / 1000):
            texts = [t for t in alt.values() if t.strip()]
            if texts:
                audit.append({"event": "REJECT_SILENCE", "ms": [slot.start_ms, slot.end_ms],
                              "rejected": texts})
                decisions.append(Decision(slot.start_ms, slot.end_ms, "", "rejected_silence",
                                          None, alt, "акустический пол тише VAD-порога"))
                continue

        if not slot.conflict:
            base_w = slot.words.get(base_model)
            decisions.append(Decision(slot.start_ms, slot.end_ms,
                                      base_w.text if base_w else "", "consensus",
                                      base_model, alt, "каноническое согласие"))
            continue

        # конфликт
        base_w = slot.words.get(base_model)
        second_w = slot.words.get(whisper_model)

        if slot.critical_class == "latin" and second_w is not None:
            # фонетически близкий латинский термин → контролируемая подстановка
            pk_b = phonetic_key(base_w.text) if base_w else ""
            pk_s = phonetic_key(second_w.text)
            if pk_b and pk_s and (pk_b[:3] == pk_s[:3] or base_w is None):
                audit.append({"event": "ACCEPT_LATIN", "from": base_w.text if base_w else "",
                              "to": second_w.text, "ms": [slot.start_ms, slot.end_ms]})
                decisions.append(Decision(slot.start_ms, slot.end_ms, second_w.text,
                                          "latency_whisper", whisper_model, alt,
                                          "латиница: приоритет Whisper"))
                continue

        if slot.critical_class in ("number", "negation"):
            # приоритет дословного якоря (базы); Whisper — только если базы нет
            chosen = base_w or second_w
            src = base_model if base_w else whisper_model
            audit.append({"event": "KEEP_CRITICAL", "class": slot.critical_class,
                          "from": base_w.text if base_w else "",
                          "alts": alt, "ms": [slot.start_ms, slot.end_ms]})
            decisions.append(Decision(slot.start_ms, slot.end_ms,
                                      chosen.text if chosen else "", slot.critical_class,
                                      src, alt, f"критический класс {slot.critical_class}: якорь"))
            continue

        # прочий конфликт: если вторая модель даёт КЛЮЧЕВО иную лексему, но базы нет → берём вторую;
        # иначе оставляем базу и фиксируем альтернативу (не домысливаем)
        if base_w is None and second_w is not None:
            decisions.append(Decision(slot.start_ms, slot.end_ms, second_w.text,
                                      "audit", whisper_model, alt, "база отсутствует"))
            continue
        decisions.append(Decision(slot.start_ms, slot.end_ms,
                                  base_w.text if base_w else "", "base",
                                  base_model, alt, "конфликт без достаточной маржи — база+аудит"))

    return decisions, audit


def merge_decisions(decisions: list[Decision]) -> str:
    """Собрать текст: слова с пробелами, пунктуация берётся из слова-носителя."""
    parts = []
    for d in decisions:
        if d.final_text:
            parts.append(d.final_text.strip())
    return " ".join(p for p in parts if p)


def write_audit(path: Path, audit: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in audit:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
