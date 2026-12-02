"""Этап 5: детерминированное форматирование + Diff-Guardrail.

Контракт (по исследованию 01 §«Строгая политика»):
 - разрешено: пунктуация, заглавная первой буквы предложения, абзацные отступы;
 - запрещено: изменение/добавление/удаление СЛОВ, цензура, «улучшайзинг»;
 - LLM (если включена) возвращает только индексы (token_id, decision, punct_after,
   capitalize, paragraph_break_after) — валидатор отклоняет всё прочее.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ALLOWED_PUNCT = {"", ",", ".", "?", "!", ":", ";", " —", "..."}
UNK_RE = re.compile(r"^⟦UNK_\d+⟧$|^\[неразборчиво\]$")


@dataclass
class Edit:
    token_id: int
    decision: str                     # keep_raw | select_candidate | punct_only
    candidate_idx: int | None = None
    capitalize: bool = False
    punct_after: str = ""
    paragraph_break_after: bool = False


def validate_and_apply(tokens: list[str], edits: list[Edit], locked_ids: set[int] | None = None,
                       candidates: dict[int, list[str]] | None = None) -> tuple[list[str], list[dict]]:
    """Детерминированный валидатор. Возвращает (выходные токены, audit-список)."""
    locked_ids = locked_ids or set()
    candidates = candidates or {}
    audit: list[dict] = []
    out: list[str] = []
    by_id = {e.token_id: e for e in edits}

    if len(by_id) != len(tokens):
        audit.append({"event": "REJECT_WINDOW", "reason": "token_set_mismatch",
                      "expected": len(tokens), "got": len(by_id)})
        return tokens, audit

    for tid, tok in enumerate(tokens):
        e = by_id.get(tid)
        if e is None:
            audit.append({"event": "REJECT_EDIT", "tid": tid, "reason": "missing_edit"})
            out.append(tok)
            continue

        # 1) заблокированные токены неразборчивости неприкосновенны
        if tid in locked_ids or UNK_RE.match(tok):
            if e.decision != "punct_only" or e.candidate_idx is not None:
                audit.append({"event": "REJECT_EDIT", "tid": tid, "reason": "locked_unk_mutation"})
            out.append("[неразборчиво]" + e.punct_after if e.punct_after in ALLOWED_PUNCT else "[неразборчиво]")
            continue

        # 2) выбор кандидата только из закрытого списка ASR
        if e.decision == "select_candidate":
            cands = candidates.get(tid, [])
            if e.candidate_idx is None or not (0 <= e.candidate_idx < len(cands)):
                audit.append({"event": "REJECT_CANDIDATE", "tid": tid, "reason": "bad_index"})
                out.append(tok + (e.punct_after if e.punct_after in ALLOWED_PUNCT else ""))
                continue
            cand = cands[e.candidate_idx]
            # запрет скрытой цензуры/эллипсиса
            if ("*" in cand and "*" not in tok) or ("..." in cand and "..." not in tok):
                audit.append({"event": "REJECT_CANDIDATE", "tid": tid, "reason": "censorship_or_ellipsis"})
                out.append(tok + (e.punct_after if e.punct_after in ALLOWED_PUNCT else ""))
                continue
            audit.append({"event": "ACCEPT_CANDIDATE", "tid": tid, "from": tok, "to": cand})
            tok = cand

        elif e.decision not in ("punct_only", "keep_raw"):
            audit.append({"event": "REJECT_EDIT", "tid": tid, "reason": "unknown_decision",
                          "decision": e.decision})

        # 3) регистр: только первый символ, кроме аббревиатур в верхнем регистре
        if e.capitalize and tok and not tok.startswith("[") and not tok.isupper():
            tok = tok[0].upper() + tok[1:]

        out.append(tok + (e.punct_after if e.punct_after in ALLOWED_PUNCT else ""))

    return out, audit


_LEXICAL_RE = re.compile(r"[\wа-яё-]+", re.UNICODE)


def _lexical_signature(text: str) -> list[str]:
    """Единая лексическая сигнатура: одна токенизация для обеих сторон сравнения."""
    return [t for t in _LEXICAL_RE.findall(text.lower().replace("ё", "е")) if t]


def verify_text_diff_fallback(raw_tokens: list[str], formatted_text: str) -> tuple[bool, str]:
    """Жёсткий пословный контроль: ни одно слово не изменилось (WER_lexical > 0 → откат).

    Обе стороны прогоняются через ОДНУ токенизацию — расхождения вида «25—30»,
    «12:00», кавычек исключены по построению."""
    import difflib

    before = _lexical_signature(" ".join(raw_tokens))
    after = _lexical_signature(formatted_text)
    if before != after:
        sm = difflib.SequenceMatcher(None, before, after)
        ops = [tag for tag, *_ in sm.get_opcodes() if tag != "equal"]
        return False, f"lexical_diff_detected:{','.join(ops)}"
    return True, "exact_word_match"


def normalize_word(w: str) -> str:
    return w.replace("ё", "е").lower().strip(".,!?;:—-«»()")


def deterministic_punctuate(words: list[str]) -> str:
    """Минимальное детерминированное оформление без изменения слов:
    заглавная после точки, сохранение исходной пунктуации ASR."""
    out = []
    cap_next = True
    for w in words:
        t = w
        if cap_next and t and not t[0].isupper() and not UNK_RE.match(t):
            t = t[0].upper() + t[1:]
        out.append(t)
        if t.endswith((".", "!", "?")):
            cap_next = True
        else:
            cap_next = False
    return " ".join(out)
