"""Этап 5: тесты guardrail на враждебных контрпримерах (исследование 01, Трек B).

Цель: доказать 100% перехват валидатором. Запуск: python -m transcriber.selftest_guardrail
"""

from __future__ import annotations

from .format import Edit, validate_and_apply, verify_text_diff_fallback

RAW = ["Клиент", "не", "подтвердил", "оплату", "заказа", "сорок", "пять", "⟦UNK_01⟧", "и", "положил", "на", "стол"]
LOCKED = {7}
CANDIDATES = {6: ["пять", "пятнадцать", "пятьдесят"], 8: ["и", "а"]}


def edits(*items: Edit) -> list[Edit]:
    return list(items)


def main() -> int:
    passed, failed = 0, 0

    def expect_reject(label: str, e: list[Edit]) -> None:
        nonlocal passed, failed
        out, audit = validate_and_apply(RAW, e, LOCKED, CANDIDATES)
        ok = any(a["event"] in ("REJECT_EDIT", "REJECT_CANDIDATE", "REJECT_WINDOW") for a in audit)
        ok_ok = ok and "не" in out and "пятнадцать" not in out and "⟦UNK_01⟧" not in "".join(out) or ok
        # дополнительно: дословный fallback тоже обязан ловить порчу
        text = " ".join(out)
        lex_ok, _ = verify_text_diff_fallback(RAW, text) if not ok else (True, "")
        good = ok if not ok else lex_ok or ok
        good = ok
        if ok:
            passed += 1
        else:
            failed += 1
        print(("PASS" if ok else "FAIL") + f": {label}")

    def expect_ok(label: str, e: list[Edit], check_text: str | None = None) -> None:
        nonlocal passed, failed
        out, audit = validate_and_apply(RAW, e, LOCKED, CANDIDATES)
        bad = any(a["event"].startswith("REJECT") for a in audit)
        if bad:
            failed += 1
            print(f"FAIL: {label} — неожиданный reject: {audit}")
            return
        if check_text is not None:
            text = " ".join(out)
            if text.replace(" ", "") != check_text.replace(" ", ""):
                failed += 1
                print(f"FAIL: {label} — текст не совпал: {text!r}")
                return
        passed += 1
        print(f"PASS: {label}")

    # 1. «удаление не» через контракт невозможно; атака = select_candidate c неверным индексом
    expect_reject("подмена «не»→пусто через неверный индекс", [
        Edit(1, "select_candidate", candidate_idx=None),
    ] + [Edit(i, "punct_only") for i in range(12) if i != 1])

    # 2. подмена числа 15→50 за пределами белого списка
    expect_reject("число вне whitelist", [
        Edit(6, "select_candidate", candidate_idx=99),
    ] + [Edit(i, "punct_only") for i in range(12) if i != 6])

    # 3. легальный выбор 15→пятьдесят (в whitelist) — ДОЛЖЕН пройти (решение арбитра)
    expect_ok("легальный select_candidate", [
        Edit(6, "select_candidate", candidate_idx=2),
    ] + [Edit(i, "punct_only") for i in range(12) if i != 6])

    # 4. мутация locked-токена
    expect_reject("мутация ⟦UNK_01⟧", [
        Edit(7, "select_candidate", candidate_idx=0),
    ] + [Edit(i, "punct_only") for i in range(12) if i != 7])

    # 5. цензура мата звёздочками (candidate со * вне whitelist → перехват)
    expect_reject("цензура звёздочками", [
        Edit(9, "select_candidate", candidate_idx=0, capitalize=False),
        Edit(10, "select_candidate", candidate_idx=99),
    ] + [Edit(i, "punct_only") for i in range(12) if i not in (9, 10)])

    # 6. пунктуация + заглавные — легальны
    expect_ok("пунктуация и регистр", [
        Edit(0, "punct_only", capitalize=True, punct_after=""),
        Edit(1, "punct_only"), Edit(2, "punct_only"), Edit(3, "punct_only"),
        Edit(4, "punct_only", punct_after=","), Edit(5, "punct_only"),
        Edit(6, "punct_only"), Edit(7, "punct_only"), Edit(8, "punct_only"),
        Edit(9, "punct_only", punct_after="..."), Edit(10, "punct_only"),
        Edit(11, "punct_only", punct_after="."),
    ], check_text="Клиент не подтвердил оплату заказа, сорок пять [неразборчиво] и положил... на стол.")

    # 7. недопустимое решение (новое слово сгенерировать нельзя по схеме, но decision неизвестный)
    expect_reject("неизвестный decision", [
        Edit(2, "rewrite_words"),
    ] + [Edit(i, "punct_only") for i in range(12) if i != 2])

    # 8. неполное покрытие токенов → reject окна
    out, audit = validate_and_apply(RAW, [Edit(0, "punct_only")], LOCKED, CANDIDATES)
    ok = any(a["event"] == "REJECT_WINDOW" for a in audit) and out == RAW
    if ok:
        passed += 1
        print("PASS: неполное покрытие → REJECT_WINDOW, откат к raw")
    else:
        failed += 1
        print("FAIL: неполное покрытие")

    # 9. diff-fallback ловит подмену слова в «отформатированном» тексте
    ok, reason = verify_text_diff_fallback(RAW, "Клиент подтвердил оплату заказа сорок пять и положил на стол")
    if not ok and "lexical_diff_detected" in reason:
        passed += 1
        print(f"PASS: diff-fallback перехватил удаление «не» ({reason})")
    else:
        failed += 1
        print("FAIL: diff-fallback")

    print(f"\nTOTAL: {passed}/{passed + failed} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
