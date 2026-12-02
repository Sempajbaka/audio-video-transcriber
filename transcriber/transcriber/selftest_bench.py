"""Этап 2: самотест измерителя на проверочных примерах (эталон/гипотеза известны).

Запуск: python -m transcriber.selftest_bench
"""

from __future__ import annotations

from .bench.align_utils import lev_ops, wer_parts
from .bench.normalize import merge_number_sequences, normalize_verbatim
from .bench.run import critical_on_alignment

PASSED = 0
FAILED = 0


def check(name: str, got, want) -> None:
    global PASSED, FAILED
    ok = got == want
    if ok:
        PASSED += 1
        print(f"PASS: {name} = {got}")
    else:
        FAILED += 1
        print(f"FAIL: {name}: got {got!r}, want {want!r}")


def main() -> int:
    # 1. идеальное совпадение
    subs, dels, ins, hits = wer_parts(["я", "пришёл"], ["я", "пришёл"])
    check("S/D/I совпадение", (subs, dels, ins), (0, 0, 0))

    # 2. удаление одного слова: WER = 1/4
    subs, dels, ins, hits = wer_parts(["я", "не", "пришёл", "вчера"], ["я", "пришёл", "вчера"])
    check("S/D/I удаление «не»", (subs, dels, ins), (0, 1, 0))
    check("WER удаления", round((subs + dels + ins) / (hits + subs + dels), 4), 0.25)

    # 3. подмена: «пятнадцать» → «пятьдесят» (1 замена из 3)
    subs, dels, ins, hits = wer_parts(["пятнадцать", "рублей", "осталось"], ["пятьдесят", "рублей", "осталось"])
    check("S замена числа", (subs, dels, ins), (1, 0, 0))

    # 4. вставка: галлюцинация одного слова
    subs, dels, ins, hits = wer_parts(["да", "конечно"], ["да", "ну", "конечно"])
    check("I вставка", ins, 1)

    # 5. нормализация: ё→е, пунктуация, регистр
    ref = merge_number_sequences(normalize_verbatim("Всё, ёлки-иголки!"))
    hyp = merge_number_sequences(normalize_verbatim("все елки иголки"))
    check("нормализация контура A", ref, hyp)

    # 6. числа: «тысяча девятьсот восемнадцатый» → 1918
    toks = merge_number_sequences(normalize_verbatim("тысяча девятьсот восемнадцатый год"))
    check("число-слова → 1918", "1918" in toks, True)

    # 7. критические классы: отрицание и число по выравниванию
    ref = ["клиент", "не", "подтвердил", "пятнадцать"]
    hyp = ["клиент", "не", "подтвердил", "пятнадцать"]
    neg_t, neg_ok, num_t, num_ok = critical_on_alignment(ref, hyp)
    check("NegAcc идеальный", (neg_t, neg_ok), (1, 1))
    # num_t=0: «пятнадцать» — слово-число, в классе считаются только цифровые токены
    check("Num: цифровые токены", num_t, 0)

    hyp2 = ["клиент", "подтвердил", "пятнадцать"]
    neg_t2, neg_ok2, num_t2, num_ok2 = critical_on_alignment(ref, hyp2)
    check("NegAcc при потере «не»", (neg_t2, neg_ok2), (1, 0))

    # 8. CER: 1 символ ошибки из 9 («приветмир» → «приветжир», замена м→ж)
    subs, dels, ins, hits = wer_parts(list("приветмир"), list("приветжир"))
    check("CER 1/9", round((subs + dels + ins) / (hits + subs + dels), 2), 0.11)

    print(f"\nTOTAL: {PASSED}/{PASSED + FAILED} PASS")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
