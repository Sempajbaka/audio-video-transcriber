"""Этап 4: юнит-тесты рисков и арбитража (синтетика, без моделей).

Запуск: python -m transcriber.selftest_arbitration
"""

from __future__ import annotations

from transcriber.align import time_anchor_align
from transcriber.arbitrate import arbitrate_slots
from transcriber.asr.base import AsrResult, Segment, Word
from transcriber.risks import detect_risks

PASSED = 0
FAILED = 0


def check(ok: bool, label: str, detail: str | None = None) -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print("PASS:", label)
    else:
        FAILED += 1
        print("FAIL:", label, ("| detail: " + detail) if detail else "")


def mk_result(text_words: list[tuple[str, float, float, float | None]], model="asr1") -> AsrResult:
    words = [Word(t, int(s * 1000), int(e * 1000), lp) for t, s, e, lp in text_words]
    seg = Segment(words[0].start_ms if words else 0, words[-1].end_ms if words else 0,
                  " ".join(w.text for w in words), words)
    return AsrResult([seg], model, f"chk:{model}", "int8", "logprob", 0.0)


def test_risks() -> None:
    # зацикливание
    r = mk_result([("ну", 0, 0.5, -0.2), ("ну", 0.5, 1.0, -0.2), ("ну", 1.0, 1.5, -0.2),
                   ("ну", 1.5, 2.0, -0.2), ("ну", 2.0, 2.5, -0.2), ("да", 2.5, 3.0, -0.5)])
    risks = detect_risks([r], [])
    check(any("loop" in x.reasons for x in risks), "risks: зацикливание обнаружено")

    # низкая уверенность (квантиль 0.25 при 10 словах)
    words = [(f"слово{i}", i * 0.5, i * 0.5 + 0.4, -0.1 - (0.9 if i == 3 else 0)) for i in range(10)]
    r2 = mk_result(words)
    risks2 = detect_risks([r2], [])
    check(any(any("low_conf" in r for r in x.reasons) for x in risks2), "risks: low_conf по квантилю",
          detail=str([x.reasons for x in risks2]))

    # критические токены: отрицание/число/латиница/имя
    r3 = mk_result([("не", 0, 0.4, -0.2), ("пять", 0.4, 0.8, -0.2), ("Docker", 0.8, 1.2, -0.2),
                    ("Иванов", 1.2, 1.6, -0.2)])
    risks3 = detect_risks([r3], [])
    ok = any("critical_tokens: 4" in x.reasons for x in risks3)
    check(ok, "risks: 4 критических токена (не/число/латиница/имя)")

    # короткий текст на длинном сегменте
    r4 = mk_result([("да", 0, 8.0, -0.3)])
    risks4 = detect_risks([r4], [])
    check(any(any("sparse_text" in r for r in x.reasons) for x in risks4), "risks: sparse_text",
          detail=str([x.reasons for x in risks4]))


def test_arbitrate() -> None:
    def speech(a: float, b: float) -> bool:
        return True

    def silence(a: float, b: float) -> bool:
        return False

    # латиница: приоритет второй модели при фонетическом совпадении
    w1 = [("обсервабилити", 1.0, 2.0, -0.3)]
    w2 = [("observability", 1.0, 2.0, -0.3)]
    slots = time_anchor_align({"asr1": [Word(t, int(s * 1000), int(e * 1000), lp) for t, s, e, lp in w1]},
                              {"asr2": [Word(t, int(s * 1000), int(e * 1000), lp) for t, s, e, lp in w2]})
    dec, audit = arbitrate_slots(slots, speech, {"base_model": "asr1", "whisper_model": "asr2"})
    check(any(d.final_text == "observability" for d in dec), "arbitrate: латиница → вторая модель")

    # число: якорь базы при конфликте форм
    w1n = [("пятнадцать", 1.0, 2.0, -0.3)]
    w2n = [("пятьдесят", 1.0, 2.0, -0.3)]
    slots_n = time_anchor_align({"asr1": [Word(t, 1000, 2000, -0.3) for t, s, e, lp in w1n]},
                                {"asr2": [Word(t, 1000, 2000, -0.3) for t, s, e, lp in w2n]})
    dec_n, _ = arbitrate_slots(slots_n, speech, {"base_model": "asr1", "whisper_model": "asr2"})
    check(all(d.final_text == "пятнадцать" for d in dec_n if d.final_text),
          "arbitrate: число/отрицание → якорь базы")

    # тишина: текст обеих моделей отбрасывается как галлюцинация
    dec_s, audit_s = arbitrate_slots(slots_n, silence, {"base_model": "asr1", "whisper_model": "asr2"})
    check(any(d.decision_type == "rejected_silence" for d in dec_s) and
          any(a["event"] == "REJECT_SILENCE" for a in audit_s),
          "arbitrate: тишина → REJECT_SILENCE")

    # пустая гипотеза второй модели при речи — не доказательство отсутствия слова
    slots_p = time_anchor_align({"asr1": [Word("слово", 1000, 2000, -0.2)]}, {"asr2": []})
    dec_p, _ = arbitrate_slots(slots_p, speech, {"base_model": "asr1", "whisper_model": "asr2"})
    check(any(d.final_text == "слово" for d in dec_p), "arbitrate: пустой ASR-2 ≠ отсутствие слова")


def main() -> int:
    test_risks()
    test_arbitrate()
    print(f"\nTOTAL: {PASSED}/{PASSED + FAILED} PASS")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
