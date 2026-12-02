"""Этап 4: ансамбль без подглядывания в эталон + Oracle-потолок + Gain/Damage.

Вход: CSV результатов bench.run двух моделей (в строках есть ref_toks, hyp_text).
Метод:
 1. slots = выравнивание гипотез ASR-1/ASR-2 (без эталона) → arbitrate_slots (правила этапа 4).
 2. Ensemble-текст → WER против эталона (контур A).
 3. Oracle: для каждой позиции эталона — правильность хотя бы одной из гипотез (потолок).
 4. Gain/Damage: пословное сравнение base vs ensemble относительно эталона.

Запуск:
  python -m transcriber.bench.ensemble --dir bench_results/stage2_test \
      --base gigaam-v3-e2e-rnnt --second gigaam-v3-rnnt --ref-toks-from manifest
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ..align import canon_word, phonetic_key
from ..arbitrate import arbitrate_slots
from ..risks import RiskWindow  # noqa: F401
from .align_utils import correct_flags as lev_correct_flags, lev_ops, wer as lev_wer, wer_parts


def read_rows(dir_path: Path, model: str) -> dict[str, dict]:
    rows = {}
    with (dir_path / f"results_{model.replace('/', '_')}.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["uid"]] = r
    return rows


def token_pair_align(a: list[str], b: list[str]):
    """Выравнивание Левенштейна → список пар с None."""
    pairs: list[tuple[str | None, str | None]] = []
    for tag, i, j in lev_ops(a, b):
        pairs.append((a[i] if i is not None else None, b[j] if j is not None else None))
    return pairs


def critical_class(word: str | None) -> str | None:
    if not word:
        return None
    lw = word.lower()
    if lw in {"не", "ни", "нет"} or (lw.startswith("не") and len(lw) <= 5):
        return "negation"
    if any(ch.isdigit() for ch in word):
        return "number"
    if word.isascii() and word.isalpha() and len(word) > 2:
        return "latin"
    return None


def ensemble_text(base_words: list[str], sec_words: list[str], third_words: list[str] | None = None,
                  is_speech=None) -> tuple[list[str], list[dict]]:
    """Слот-арбитраж двух/трёх гипотез без эталона. Возвращает (токены, аудит)."""
    is_speech = is_speech or (lambda a, b: True)  # в FLEURS речь подтверждена
    pairs = token_pair_align(base_words, sec_words)
    pairs3 = token_pair_align(base_words, third_words) if third_words is not None else None
    third_at = {}
    if pairs3 is not None:
        for idx, (bw3, tw) in enumerate(pairs3):
            if bw3 is not None:
                third_at[idx] = tw
    audit: list[dict] = []
    out: list[str] = []
    for idx, (bw, sw) in enumerate(pairs):
        tw = third_at.get(idx)
        cls_b, cls_s = critical_class(bw), critical_class(sw)
        if bw is None and sw is not None:
            # база молчит: слово второй модели допустимо только при речи и критическом классе
            if is_speech(0, 0) and cls_s in ("latin",):
                out.append(sw)
                audit.append({"event": "INSERT_LATIN", "word": sw})
            else:
                audit.append({"event": "SKIP_INSERT", "word": sw, "class": cls_s})
            continue
        if sw is None or canon_word(bw) == canon_word(sw):
            out.append(bw)
            continue
        # конфликт форм
        if cls_s == "latin" and cls_b != "latin":
            pk_b, pk_s = phonetic_key(bw), phonetic_key(sw)
            if pk_b[:3] == pk_s[:3]:
                out.append(sw)
                audit.append({"event": "ACCEPT_LATIN", "from": bw, "to": sw})
                continue
        # условный ASR-3: латиница/термин от третьей модели при фонетическом родстве
        if tw is not None and cls_b != "latin" and critical_class(tw) == "latin":
            pk_b3 = phonetic_key(bw)
            pk_t = phonetic_key(tw)
            if pk_b3[:3] == pk_t[:3]:
                out.append(tw)
                audit.append({"event": "ACCEPT_LATIN_3RD", "from": bw, "to": tw})
                continue
        if cls_b in ("number", "negation"):
            out.append(bw)  # якорь
            audit.append({"event": "KEEP_CRITICAL", "class": cls_b, "alts": [bw, sw]})
            continue
        out.append(bw)
        audit.append({"event": "KEEP_BASE_CONFLICT", "alts": [bw, sw]})
    return out, audit


def naive_vote(base_words: list[str], sec_words: list[str], third_words: list[str]) -> list[str]:
    """КОНТРОЛЬНАЯ конфигурация «2 из 3» (план этапа 4 п.9): механическое большинство
    canon-форм в узлах выравнивания. В релиз запрещена — измеряем вред коррелированных
    ошибок Conformer-моделей (исследования 00/02)."""
    from collections import Counter

    pairs_s = token_pair_align(base_words, sec_words)
    pairs_t = token_pair_align(base_words, third_words)
    sec_at, third_at = {}, {}
    for idx, (bw, sw) in enumerate(pairs_s):
        if bw is not None:
            sec_at[idx] = sw
    for idx, (bw, tw) in enumerate(pairs_t):
        if bw is not None:
            third_at[idx] = tw
    out: list[str] = []
    for idx, bw in enumerate(base_words):
        votes = [canon_word(bw)]
        if idx in sec_at and sec_at[idx] is not None:
            votes.append(canon_word(sec_at[idx]))
        if idx in third_at and third_at[idx] is not None:
            votes.append(canon_word(third_at[idx]))
        cnt = Counter(votes)
        top, top_n = cnt.most_common(1)[0]
        # большинство 2+:1 среди трёх голосов → слово-носитель большинства
        if top_n >= 2 and top != canon_word(bw):
            best = None
            for cand in (sec_at.get(idx), third_at.get(idx)):
                if cand is not None and canon_word(cand) == top:
                    best = cand
                    break
            if best is not None:
                out.append(best)
                continue
        out.append(bw)
    return out


def wer_tokens(ref: list[str], hyp: list[str]) -> float:
    return lev_wer(ref, hyp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="каталог CSV базовой модели")
    ap.add_argument("--dir-second", default=None, help="каталог CSV второй модели (по умолчанию = --dir)")
    ap.add_argument("--third", default=None, help="имя третьей модели (условный ASR-3 / наивное голосование)")
    ap.add_argument("--dir-third", default=None, help="каталог CSV третьей модели")
    ap.add_argument("--mode", default="cascade", choices=["cascade", "naive_vote"],
                    help="cascade — правила этапа 4; naive_vote — КОНТРОЛЬНАЯ конфигурация «2 из 3» (в релиз запрещена)")
    ap.add_argument("--base", default="gigaam-v3-e2e-rnnt")
    ap.add_argument("--second", default="gigaam-v3-rnnt")
    ap.add_argument("--manifest", default="corpus/manifest.json")
    ap.add_argument("--uids-file", default=None,
                    help="JSON-список uid для ограничения сравнения (напр. bench_results/stage3_sub/uids.json)")
    args = ap.parse_args()
    d = Path(args.dir)
    d2 = Path(args.dir_second) if args.dir_second else d
    d3 = Path(args.dir_third) if args.dir_third else d2
    if not d.is_absolute():
        d = Path(__file__).resolve().parents[3] / d
    if not d2.is_absolute():
        d2 = Path(__file__).resolve().parents[3] / d2
    if not d3.is_absolute():
        d3 = Path(__file__).resolve().parents[3] / d3
    rb, rs = read_rows(d, args.base), read_rows(d2, args.second)
    rt = read_rows(d3, args.third) if args.third else None

    # эталоны: из CSV (ref_toks) или из манифеста (fallback — перепрогон не нужен)
    from .normalize import merge_number_sequences, normalize_verbatim

    manifest_path = Path(args.manifest)
    manifest_path = manifest_path if manifest_path.is_absolute() else Path(__file__).resolve().parents[3] / manifest_path
    ref_by_uid: dict[str, list[str]] = {}
    if manifest_path.exists():
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        for u in doc["utterances"]:
            if u.get("split") == "test":
                ref_by_uid[u["id"]] = merge_number_sequences(normalize_verbatim(u["ref_raw"]))

    def ref_toks_of(uid: str, row: dict) -> list[str]:
        if row.get("ref_toks"):
            return row["ref_toks"].split("|")
        return ref_by_uid.get(uid, [])

    common = sorted(set(rb) & set(rs))
    if args.third:
        common = sorted(set(common) & set(rt))
    if args.uids_file:
        uids_path = Path(args.uids_file)
        if not uids_path.is_absolute():
            uids_path = Path(__file__).resolve().parents[3] / uids_path
        wanted = set(json.loads(uids_path.read_text(encoding="utf-8")))
        common = [u for u in common if u in wanted]
    if not common:
        print("нет общих uid — сначала bench.run для обеих моделей")
        return 1

    n = oracle_fixes = base_wrong = 0
    gain = damage = 0
    both_wrong = 0          # Error Overlap: позиций, где ошиблись ОБЕ модели
    sec_fixed_base = 0      # Conditional Recovery Rate: ошибок базы, исправленных второй
    sec_wrong = 0           # всего ошибок второй модели (по позициям эталона)
    wers = {"base": [], "ens": [], "oracle": []}
    corpus = {"base": [0, 0], "ens": [0, 0], "oracle": [0, 0], "sec": [0, 0]}
    sample_audits: list[dict] = []
    for uid in common:
        b, s = rb[uid], rs[uid]
        if b["hyp_text"].startswith("ERROR") or s["hyp_text"].startswith("ERROR"):
            continue
        if rt is not None and rt[uid]["hyp_text"].startswith("ERROR"):
            continue
        ref_toks = ref_toks_of(uid, b)
        # гипотезы приводятся к тому же контуру A, что и эталон
        from .normalize import merge_number_sequences, normalize_verbatim as _nv

        base_toks = merge_number_sequences(_nv(b["hyp_text"]))
        sec_toks = merge_number_sequences(_nv(s["hyp_text"]))
        third_toks = merge_number_sequences(_nv(rt[uid]["hyp_text"])) if rt is not None else None
        if not ref_toks:
            continue

        if args.mode == "naive_vote" and third_toks is not None:
            # КОНТРОЛЬНАЯ конфигурация «2 из 3» (план этапа 4 п.9: только для демонстрации
            # ловушки большинства; в релиз запрещена). Голосование canon-форм в узлах
            # выравнивания трёх гипотез; без согласия 2+:1 — слово базы.
            ens_toks = naive_vote(base_toks, sec_toks, third_toks)
            audit = [{"event": "NAIVE_VOTE_CONTROL"}]
        else:
            ens_toks, audit = ensemble_text(base_toks, sec_toks, third_toks)
        if audit and len(sample_audits) < 30:
            sample_audits += audit[:3]

        wers["base"].append(wer_tokens(ref_toks, base_toks))
        wers["ens"].append(wer_tokens(ref_toks, ens_toks))

        def tok_errs(toks: list[str]) -> int:
            subs, dels, ins, _hits = wer_parts(ref_toks, toks)
            return subs + dels + ins

        corpus["base"][0] += tok_errs(base_toks)
        corpus["base"][1] += len(ref_toks)
        corpus["ens"][0] += tok_errs(ens_toks)
        corpus["ens"][1] += len(ref_toks)

        # Oracle: пара эталон↔каждая гипотеза (Левенштейн-выравнивание)
        correct_flags = lambda toks: lev_correct_flags(ref_toks, toks)  # noqa: E731

        fb = correct_flags(base_toks)
        fs = correct_flags(sec_toks)
        oracle_flags = [a or c for a, c in zip(fb, fs, strict=False)]
        if third_toks is not None:
            ft = correct_flags(third_toks)
            oracle_flags = [a or c for a, c in zip(oracle_flags, ft, strict=False)]
        oracle_wrong = sum(1 for f in oracle_flags if not f)
        base_wrong_n = sum(1 for f in fb if not f)
        # Error Overlap / CRR / ошибки второй модели по позициям эталона
        for k in range(len(ref_toks)):
            if not fs[k]:
                sec_wrong += 1
                if not fb[k]:
                    both_wrong += 1
                else:
                    sec_fixed_base += 1
        wers["oracle"].append(oracle_wrong / len(ref_toks))
        corpus["oracle"][0] += oracle_wrong
        corpus["oracle"][1] += len(ref_toks)
        corpus["sec"][0] += sum(1 for f in fs if not f)
        corpus["sec"][1] += len(ref_toks)

        # Gain/Damage: сравнение base vs ens по тем же позициям эталона
        fe = correct_flags(ens_toks)
        for k in range(len(ref_toks)):
            if not fb[k] and fe[k]:
                gain += 1
            if fb[k] and not fe[k]:
                damage += 1
        base_wrong += base_wrong_n
        oracle_fixes += base_wrong_n - oracle_wrong
        n += 1

    report = {
        "n_utt": n,
        "wer_base_mean_utt": round(sum(wers["base"]) / n, 4),
        "wer_ensemble_mean_utt": round(sum(wers["ens"]) / n, 4),
        "wer_oracle_mean_utt": round(sum(wers["oracle"]) / n, 4),
        "corpus_wer_base": round(corpus["base"][0] / max(corpus["base"][1], 1), 4),
        "corpus_wer_ensemble": round(corpus["ens"][0] / max(corpus["ens"][1], 1), 4),
        "corpus_wer_oracle": round(corpus["oracle"][0] / max(corpus["oracle"][1], 1), 4),
        "corpus_wer_second": round(corpus["sec"][0] / max(corpus["sec"][1], 1), 4),
        "error_overlap_positions": both_wrong,
        "crr_positions": sec_fixed_base,
        "correction_gain_words": gain,
        "correction_damage_words": damage,
        "base_errors_words": base_wrong,
        "oracle_fixable_words": oracle_fixes,
        "sample_audit": sample_audits[:20],
        "note": "Windows dev; арбитраж без эталона; oracle — теоретический потолок",
    }
    (d / "ensemble_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_audit"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
