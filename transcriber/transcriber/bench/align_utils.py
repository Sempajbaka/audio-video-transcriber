"""Точное пословное выравнивание Левенштейна (заменяет difflib в метриках этапа 4).

lev_ops(ref, hyp) → список ('ok'|'sub'|'del'|'ins', ref_idx|None, hyp_idx|None).
"""

from __future__ import annotations


def lev_ops(ref: list[str], hyp: list[str]) -> list[tuple[str, int | None, int | None]]:
    n, m = len(ref), len(hyp)
    # DP: cost[i][j], backtrace
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = cost[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)
            cost[i][j] = min(sub, cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def wer_parts(ref: list[str], hyp: list[str]) -> tuple[int, int, int, int]:
    """(subs, dels, ins, hits) по точному выравниванию."""
    subs = dels = ins = hits = 0
    for tag, _i, _j in lev_ops(ref, hyp):
        if tag == "sub":
            subs += 1
        elif tag == "del":
            dels += 1
        elif tag == "ins":
            ins += 1
        else:
            hits += 1
    return subs, dels, ins, hits


def wer(ref: list[str], hyp: list[str]) -> float:
    subs, dels, ins, hits = wer_parts(ref, hyp)
    return (subs + dels + ins) / max(hits + subs + dels, 1)


def correct_flags(ref: list[str], hyp: list[str]) -> list[bool]:
    """Флаги: позиция эталона распознана верно (exact match по выравниванию)."""
    flags = [False] * len(ref)
    for tag, i, j in lev_ops(ref, hyp):
        if tag == "ok":
            flags[i] = True
    return flags
