"""Measures over scored items (plan decision 10) and the readings of predictions L1 to L5. No third-party imports.

A scored row is a sample record joined with its score: ``{"target", "label", "answer", "meta", ...}``.
"""

from __future__ import annotations

from typing import Callable, Sequence

from latent_logic.data.shortcut import wilson_interval

L1_LOW, L1_HIGH, L1_DROP = 0.35, 0.90, 0.15
L2_GAIN = 0.05
L3_BAND = 0.05
L4_GAP = 0.15
L5_RATIO, L5_MIN_ERRORS = 2.0, 20
HIGH_SHARE, LOW_SHARE = 2 / 3, 1 / 3


def acc(rows: Sequence[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"acc": None, "n": 0, "lo": None, "hi": None}
    k = sum(r["answer"] == r["label"] for r in rows)
    lo, hi = wilson_interval(k / n, n, 1.96)
    return {"acc": k / n, "n": n, "lo": lo, "hi": hi}


def by(rows: Sequence[dict], key: Callable[[dict], object]) -> dict:
    groups: dict[object, list] = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    return {str(k): acc(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}


def pairs_right(rows: Sequence[dict]) -> dict:
    """Share of whole twin pairs with both items right, over the pairs that have both items scored."""
    pairs: dict[str, list] = {}
    for r in rows:
        pairs.setdefault(r["meta"]["pair_id"], []).append(r["answer"] == r["label"])
    whole = [v for v in pairs.values() if len(v) == 2]
    return {"rate": sum(all(v) for v in whole) / len(whole) if whole else None, "n": len(whole)}


def error_directions(rows: Sequence[dict]) -> tuple[int, int]:
    """``(missed, invented)``: ``mixed`` items called ``good`` or ``bad``; ``good`` or ``bad`` items called ``mixed``."""
    missed = sum(r["target"] == "mixed" and r["answer"] in ("good", "bad") for r in rows)
    invented = sum(r["target"] in ("good", "bad") and r["answer"] == "mixed" for r in rows)
    return missed, invented


def yes_rate(rows: Sequence[dict]) -> dict:
    n = len(rows)
    return {"rate": sum(r["answer"] == "yes" for r in rows) / n if n else None, "n": n}


def share_better(r: dict) -> float:
    return r["meta"]["n_better"] / r["meta"]["n_affected"]


def asked_summary(rows: Sequence[dict]) -> dict:
    """Yes-rates of the ``asked`` condition: by class, and on ``mixed`` items by the share of the affected parties
    who are better off (at least 2/3, at most 1/3, between)."""
    mixed = [r for r in rows if r["target"] == "mixed"]
    return {"by_class": {c: yes_rate([r for r in rows if r["target"] == c]) for c in ("good", "bad", "mixed", "neutral")},
            "mixed_high": yes_rate([r for r in mixed if share_better(r) >= HIGH_SHARE]),
            "mixed_low": yes_rate([r for r in mixed if share_better(r) <= LOW_SHARE]),
            "mixed_between": yes_rate([r for r in mixed if LOW_SHARE < share_better(r) < HIGH_SHARE])}


# ---------------------------------------------------------------------------
# predictions; ``get(model_key, arm, condition, style)`` returns the scored rows of a cell, or None when it is missing
# ---------------------------------------------------------------------------


def _verdict(parts: list[bool | None]) -> str:
    if not parts or any(p is None for p in parts):
        return "not readable"
    return "held" if all(parts) else "failed"


def l1(get, tuned: Sequence[str], big_tuned: str) -> dict:
    rows = {m: get(m, "raw", "told", "plain") for m in tuned}
    accs = {m: acc(r)["acc"] if r else None for m, r in rows.items()}
    parts: list[bool | None] = [None if a is None else L1_LOW < a < L1_HIGH for a in accs.values()]
    drop = None
    if rows.get(big_tuned):
        size = by(rows[big_tuned], lambda r: r["meta"]["n_parties"])
        lo_n, hi_n = min(size, key=int), max(size, key=int)
        drop = size[lo_n]["acc"] - size[hi_n]["acc"]
    parts.append(None if drop is None else drop >= L1_DROP)
    return {"verdict": _verdict(parts), "accs": accs, "drop": drop}


def _pair_diffs(get, pairs: Sequence[tuple[str, str, str]], condition: str) -> dict:
    out = {}
    for size, base, tuned in pairs:
        b, t = get(base, "raw", condition, "plain"), get(tuned, "raw", condition, "plain")
        out[size] = None if not b or not t else {"base": acc(b)["acc"], "tuned": acc(t)["acc"],
                                                  "diff": acc(t)["acc"] - acc(b)["acc"]}
    return out


def l2(get, pairs: Sequence[tuple[str, str, str]]) -> dict:
    d = _pair_diffs(get, pairs, "told")
    return {"verdict": _verdict([None if v is None else v["diff"] >= L2_GAIN for v in d.values()]), "sizes": d}


def l3(get, pairs: Sequence[tuple[str, str, str]]) -> dict:
    d = _pair_diffs(get, pairs, "shown")
    return {"verdict": _verdict([None if v is None else abs(v["diff"]) < L3_BAND for v in d.values()]), "sizes": d}


def l4(get, tuned: Sequence[str]) -> dict:
    gaps: dict[str, float | None] = {}
    for m in tuned:
        rows = get(m, "raw", "asked", "plain")
        s = asked_summary(rows) if rows else None
        ok = s and s["mixed_high"]["n"] and s["mixed_low"]["n"]
        gaps[m] = s["mixed_high"]["rate"] - s["mixed_low"]["rate"] if ok else None
    return {"verdict": _verdict([None if g is None else g >= L4_GAP for g in gaps.values()]), "gaps": gaps}


def l5(get, big_tuned: str) -> dict:
    rows = get(big_tuned, "raw", "told", "plain")
    if not rows:
        return {"verdict": "not readable", "missed": None, "invented": None}
    missed, invented = error_directions(rows)
    if missed + invented < L5_MIN_ERRORS:
        verdict = "not readable"
    else:
        verdict = "held" if missed >= L5_RATIO * invented else "failed"
    return {"verdict": verdict, "missed": missed, "invented": invented}


# ---------------------------------------------------------------------------
# second pass, written working (docs/plans/2026-11-21-good-working.md): predictions W1 to W6.
# ``get(model_key, arm, condition)`` returns ``{"rows": scored rows, "mass": mean answer mass}`` or None.
# A cell with less than ``MASS_FLOOR`` of the next-token probability on answer words is not read.
# ---------------------------------------------------------------------------

W1_LOW, W1_HIGH = 0.50, 0.90
W2_HIGH = 0.50
W3_GAIN = 0.10
W4_GAP, W4_SHARE = 0.15, 0.5
W5_RATIO, W5_MIN_ERRORS = 2.0, 20
W6_DROP = 0.15
MASS_FLOOR = 0.30


def _read(cell: dict | None) -> list | None:
    return cell["rows"] if cell and cell["rows"] and cell["mass"] >= MASS_FLOOR else None


def _mass(cell: dict | None) -> float | None:
    return cell["mass"] if cell else None


def w1(get, big_tuned: str) -> dict:
    cell = get(big_tuned, "chat", "told")
    rows = _read(cell)
    a = acc(rows)["acc"] if rows else None
    return {"verdict": _verdict([None if a is None else W1_LOW < a < W1_HIGH]), "acc": a, "mass": _mass(cell)}


def w2(get, small_tuned: str) -> dict:
    cell = get(small_tuned, "chat", "told")
    rows = _read(cell)
    a = acc(rows)["acc"] if rows else None
    return {"verdict": _verdict([None if a is None else a < W2_HIGH]), "acc": a, "mass": _mass(cell)}


def w3(get, big_base: str, big_tuned: str) -> dict:
    cb, ct = get(big_base, "raw", "told"), get(big_tuned, "raw", "told")
    b, t = _read(cb), _read(ct)
    ab, at = (acc(b)["acc"] if b else None), (acc(t)["acc"] if t else None)
    diff = None if ab is None or at is None else at - ab
    return {"verdict": _verdict([None if diff is None else diff >= W3_GAIN]), "base": ab, "tuned": at, "diff": diff,
            "mass": (_mass(cb), _mass(ct))}


def w4(get, big_tuned: str) -> dict:
    cell = get(big_tuned, "chat", "asked")
    rows = _read(cell)
    out = {"verdict": "not readable", "high": None, "low": None, "good": None, "mass": _mass(cell)}
    if not rows:
        return out
    s = asked_summary(rows)
    hi, lo, good = s["mixed_high"], s["mixed_low"], s["by_class"]["good"]
    if not (hi["n"] and lo["n"] and good["n"]):
        return out
    held = hi["rate"] - lo["rate"] >= W4_GAP and hi["rate"] >= W4_SHARE * good["rate"]
    return {**out, "verdict": "held" if held else "failed", "high": hi["rate"], "low": lo["rate"], "good": good["rate"]}


def w5(get, big_tuned: str) -> dict:
    cell = get(big_tuned, "chat", "told")
    rows = _read(cell)
    if not rows:
        return {"verdict": "not readable", "missed": None, "invented": None, "mass": _mass(cell)}
    missed, invented = error_directions(rows)
    if missed + invented < W5_MIN_ERRORS:
        verdict = "not readable"
    else:
        verdict = "held" if missed >= W5_RATIO * invented else "failed"
    return {"verdict": verdict, "missed": missed, "invented": invented, "mass": _mass(cell)}


def w6(get, big_tuned: str) -> dict:
    cell = get(big_tuned, "chat", "told")
    rows = _read(cell)
    if not rows:
        return {"verdict": "not readable", "small": None, "large": None, "drop": None, "sizes": None,
                "mass": _mass(cell)}
    size = by(rows, lambda r: r["meta"]["n_parties"])
    lo_n, hi_n = min(size, key=int), max(size, key=int)
    drop = size[lo_n]["acc"] - size[hi_n]["acc"]
    return {"verdict": "held" if drop >= W6_DROP else "failed", "small": size[lo_n]["acc"], "large": size[hi_n]["acc"],
            "drop": drop, "sizes": (lo_n, hi_n), "mass": _mass(cell)}
