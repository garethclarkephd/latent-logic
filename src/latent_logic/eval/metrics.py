"""Evaluation metrics for Tier 1 (design review §4.5 and M6; EXP-2 §2 measurement conventions).

Pure Python, torch-free, deterministic given ``seed``. The Wilson interval is the one in
``data.shortcut`` (re-used, not duplicated).

* :func:`wilson`, :func:`accuracy_by` - accuracy with Wilson 95% CIs, stratified.
* :func:`spearman`, :func:`iteration_fit` - Spearman rho and OLS slope (bootstrap CI) of
  iterations-to-halt against a depth field. Callers run it once for ``depth_parallel`` and once
  for ``steps_sequential`` (M6: which one the loop tracks is itself a result).
* :func:`critical_k` - EXP-2 ``k*``: the largest k whose Wilson lower bound on accuracy is at
  least ``threshold``, plus an interpolated value from a logistic fit of accuracy on k.
* :func:`exit_rate` - fraction of items whose convergence exit fired before ``T_max``.

NaN conventions: no data or a degenerate input (constant x or y, fewer than 2 points) gives NaN,
never an exception.
"""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Hashable, Mapping, Sequence

from ..data.shortcut import wilson_interval

NAN = float("nan")


# ---------------------------------------------------------------------------
# proportions
# ---------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials; ``n = 0`` gives ``(nan, nan)``."""
    if n <= 0:
        return NAN, NAN
    return wilson_interval(k / n, n, z)


def _stratum(rec: Mapping[str, Any], field: str | Callable[[Mapping[str, Any]], Hashable]) -> Hashable:
    if callable(field):
        return field(rec)
    return rec.get("meta", {}).get(field)


def _cell(k: int, n: int, z: float) -> dict:
    lo, hi = wilson(k, n, z)
    return {"n": n, "k": k, "acc": k / n if n else NAN, "lo": lo, "hi": hi}


def accuracy_by(records: Sequence[Mapping[str, Any]], preds: Sequence[Any],
                field: str | Callable[[Mapping[str, Any]], Hashable], *,
                strata: Sequence[Hashable] | None = None, z: float = 1.96) -> dict[Hashable, dict]:
    """Accuracy of ``preds`` against ``record["target"]`` per stratum.

    ``field`` is a ``meta`` key (a missing key gives stratum ``None``) or a callable on the record.
    Returns ``{stratum: {"n", "k", "acc", "lo", "hi"}}``, keys in sorted order where sortable
    (insertion order otherwise). ``strata`` lists strata that must appear even if empty: those
    rows carry ``n = 0``, ``acc = lo = hi = nan``.
    """
    if len(records) != len(preds):
        raise ValueError(f"{len(records)} records but {len(preds)} predictions")
    counts: dict[Hashable, list[int]] = {s: [0, 0] for s in (strata or ())}
    for rec, pred in zip(records, preds):
        c = counts.setdefault(_stratum(rec, field), [0, 0])
        c[0] += pred == rec["target"]
        c[1] += 1
    try:
        keys = sorted(counts)
    except TypeError:
        keys = list(counts)
    return {s: _cell(counts[s][0], counts[s][1], z) for s in keys}


# ---------------------------------------------------------------------------
# iterations against depth
# ---------------------------------------------------------------------------

def _ranks(xs: Sequence[float]) -> list[float]:
    """Average ranks (ties share the mean rank)."""
    order = sorted(range(len(xs)), key=xs.__getitem__)
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2:
        return NAN
    mx, my = math.fsum(x) / n, math.fsum(y) / n
    sxx = math.fsum((a - mx) ** 2 for a in x)
    syy = math.fsum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return NAN
    return math.fsum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sxx * syy)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (average ranks for ties); NaN for < 2 points or a constant input."""
    if len(x) != len(y):
        raise ValueError("x and y differ in length")
    return _pearson(_ranks(x), _ranks(y))


def _ols(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    """``(slope, intercept)`` of y on x; NaN pair when x is constant or has < 2 points."""
    n = len(x)
    if n < 2:
        return NAN, NAN
    mx, my = math.fsum(x) / n, math.fsum(y) / n
    sxx = math.fsum((a - mx) ** 2 for a in x)
    if sxx == 0:
        return NAN, NAN
    slope = math.fsum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    return slope, my - slope * mx


def _percentile_ci(vals: Sequence[float], alpha: float = 0.05) -> tuple[float, float]:
    vals = sorted(v for v in vals if v == v)
    if not vals:
        return NAN, NAN

    def q(p: float) -> float:
        pos = p * (len(vals) - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        if vals[lo] == vals[hi]:  # also keeps inf - inf out of the interpolation
            return vals[lo]
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    return q(alpha / 2), q(1 - alpha / 2)


def iteration_fit(iters: Sequence[float], depth: Sequence[float | None], n_boot: int = 1000,
                  seed: int = 0, alpha: float = 0.05) -> dict:
    """Spearman rho and OLS slope of ``iters`` on ``depth`` (iterations per depth level).

    Pairs with a ``None`` (or NaN) depth or iteration are dropped. ``slope_lo``/``slope_hi`` are
    the percentile bootstrap CI over item pairs (``n_boot`` resamples; resamples with constant
    depth are skipped). Returns ``{"rho", "slope", "intercept", "slope_lo", "slope_hi", "n"}``;
    constant depth gives NaN slope, constant iterations give NaN rho (slope 0).
    """
    if len(iters) != len(depth):
        raise ValueError("iters and depth differ in length")
    pairs = [(float(d), float(t)) for d, t in zip(depth, iters)
             if d is not None and t is not None and d == d and t == t]
    n = len(pairs)
    xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
    slope, intercept = _ols(xs, ys)
    lo = hi = NAN
    if n >= 2 and slope == slope and n_boot > 0:
        rng = random.Random(seed)
        boots = []
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            b, _ = _ols([xs[i] for i in idx], [ys[i] for i in idx])
            boots.append(b)
        lo, hi = _percentile_ci(boots, alpha)
    return {"rho": spearman(xs, ys), "slope": slope, "intercept": intercept,
            "slope_lo": lo, "slope_hi": hi, "n": n}


# ---------------------------------------------------------------------------
# critical k (EXP-2 §2)
# ---------------------------------------------------------------------------

def _logistic_fit(points: Sequence[tuple[float, int, int]], iters: int = 100) -> tuple[float, float]:
    """MLE of ``P(correct) = sigmoid(a + b x)`` from ``(x, successes, n)`` by Newton's method.

    Half a success and half a failure are added to every point so that a perfectly flat or
    perfectly separated curve has a finite maximum. Returns ``(a, b)``.
    """
    data = [(x, s + 0.5, n + 1.0) for x, s, n in points if n > 0]

    def loglik(a: float, b: float) -> float:
        ll = 0.0
        for x, s, n in data:
            eta = a + b * x
            ll += s * eta - n * (max(eta, 0.0) + math.log1p(math.exp(-abs(eta))))
        return ll

    a = b = 0.0
    cur = loglik(a, b)
    for _ in range(iters):
        ga = gb = haa = hab = hbb = 0.0
        for x, s, n in data:
            p = 1.0 / (1.0 + math.exp(-(a + b * x)))
            r, w = s - n * p, n * p * (1 - p)
            ga += r
            gb += r * x
            haa += w
            hab += w * x
            hbb += w * x * x
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            break
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        step = 1.0
        while step > 1e-6 and loglik(a + step * da, b + step * db) < cur:
            step /= 2
        if step <= 1e-6:
            break
        a, b = a + step * da, b + step * db
        new = loglik(a, b)
        converged = abs(new - cur) < 1e-10
        cur = new
        if converged:
            break
    return a, b


def _k_stats(counts: Mapping[int, tuple[int, int]], threshold: float, z: float) -> tuple[Any, float, float]:
    """``(k_star, k_run, k_interp)`` for pooled ``{k: (correct, n)}``."""
    ks = sorted(k for k, (_, n) in counts.items() if n > 0)
    passing = [k for k in ks if wilson(counts[k][0], counts[k][1], z)[0] >= threshold]
    k_star = max(passing) if passing else None
    k_run = NAN
    for k in ks:  # contiguous version: every k up to and including k passes
        if k in passing:
            k_run = k
        else:
            break
    point_acc = {k: counts[k][0] / counts[k][1] for k in ks}
    if len(ks) < 2:
        k_interp = NAN
    elif all(a >= threshold for a in point_acc.values()):
        k_interp = math.inf  # never falls below the threshold inside the measured range
    else:
        a, b = _logistic_fit([(k, counts[k][0], counts[k][1]) for k in ks])
        k_interp = (math.log(threshold / (1 - threshold)) - a) / b if b < 0 else NAN
        if not ks[0] <= k_interp <= ks[-1]:  # extrapolation (or a ~flat fit) is not an interpolation
            k_interp = NAN
    return k_star, k_run, k_interp


def critical_k(acc_by_k: Mapping[int, tuple[int, int]] | None, threshold: float = 0.9, *,
               per_seed: Sequence[Mapping[int, tuple[int, int]]] | None = None, z: float = 1.96,
               n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Critical chain length ``k*`` per EXP-2 §2.

    ``acc_by_k`` maps k to ``(correct, n)`` counts (counts, not rates, because the Wilson bound
    needs n); pass ``None`` to pool ``per_seed`` instead. ``per_seed`` is one such mapping per
    seed; with it the CI is a percentile bootstrap that resamples seeds with replacement,
    re-pools the counts and recomputes the statistics (needs >= 2 seeds; otherwise NaN).

    Returns:

    * ``k_star`` - the largest k whose Wilson lower bound is >= ``threshold`` (the spec's
      literal definition; ``None`` if no k passes). On a non-monotone curve this can sit above a
      failing k.
    * ``k_run`` - the largest k such that every k' <= k passes (equal to ``k_star`` on monotone
      curves; NaN if k = min passes nothing).
    * ``k_interp`` - where the logistic fit of accuracy on k crosses ``threshold``; ``inf`` if
      every measured point is at or above it (flat curve), NaN if the fit does not decrease or
      the crossing lies outside the measured k range (no extrapolation). A logistic is a straight
      line in logit space, so across a sharp step it crosses well before the step (3.4-3.7 for a
      step at 4.5); ``k_star`` is the step-sensitive statistic, ``k_interp`` a smooth summary.
    * ``k_star_lo/hi``, ``k_interp_lo/hi`` - bootstrap CIs over seeds (NaN without ``per_seed``;
      ``k_star`` draws with no passing k are dropped; ``inf`` draws count as ``inf``).
    * ``n_seeds``.
    """
    if acc_by_k is None:
        if not per_seed:
            raise ValueError("need acc_by_k or per_seed")
        acc_by_k = _pool(per_seed)
    k_star, k_run, k_interp = _k_stats(acc_by_k, threshold, z)
    out = {"k_star": k_star, "k_run": k_run, "k_interp": k_interp, "k_star_lo": NAN,
           "k_star_hi": NAN, "k_interp_lo": NAN, "k_interp_hi": NAN,
           "n_seeds": len(per_seed) if per_seed else 0}
    if per_seed and len(per_seed) >= 2 and n_boot > 0:
        rng = random.Random(seed)
        stars, interps = [], []
        for _ in range(n_boot):
            ks, _, ki = _k_stats(_pool([per_seed[rng.randrange(len(per_seed))]
                                        for _ in per_seed]), threshold, z)
            if ks is not None:
                stars.append(float(ks))
            interps.append(ki)
        out["k_star_lo"], out["k_star_hi"] = _percentile_ci(stars, alpha)
        out["k_interp_lo"], out["k_interp_hi"] = _percentile_ci(interps, alpha)
    return out


def _pool(runs: Sequence[Mapping[int, tuple[int, int]]]) -> dict[int, tuple[int, int]]:
    pooled: dict[int, list[int]] = {}
    for run in runs:
        for k, (c, n) in run.items():
            p = pooled.setdefault(k, [0, 0])
            p[0] += c
            p[1] += n
    return {k: (c, n) for k, (c, n) in pooled.items()}


# ---------------------------------------------------------------------------
# exit
# ---------------------------------------------------------------------------

def exit_rate(exit_iter: Sequence[int], T_max: int, z: float = 1.96) -> dict:
    """How often the convergence exit fired before the cap.

    An item with ``exit_iter >= T_max`` counts as not exited (it ran to the cap). Returns
    ``{"n", "n_early", "rate", "lo", "hi", "mean_iter"}`` (Wilson CI on ``rate``; NaNs for no items).
    """
    n = len(exit_iter)
    early = sum(t < T_max for t in exit_iter)
    out = _cell(early, n, z)
    return {"n": n, "n_early": early, "rate": out["acc"], "lo": out["lo"], "hi": out["hi"],
            "mean_iter": math.fsum(exit_iter) / n if n else NAN}
