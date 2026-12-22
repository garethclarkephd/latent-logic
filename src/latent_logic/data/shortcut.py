"""Shortcut baselines and mutual information (design review P8, tier-0 decision 5).

Pure Python, no third-party dependencies. Every baseline fits on the train side
of a split and predicts labels for test records; a corpus is only usable for a
model result if every gated baseline stays inside the gate on the split in
question.

Baselines: ``bag_of_tokens_lr``, ``local_window_baseline``,
``position_blind_bigram`` (three logistic regressions), ``knn_lookup`` (nearest
neighbour on token multisets) and ``exact_match_baseline`` (memorised inputs).
Each is available as ``fit_*(train, seed) -> predict(record)`` and as an
accuracy function ``name(train, test, seed) -> float``.

Gate (decision 5, amended by owner decision D4): **one rule for every task**. With
``majority`` the majority-class rate on the test side, the normalised gain is
``g = (acc - majority) / (1 - majority)`` and a row fails if ``g > 0.10``, binary and
multi-class alike (there is no separate multi-class bar).

* two classes: the rule is two-sided, because a shortcut that predicts the label
  *backwards* is as informative as one that predicts it forwards. Let
  ``best = max(acc, 1 - acc)``; ``g`` is computed on ``best`` (a systematic
  anti-predictor, ``acc < 0.5``, is folded onto ``1 - acc`` and marked
  ``FAIL (inverted)`` when it fails). At ``majority = 0.5`` this is "``best > 0.55``";
  on a 65/35 corpus the majority guess (acc 0.65) and its mirror (0.35) have
  ``g = 0`` and pass. The row's ``normalised`` is this ``g`` (negated when inverted);
* more than two classes: ``g = (acc - majority) / (1 - majority)`` directly. **Only
  the upper side can fire.** A multi-class predictor that is reliably wrong has
  ``acc < majority`` and a negative ``g``, which is not a failure: with several
  classes there is no folding that turns "backwards" into a predictor (the second
  best class is not determined by the first), so a negative ``g`` is reported but
  never gated. ``inverted`` is therefore always False for them.

A row also carries a Wilson 95% interval for ``acc``. A row with fewer than
``MIN_TEST`` = 400 test items prints ``too small`` and counts as a failure of
the run (the gate must not pass on noise). An empty test side, a NaN accuracy,
or a test side with a **single class** (accuracy of any predictor is then 0 or
1 and says nothing about shortcuts) prints ``n/a`` and fails the run unless the row is exempt. Rows
matched by an :data:`EXEMPT` rule print ``report-only`` and never fail (except
``n/a``, which is a broken run).

``evaluate`` / ``evaluate_pos`` (owner decision D1): the order-free baselines
(:data:`ORDER_FREE`: ``bag_of_tokens_lr``, ``knn_lookup``, ``exact_match_baseline``) are
gated at ``g <= 0.10`` on the whole split. The windowed baselines (:data:`WINDOWED`:
``local_window_baseline``, ``position_blind_bigram``) do partial computation of
depth-1 sub-formulas, which is legitimate in a circuit-evaluation task, so they are
reported stratified by formula depth (``--by eval_depth``: ``meta.pair_depth`` when
present, else ``meta.depth``): a group whose items are all at depth <= 2 is
report-only, a group at depth >= 3 is gated at ``g <= 0.10`` ("design problem if
windowed accuracy is still well above majority at depth >= 3").

Several split seeds (:func:`aggregate_seed_rows`, used by ``scripts/tier0_gate.py``):
the same rule (``g <= 0.10``) is applied to the **mean over seeds** of the signed
statistic, so that a row is not decided by one lucky or unlucky split. The signed
statistic of one seed is, for two classes, ``+g`` if ``acc >= 0.5`` else ``-g`` where
``g = max(0, (max(acc, 1 - acc) - majority) / (1 - majority))`` (the excess over the
majority guess, signed by direction, so a systematic anti-predictor is not
folded into a predictor), and for more classes ``(acc - majority) / (1 - majority)``.
The aggregated row reports the mean (``normalised``), ``norm_min`` and
``norm_max`` over seeds, the mean accuracy, and the union of the per-seed Wilson
intervals (``ci_lo`` = lowest lower bound, ``ci_hi`` = highest upper bound).

Work caps (all seeded; they change the estimate, so they are listed here):

* the three logistic-regression baselines train on at most ``max_train`` =
  20,000 records (seeded subsample) for at most 300 epochs, stopping early once
  the loss has been flat to ``tol`` for three epochs;
* ``knn_lookup`` has no train subsample and no test cap by default. It dedupes
  train by token-count bag (keeping per-bag label counts), answers exact-bag
  queries by dictionary lookup, and otherwise runs an exact Hamming search over
  the unique bags: bags are thermometer-encoded into one big integer so the L1
  distance is ``(a ^ b).bit_count()``, and only bags whose length is within the
  best distance of the query are scanned. Neighbours tied at the minimum
  distance vote with their train label counts; ties are broken by ``seed``.

Splits (``--split``): ``random`` groups by ``meta["pair_id"]`` where present, so a
minimal pair never straddles train and test (records without a pair id are
split individually); ``formula`` (``splits.formula_split``: whole formulas held
out, stratified by top connective and negation count; ``evaluate`` records),
``function`` (``splits.function_split``: whole Boolean functions held out, by
``meta["function_key"]``, constants never held out and the train side re-balanced
within token-multiset cells, D5 addendum; ``evaluate`` records) and ``group:<meta_field>``
(``splits.group_split``: whole groups of that field held out, e.g.
``group:equiv_key`` for ``fixedpoint``) all hold out 20% (of formulas / of
records) with ``--seed``; ``threshold:<meta_field>:<max_train>`` trains on
``meta[field] <= max_train`` and tests on the rest, dropping records whose field
is ``None`` (the count is printed). ``--by f1,f2`` evaluates every baseline once
per distinct value of those meta fields (or of a derived field, :data:`DERIVED_FIELDS`:
``eval_depth``) on that group's test items (models are
trained once on the whole train side) and prints one row per baseline x group.

CLI::

    py -m latent_logic.data.shortcut data/x.jsonl --split random
    py -m latent_logic.data.shortcut data/evaluate.jsonl --split function
    py -m latent_logic.data.shortcut data/fixedpoint.jsonl --split group:equiv_key
    py -m latent_logic.data.shortcut data/chain.jsonl --split threshold:k:4 --by k
    py -m latent_logic.data.shortcut data/compose.jsonl --split random --by rung,k,order
    py -m latent_logic.data.shortcut data/evaluate.jsonl --split formula --by eval_depth

Exit status is 1 if any non-exempt row failed the gate, was too small or was n/a.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from typing import Callable, Hashable, Iterable, NamedTuple, Sequence

from .io import read_jsonl
from .splits import formula_split, function_split, group_split, threshold_split

Record = dict

NEG_CHARS = "¬~"
GATE_GAIN = 0.10  # D4: every task, g = (acc - majority) / (1 - majority) must not exceed this
MIN_TEST = 400  # a row scored on fewer test items is "too small" and fails the run

_ATOM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

def tokens(record: Record) -> list[str]:
    return record["input"].split()


def neg_count(record: Record) -> int:
    """Number of negation marks, whether glued to an atom (``¬p``) or free (``¬ p``)."""
    return sum(record["input"].count(c) for c in NEG_CHARS)


def _atom_core(tok: str) -> str:
    return tok.strip(NEG_CHARS + "()[]{}")


def distinct_atoms(record: Record) -> int:
    """Distinct atom-like tokens (identifier-shaped after stripping ¬ ~ and brackets)."""
    return len({c for c in map(_atom_core, tokens(record)) if _ATOM_RE.fullmatch(c)})


SURFACE_FEATURES: dict[str, Callable[[Record], Hashable]] = {
    "length": lambda r: len(tokens(r)),
    "neg_count": neg_count,
    "neg_parity": lambda r: neg_count(r) % 2,
    "distinct_atoms": distinct_atoms,
}
"""Named surface features, for ``mutual_information`` checks on a generator."""


def _plug_in_mi(xs: Sequence[Hashable], ys: Sequence[Hashable]) -> float:
    """Plug-in I(X; Y) in bits from paired observations (not clipped)."""
    n = len(xs)
    if n == 0:
        return 0.0
    joint = Counter(zip(xs, ys))
    px = Counter(xs)
    py = Counter(ys)
    return sum((c / n) * math.log2(c * n / (px[x] * py[y])) for (x, y), c in joint.items())


SHUFFLE_REPEATS = 5


def mutual_information(records: Iterable[Record], feature: Callable[[Record], Hashable],
                       correction: str | None = None, seed: int = 0) -> float:
    """Estimate of I(label; feature) in bits; label is ``record["target"]``.

    ``correction=None`` (default) is the plug-in estimate, clipped at 0. It is biased
    upward by about ``(|X| - 1)(|Y| - 1) / (2 N ln 2)`` bits (progress spec issue 14:
    near 0.01 bits for a token-count feature at ~1,600 records), so a threshold test
    on it partly measures the estimator.

    ``correction="shuffle"`` subtracts the mean plug-in MI over ``SHUFFLE_REPEATS`` (5)
    seeded permutations of the labels, which have the same marginals and no true
    dependence, i.e. the estimator's own bias at this sample size and binning. The
    result is **signed** (sampling noise can push it below 0; a true zero estimates
    around 0, not clipped to it), so ``< threshold`` tests stay one-sided in the right
    direction and a clipped ``max(., 0)`` would hide the noise. Deterministic given ``seed``.
    """
    if correction not in (None, "shuffle"):
        raise ValueError(f"unknown correction {correction!r}; use None or 'shuffle'")
    xs, ys = [], []
    for r in records:
        xs.append(feature(r))
        ys.append(r["target"])
    mi = _plug_in_mi(xs, ys)
    if correction is None:
        return max(mi, 0.0)
    null = 0.0
    for i in range(SHUFFLE_REPEATS):
        shuffled = list(ys)
        random.Random(f"mi-shuffle-{seed}-{i}").shuffle(shuffled)
        null += _plug_in_mi(xs, shuffled)
    return mi - null / SHUFFLE_REPEATS


def _add_simple_counts(f: dict[str, float], r: Record) -> None:
    toks = tokens(r)
    nc = neg_count(r)
    f["#length"] = float(len(toks))
    f["#neg"] = float(nc)
    f["#neg_odd"] = float(nc % 2)
    f["#atoms"] = float(distinct_atoms(r))
    f[f"len={len(toks)}"] = 1.0
    f[f"negc={nc}"] = 1.0


def features_bag(r: Record) -> dict[str, float]:
    f: dict[str, float] = {}
    for t in tokens(r):
        k = "t=" + t
        f[k] = f.get(k, 0.0) + 1.0
    _add_simple_counts(f, r)
    return f


def features_window(r: Record, window: int = 6, max_n: int = 3) -> dict[str, float]:
    """Token n-grams inside the last ``window`` tokens (position-free), plus
    unigrams tagged with their offset from the end, where the query sits."""
    toks = tokens(r)[-window:]
    f: dict[str, float] = {}
    for n in range(1, max_n + 1):
        for i in range(len(toks) - n + 1):
            k = f"w{n}=" + "\x1f".join(toks[i:i + n])
            f[k] = f.get(k, 0.0) + 1.0
    for off, t in enumerate(reversed(toks), start=1):
        f[f"e-{off}={t}"] = 1.0
    return f


def features_bigram(r: Record) -> dict[str, float]:
    """Adjacent token bigrams, no boundary markers and no position."""
    toks = tokens(r)
    f: dict[str, float] = {}
    for a, b in zip(toks, toks[1:]):
        k = f"b={a}\x1f{b}"
        f[k] = f.get(k, 0.0) + 1.0
    return f



# ---------------------------------------------------------------------------
# multinomial logistic regression, full-batch gradient descent
# ---------------------------------------------------------------------------

def _subsample(records: Sequence[Record], cap: int | None, rng: random.Random) -> list[Record]:
    if cap is None or len(records) <= cap:
        return list(records)
    return rng.sample(list(records), cap)


def fit_lr(rows: Sequence[dict[str, float]], labels: Sequence[str], *, l2: float = 1e-4,
           epochs: int = 300, lr: float = 1.0, tol: float = 1e-5, patience: int = 3,
           min_epochs: int = 10, max_lr: float = 256.0, grow: float = 1.5):
    """Fit softmax regression; return ``predict(feature_dict) -> label``.

    Deterministic: zero initialisation, full-batch descent, features scaled to
    [0, 1] by their train maximum. Identical (row, label) pairs are aggregated so
    repetitive corpora cost one pass per distinct row. L2 is on weights only; the
    bias is free.

    The optimiser is Nesterov-accelerated gradient descent with a backtracking
    step size and a monotone safeguard, so the regularised loss never increases
    (``predict.losses`` holds it per accepted epoch, starting with the zero-weight
    loss). Each epoch takes the previous step size times ``grow`` (starting from
    ``lr``, capped at ``max_lr``) from the extrapolated point and halves it until
    that step lowers the loss there by at least ``step * |grad|^2 / 2``; if the
    result is not below the best loss so far the momentum is dropped and a plain
    gradient step is taken from the best point instead (which always descends).
    A fixed-step heavy-ball scheme (``lr=0.5``, momentum 0.9) was dropped: it
    diverged on a 65/35 binary corpus and predicted the minority class for every
    record. After ``min_epochs``, stops early once the loss has improved by less
    than ``tol`` for ``patience`` consecutive epochs. The number of epochs
    actually run is ``predict.epochs``.
    """
    classes = sorted(set(labels))
    cidx = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    # feature index and scale
    scale: dict[str, float] = {}
    for row in rows:
        for k, v in row.items():
            a = abs(v)
            if a > scale.get(k, 0.0):
                scale[k] = a
    names = sorted(scale)
    fidx = {k: i for i, k in enumerate(names)}
    inv = [1.0 / scale[k] if scale[k] > 0 else 0.0 for k in names]

    agg: dict[tuple, list[float]] = {}
    for row, y in zip(rows, labels):
        key = tuple(sorted((fidx[k], v * inv[fidx[k]]) for k, v in row.items() if v != 0.0))
        counts = agg.setdefault(key, [0.0] * K)
        counts[cidx[y]] += 1.0
    uniq = list(agg.items())
    N = float(len(rows))
    D = len(names)

    def loss_only(W: list[list[float]], b: list[float]) -> float:
        loss = 0.0
        for key, counts in uniq:
            scores = [b[c] + sum(W[c][j] * v for j, v in key) for c in range(K)]
            m = max(scores)
            logz = m + math.log(sum(math.exp(s - m) for s in scores))
            for c in range(K):
                if counts[c]:
                    loss += counts[c] * (logz - scores[c])
        return loss / N + 0.5 * l2 * sum(w * w for row in W for w in row)

    def loss_grad(W: list[list[float]], b: list[float]):
        gW = [[0.0] * D for _ in range(K)]
        gb = [0.0] * K
        loss = 0.0
        for key, counts in uniq:
            wr = sum(counts)
            scores = [b[c] + sum(W[c][j] * v for j, v in key) for c in range(K)]
            m = max(scores)
            exps = [math.exp(s - m) for s in scores]
            z = sum(exps)
            logz = m + math.log(z)
            for c in range(K):
                if counts[c]:
                    loss += counts[c] * (logz - scores[c])
                coef = (wr * exps[c] / z - counts[c]) / N
                gb[c] += coef
                row = gW[c]
                for j, v in key:
                    row[j] += coef * v
        for c in range(K):
            Wc, Gc = W[c], gW[c]
            for j in range(D):
                Gc[j] += l2 * Wc[j]
        loss = loss / N + 0.5 * l2 * sum(w * w for row in W for w in row)
        return loss, gW, gb

    def descend(W, b, step):
        """Backtracking gradient step from (W, b): ``(new W, new b, step, loss there)``."""
        ly, gW, gb = loss_grad(W, b)
        g2 = sum(g * g for row in gW for g in row) + sum(g * g for g in gb)
        if g2 == 0.0:
            return W, b, step, ly
        while True:
            nW = [[w - step * g for w, g in zip(Wc, Gc)] for Wc, Gc in zip(W, gW)]
            nb = [x - step * g for x, g in zip(b, gb)]
            new = loss_only(nW, nb)
            if new <= ly - 0.5 * step * g2 or step < 1e-12:
                return nW, nb, step, new
            step *= 0.5

    W = [[0.0] * D for _ in range(K)]
    b = [0.0] * K
    loss = loss_only(W, b)
    losses = [loss]
    pW, pb = W, b  # previous accepted point, for the momentum direction
    tk = 1.0
    step = lr
    flat = 0
    ran = 0
    for _ in range(epochs):
        ran += 1
        tk1 = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
        beta = (tk - 1.0) / tk1
        if beta > 0.0:
            yW = [[w + beta * (w - v) for w, v in zip(Wc, Vc)] for Wc, Vc in zip(W, pW)]
            yb = [x + beta * (x - v) for x, v in zip(b, pb)]
        else:
            yW, yb = W, b
        nW, nb, step, new = descend(yW, yb, min(step * grow, max_lr))
        if new > loss and beta > 0.0:  # momentum overshot: restart from the best point
            nW, nb, step, new = descend(W, b, step)
            tk1 = 1.0
        if new > loss:  # not even a plain step descends: converged to machine precision
            break
        flat = flat + 1 if loss - new < tol else 0
        pW, pb, W, b, loss, tk = W, b, nW, nb, new, tk1
        losses.append(loss)
        if flat >= patience and ran >= min_epochs:
            break

    def predict(row: dict[str, float]) -> str:
        best, best_s = classes[0], -float("inf")
        for c in range(K):
            s = b[c]
            Wc = W[c]
            for k, v in row.items():
                j = fidx.get(k)
                if j is not None:
                    s += Wc[j] * v * inv[j]
            if s > best_s:
                best, best_s = classes[c], s
        return best

    predict.epochs = ran  # type: ignore[attr-defined]
    predict.losses = losses  # type: ignore[attr-defined]
    return predict


def _fit_lr_baseline(featurise: Callable[[Record], dict[str, float]], train: Sequence[Record],
                     seed: int, max_train: int | None) -> Callable[[Record], str]:
    rng = random.Random(seed)
    tr = _subsample(train, max_train, rng)
    predict = fit_lr([featurise(r) for r in tr], [r["target"] for r in tr])
    return lambda r: predict(featurise(r))


def _accuracy(predict: Callable[[Record], Hashable], test: Sequence[Record]) -> float:
    if not test:
        return float("nan")
    return sum(predict(r) == r["target"] for r in test) / len(test)


def fit_bag_of_tokens_lr(train: Sequence[Record], seed: int = 0, max_train: int | None = 20000):
    return _fit_lr_baseline(features_bag, train, seed, max_train)


def fit_local_window_baseline(train: Sequence[Record], seed: int = 0, max_train: int | None = 20000,
                              window: int = 6):
    return _fit_lr_baseline(lambda r: features_window(r, window), train, seed, max_train)


def fit_position_blind_bigram(train: Sequence[Record], seed: int = 0, max_train: int | None = 20000):
    return _fit_lr_baseline(features_bigram, train, seed, max_train)


def bag_of_tokens_lr(train: Sequence[Record], test: Sequence[Record], seed: int = 0,
                     max_train: int | None = 20000) -> float:
    """Multinomial LR on token counts plus length, ¬ count, ¬ parity, distinct atoms."""
    if not train:
        return float("nan")
    return _accuracy(fit_bag_of_tokens_lr(train, seed, max_train), test)


def local_window_baseline(train: Sequence[Record], test: Sequence[Record], seed: int = 0,
                          max_train: int | None = 20000, window: int = 6) -> float:
    """LR that sees only n-grams in the last ``window`` tokens (the conclusion/query)."""
    if not train:
        return float("nan")
    return _accuracy(fit_local_window_baseline(train, seed, max_train, window), test)


def position_blind_bigram(train: Sequence[Record], test: Sequence[Record], seed: int = 0,
                          max_train: int | None = 20000) -> float:
    """LR on a bag of adjacent token bigrams, ignoring where in the input they occur."""
    if not train:
        return float("nan")
    return _accuracy(fit_position_blind_bigram(train, seed, max_train), test)


# ---------------------------------------------------------------------------
# lookup baselines: nearest neighbour and exact match
# ---------------------------------------------------------------------------

def _majority(counts: Counter, tie_key: str) -> Hashable:
    """Most common label; ties broken by a RNG seeded from ``tie_key`` (deterministic)."""
    top = max(counts.values())
    tied = sorted(lab for lab, c in counts.items() if c == top)
    return tied[0] if len(tied) == 1 else random.Random(tie_key).choice(tied)


def fit_knn(train: Sequence[Record], seed: int = 0):
    """Exact 1-NN on token multisets under L1 distance, over the *whole* train side.

    Train is deduped by token-count bag with per-bag label counts. Each bag is
    encoded as a thermometer code in one integer (token ``t`` with count ``c``
    sets ``c`` bits in ``t``'s field), so the L1 distance of two bags is
    ``(a ^ b).bit_count()``. An exact-bag query is a dictionary lookup (distance
    0 is only possible for the same bag). Otherwise the bags whose length is
    within ``D`` of the query are scanned, and ``D`` is widened to the best
    distance found until it covers it (the distance is at least the length
    difference, so no bag outside the window can match or beat the best).
    Neighbours tied at the minimum distance vote with their train label counts;
    a tied vote is broken by an RNG seeded from ``seed`` and the query bag.
    Tokens unseen in train and counts above the train maximum are added to the
    distance exactly.
    """
    by_bag: dict[tuple, Counter] = {}
    for r in train:
        key = tuple(sorted(Counter(tokens(r)).items()))
        by_bag.setdefault(key, Counter())[r["target"]] += 1
    vocab = sorted({t for key in by_bag for t, _ in key})
    tid = {t: i for i, t in enumerate(vocab)}
    width = max((c for key in by_bag for _, c in key), default=1)
    ones = [(1 << c) - 1 for c in range(width + 1)]

    def encode(key: tuple) -> int:
        code = 0
        for t, c in key:
            code |= ones[c] << (tid[t] * width)
        return code

    entries = sorted(((sum(c for _, c in key), encode(key), labs) for key, labs in by_bag.items()),
                     key=lambda e: e[:2])
    lens = [e[0] for e in entries]
    codes = [e[1] for e in entries]
    labels = [e[2] for e in entries]
    exact = {e[1]: e[2] for e in entries}
    cache: dict[tuple, Hashable] = {}

    def predict(r: Record) -> Hashable:
        qkey = tuple(sorted(Counter(tokens(r)).items()))
        hit = cache.get(qkey)
        if hit is not None:
            return hit
        code = extra = 0
        for t, c in qkey:
            j = tid.get(t)
            if j is None:
                extra += c
                continue
            if c > width:
                extra += c - width
                c = width
            code |= ones[c] << (j * width)
        tie_key = f"knn-{seed}-{qkey!r}"
        if extra == 0 and code in exact:
            lab = _majority(exact[code], tie_key)
        elif not codes:
            lab = None
        else:
            nq = sum(c for _, c in qkey)
            d = 3
            while True:
                lo, hi = bisect_left(lens, nq - d), bisect_right(lens, nq + d)
                if lo < hi:
                    ds = list(map(int.bit_count, map(code.__xor__, codes[lo:hi])))
                    best = min(ds) + extra
                    if best <= d:
                        break
                    d = best
                else:
                    d *= 2
            m = best - extra
            votes: Counter = Counter()
            for i, dist in enumerate(ds):
                if dist == m:
                    votes.update(labels[lo + i])
            lab = _majority(votes, tie_key)
        cache[qkey] = lab
        return lab

    return predict


def knn_lookup(train: Sequence[Record], test: Sequence[Record], seed: int = 0,
               max_test: int | None = None) -> float:
    """Accuracy of :func:`fit_knn`. ``max_test`` (default: none) subsamples the test side, seeded."""
    if not train:
        return float("nan")
    te = _subsample(test, max_test, random.Random(seed))
    return _accuracy(fit_knn(train, seed), te)


def fit_exact_match(train: Sequence[Record], seed: int = 0):
    """Majority train label for inputs whose exact string occurs in train, else the
    train majority class. Ties are broken by an RNG seeded from ``seed``."""
    by_input: dict[str, Counter] = {}
    overall: Counter = Counter()
    for r in train:
        by_input.setdefault(r["input"], Counter())[r["target"]] += 1
        overall[r["target"]] += 1
    default = _majority(overall, f"exact-{seed}") if overall else None

    def predict(r: Record) -> Hashable:
        c = by_input.get(r["input"])
        return default if c is None else _majority(c, f"exact-{seed}-{r['input']}")

    return predict


def exact_match_baseline(train: Sequence[Record], test: Sequence[Record], seed: int = 0) -> float:
    """Accuracy of :func:`fit_exact_match`: fires when train and test share exact inputs."""
    if not train:
        return float("nan")
    return _accuracy(fit_exact_match(train, seed), test)


def input_overlap(train: Sequence[Record], test: Sequence[Record]) -> float:
    """Fraction of test records whose exact input string also occurs in train."""
    if not test:
        return float("nan")
    seen = {r["input"] for r in train}
    return sum(r["input"] in seen for r in test) / len(test)


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------

def wilson_interval(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion ``p`` observed on ``n`` trials."""
    if n <= 0 or p != p:
        return float("nan"), float("nan")
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def gate_verdict(acc: float, test: Sequence[Record], train: Sequence[Record] = ()) -> dict:
    """Apply the single gate rule (D4; module docstring). Returns ``acc``, ``chance`` (the
    majority-class rate on ``test``; the key keeps its old name), ``normalised`` (the gated
    gain ``g = (acc - majority) / (1 - majority)``; for two classes folded onto
    ``max(acc, 1 - acc)`` and negated when inverted), ``n_classes``, ``n_test``, the Wilson
    ``ci_lo``/``ci_hi``, ``signed`` (the per-seed statistic that :func:`aggregate_seed_rows`
    averages), ``passed`` (``g <= GATE_GAIN``), ``inverted`` (two classes only: failed from
    below chance) and ``under_010`` (same as ``passed``, kept for the report column).
    ``passed`` is False for a NaN accuracy, an empty test side or a test side with a single
    class (``single_class``); sample size is judged by :func:`run_baselines`."""
    labels = Counter(r["target"] for r in test)
    n_test = len(test)
    n_classes = len(set(labels) | {r["target"] for r in train})
    chance = max(labels.values()) / n_test if labels else float("nan")
    lo, hi = wilson_interval(acc, n_test)
    base = {"acc": acc, "chance": chance, "n_classes": n_classes, "n_test": n_test,
            "ci_lo": lo, "ci_hi": hi}
    nan = float("nan")
    if acc != acc or not labels:
        return {**base, "normalised": nan, "signed": nan, "passed": False, "inverted": False,
                "under_010": False, "single_class": False}
    if len(labels) < 2:
        return {**base, "normalised": nan, "signed": nan, "passed": False, "inverted": False,
                "under_010": False, "single_class": True}
    if n_classes <= 2:
        best = max(acc, 1.0 - acc)
        normalised = (best - chance) / (1.0 - chance)
        g = max(normalised, 0.0)
        signed = g if acc >= 0.5 else -g
        passed = normalised <= GATE_GAIN + 1e-9  # float slack: 0.55 at chance 0.5 is exactly on the line
        inverted = not passed and acc < 0.5
        if inverted:
            normalised = -normalised
    else:
        normalised = (acc - chance) / (1.0 - chance)
        signed = normalised
        passed = normalised <= GATE_GAIN + 1e-9  # upper side only (module docstring)
        inverted = False
    return {**base, "normalised": normalised, "signed": signed, "passed": passed, "inverted": inverted,
            "under_010": passed, "single_class": False}


class ExemptRule(NamedTuple):
    """``task`` (the group's test records all have it), ``baseline`` (``"*"`` = all),
    ``applies(group_test_records)`` and a printed ``reason``."""
    task: str
    baseline: str
    applies: Callable[[Sequence[Record]], bool]
    reason: str


def _always(recs: Sequence[Record]) -> bool:
    return True


def _rung_r0(recs: Sequence[Record]) -> bool:
    return bool(recs) and all(r.get("meta", {}).get("rung") == "R0" for r in recs)


_R0_REASON = ("a reversed R0 link breaks at a uniformly random position, so 'last link reversed' "
              "scores 0.5 + 0.5/k, and it puts the top stage digit in antecedent position, "
              "inherent to R0's design (progress spec issue 5)")

def _bind_depth1(recs: Sequence[Record]) -> bool:
    return bool(recs) and all(r.get("meta", {}).get("binding_depth") == 1 for r in recs)


BIND_DEPTH1_REASON = "depth 1 is a lookup by design (spec issue 15)"
BIND_VIEW_TASK = "bind_answered_vs_bottom"
"""Task name of the derived binary view of ``bind`` (target ``⊥`` vs answered) that the gate builds."""

ORDER_FREE = ("bag_of_tokens_lr", "knn_lookup", "exact_match_baseline")
"""Baselines that see no order: a gain over majority is a spurious shortcut (D1), gated on every split."""
WINDOWED = ("local_window_baseline", "position_blind_bigram")
"""Baselines that see a local window or adjacent pairs: on ``evaluate`` they compute depth-1 sub-formulas."""
EVALUATE_TASKS = ("evaluate", "evaluate_pos")
EVAL_WINDOWED_REASON = "partial computation of depth-1 sub-formulas is legitimate (D1)"
EVAL_GATED_REASON = "design problem if windowed accuracy is still well above majority at depth >= 3 (D1)"
EVAL_SHALLOW_MAX_DEPTH = 2


def eval_depth(record: Record) -> int | None:
    """Formula depth for the D1 stratification: ``meta.pair_depth`` when present (a formula and its
    negation share it), else ``meta.depth``; None if neither is there."""
    meta = record.get("meta") or {}
    d = meta.get("pair_depth")
    return d if d is not None else meta.get("depth")


DERIVED_FIELDS: dict[str, Callable[[Record], Hashable]] = {"eval_depth": eval_depth}
"""Group fields computed from a record rather than read from ``meta`` (``--by eval_depth``)."""


def _group_value(record: Record, field: str) -> Hashable:
    fn = DERIVED_FIELDS.get(field)
    return fn(record) if fn is not None else (record.get("meta") or {}).get(field)


def _eval_shallow(recs: Sequence[Record]) -> bool:
    depths = [eval_depth(r) for r in recs]
    return bool(depths) and all(d is not None and d <= EVAL_SHALLOW_MAX_DEPTH for d in depths)


EXEMPT: set[ExemptRule] = {
    ExemptRule("bind_light", "*", _always, "bag-of-tokens task by design (EXP-3 control)"),
    ExemptRule(BIND_VIEW_TASK, "*", _bind_depth1, BIND_DEPTH1_REASON),
    ExemptRule("compose", "local_window_baseline", _rung_r0, _R0_REASON),
    ExemptRule("compose", "position_blind_bigram", _rung_r0, _R0_REASON),
    *(ExemptRule(task, b, _eval_shallow, EVAL_WINDOWED_REASON) for task in EVALUATE_TASKS for b in WINDOWED),
}
"""Report-only (task, baseline, group-predicate) rules. Matched against the test records
of the row being scored, so they apply with or without ``--by``. The ``evaluate`` rules cover
a group only if every item is at depth <= 2 (:func:`eval_depth`); a group that mixes in a
deeper item, or has no depth, is gated."""


def exemption(baseline: str, group: Sequence[Record]) -> str | None:
    """Reason string if an :data:`EXEMPT` rule covers this baseline on these test records."""
    tasks = {r.get("task") for r in group}
    if len(tasks) != 1:
        return None
    for rule in sorted(EXEMPT, key=lambda x: (x.task, x.baseline)):
        if rule.task in tasks and rule.baseline in ("*", baseline) and rule.applies(group):
            return rule.reason
    return None


FITTERS: dict[str, Callable[..., Callable[[Record], Hashable]]] = {
    "bag_of_tokens_lr": fit_bag_of_tokens_lr,
    "knn_lookup": fit_knn,
    "local_window_baseline": fit_local_window_baseline,
    "position_blind_bigram": fit_position_blind_bigram,
    "exact_match_baseline": fit_exact_match,
}

BASELINES: dict[str, Callable[..., float]] = {
    "bag_of_tokens_lr": bag_of_tokens_lr,
    "knn_lookup": knn_lookup,
    "local_window_baseline": local_window_baseline,
    "position_blind_bigram": position_blind_bigram,
    "exact_match_baseline": exact_match_baseline,
}


def _group_key_order(keys: list[tuple]) -> list[tuple]:
    try:
        return sorted(keys)
    except TypeError:
        return sorted(keys, key=lambda k: tuple(str(v) for v in k))


def run_baselines(train: Sequence[Record], test: Sequence[Record], seed: int = 0,
                  exempt: bool = False, by: Sequence[str] = (), min_test: int = MIN_TEST,
                  baselines: Sequence[str] | None = None) -> list[dict]:
    """Result rows for a (train, test) split: one per baseline, or per (baseline, group)
    when ``by`` names meta fields. Each model is fitted once on ``train`` and scored on
    every group's test items. ``exempt=True`` forces report-only on every row.

    Row keys: ``baseline``, ``group`` (``""`` without ``by``), ``n_train``, ``n_test``,
    ``overlap`` (exact-input overlap of the group's test items with train), the
    :func:`gate_verdict` fields, ``exempt`` / ``exempt_reason``, ``verdict`` (``PASS``,
    ``FAIL``, ``FAIL (inverted)``, ``too small``, ``n/a`` or ``report-only``) and
    ``failed`` (True if this row fails the gate run).
    """
    names = list(baselines) if baselines is not None else list(FITTERS)
    by = tuple(by)
    buckets: dict[tuple, list[int]] = {}
    for i, r in enumerate(test):
        buckets.setdefault(tuple(_group_value(r, f) for f in by), []).append(i)
    if not by:
        groups = [("", list(range(len(test))))]
    else:
        groups = [(",".join(f"{f}={v}" for f, v in zip(by, key)), buckets[key])
                  for key in _group_key_order(list(buckets))]
    train_inputs = {r["input"] for r in train}

    preds: dict[str, list] = {}
    for name in names:
        predict = FITTERS[name](train, seed) if train else (lambda r: None)
        preds[name] = [predict(r) for r in test]

    rows = []
    for label, idx in groups:
        grp = [test[i] for i in idx]
        overlap = (sum(r["input"] in train_inputs for r in grp) / len(grp)) if grp else float("nan")
        for name in names:
            acc = (sum(preds[name][i] == test[i]["target"] for i in idx) / len(idx)) if idx else float("nan")
            v = gate_verdict(acc, grp, train)
            reason = "forced report-only" if exempt else exemption(name, grp)
            v.update(baseline=name, group=label, n_train=len(train), n_test=len(grp),
                     overlap=overlap, exempt=reason is not None, exempt_reason=reason or "")
            v["verdict"], v["failed"] = _verdict(v, min_test)
            rows.append(v)
    return rows


def _verdict(v: dict, min_test: int) -> tuple[str, bool]:
    """``(verdict, failed)`` for a row with the :func:`gate_verdict` fields plus ``exempt``."""
    if v["acc"] != v["acc"] or not v["n_test"]:
        return "n/a", True
    if v.get("single_class"):
        # uninformative, but only a broken run if the row was meant to gate (e.g. a tiny
        # report-only depth group of windowed baselines on evaluate_pos is not)
        return "n/a", not v["exempt"]
    if v["exempt"]:
        return "report-only", False
    if v["n_test"] < min_test:
        return "too small", True
    if v["passed"]:
        return "PASS", False
    return ("FAIL (inverted)" if v["inverted"] else "FAIL"), True


def aggregate_seed_rows(seed_rows: Sequence[dict], min_test: int = MIN_TEST) -> dict:
    """One row from the rows of the same (baseline, group) under several split seeds.

    The gate rule is applied to the mean over seeds of ``signed`` (module docstring):
    two classes fail when ``|mean| > 0.10`` (``FAIL (inverted)`` below the negative bound),
    more classes when ``mean > 0.10`` (upper side only). ``normalised`` is that mean; ``norm_min``/``norm_max``
    its extremes; ``acc``, ``chance``, ``n_train``, ``n_test`` and ``overlap`` are means
    (``n_test`` rounded); ``ci_lo``/``ci_hi`` the union of the per-seed Wilson intervals;
    ``n_seeds`` the number of rows. The size floor applies to the mean ``n_test``. A row
    is ``n/a`` if any seed's is, and exempt if any seed's is (the exemption depends on
    the group, not the seed).
    """
    rows = list(seed_rows)
    if not rows:
        raise ValueError("no rows to aggregate")
    nan = float("nan")

    def mean(key: str) -> float:
        vals = [r[key] for r in rows]
        return sum(vals) / len(vals) if all(v == v for v in vals) else nan

    out = {k: rows[0].get(k) for k in ("baseline", "group", "partition", "exempt", "exempt_reason")}
    out["exempt"] = any(r["exempt"] for r in rows)
    out["exempt_reason"] = next((r["exempt_reason"] for r in rows if r["exempt_reason"]), "")
    n_classes = max(r["n_classes"] for r in rows)
    bad = any(r["acc"] != r["acc"] or r.get("single_class") or not r["n_test"] for r in rows)
    signed = [r["signed"] for r in rows]
    m = mean("signed")
    out.update(
        n_seeds=len(rows), n_classes=n_classes, acc=mean("acc"), chance=mean("chance"),
        n_train=round(mean("n_train")), n_test=round(mean("n_test")), overlap=mean("overlap"),
        ci_lo=min(r["ci_lo"] for r in rows) if not bad else nan,
        ci_hi=max(r["ci_hi"] for r in rows) if not bad else nan,
        normalised=m, norm_min=min(signed) if not bad else nan, norm_max=max(signed) if not bad else nan,
        single_class=any(r.get("single_class") for r in rows),
    )
    if bad or m != m:
        out.update(passed=False, inverted=False, under_010=False)
    elif n_classes <= 2:
        ok = abs(m) <= GATE_GAIN + 1e-9
        out.update(passed=ok, inverted=m < -GATE_GAIN - 1e-9, under_010=ok)
    else:
        ok = m <= GATE_GAIN + 1e-9
        out.update(passed=ok, inverted=False, under_010=ok)
    out["verdict"], out["failed"] = _verdict(out, min_test)
    return out


# ---------------------------------------------------------------------------
# splits and CLI
# ---------------------------------------------------------------------------

def random_split(records: Sequence[Record], seed: int = 0,
                 test_fraction: float = 0.2) -> tuple[list[Record], list[Record]]:
    """Random split that keeps minimal pairs together: records sharing a
    ``meta["pair_id"]`` land on the same side; records without one are split
    individually. Units are shuffled with ``seed`` and moved to test until at
    least ``test_fraction`` of the records are there (exactly that fraction when
    there are no pair ids)."""
    units: dict[Hashable, list[int]] = {}
    for i, r in enumerate(records):
        pid = (r.get("meta") or {}).get("pair_id")
        units.setdefault(("pair", pid) if pid is not None else ("rec", i), []).append(i)
    order = list(units)
    random.Random(seed).shuffle(order)
    n_test = int(round(test_fraction * len(records)))
    test_ids: list[int] = []
    for u in order:
        if len(test_ids) >= n_test:
            break
        test_ids.extend(units[u])
    held = set(test_ids)
    train = [r for i, r in enumerate(records) if i not in held]
    return train, [records[i] for i in test_ids]


def build_split_info(records: Sequence[Record], spec: str, seed: int = 0):
    """``(train, test, info)``; ``info["dropped"]`` counts records a threshold split
    could not place because the meta field is ``None``/absent."""
    if spec == "random":
        train, test = random_split(records, seed)
        return train, test, {"dropped": 0}
    if spec.startswith("threshold:"):
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError("threshold split is threshold:<meta_field>:<max_train>")
        field = parts[1]
        kept = [r for r in records if r["meta"].get(field) is not None]
        train, test = threshold_split(kept, field, float(parts[2]) if "." in parts[2] else int(parts[2]))
        return train, test, {"dropped": len(records) - len(kept), "field": field}
    if spec == "formula":
        try:
            train, test = formula_split(records, seed=seed)
        except KeyError as e:
            raise ValueError(f"formula split needs evaluate records (meta {e} missing)") from e
        return train, test, {"dropped": 0}
    if spec == "function":
        train, test = function_split(records, seed=seed)
        # D5 addendum: constants pinned to train, train side re-balanced per token-multiset cell
        return train, test, {"dropped": 0, "rebalanced_out": len(records) - len(train) - len(test)}
    if spec.startswith("group:"):
        field = spec[len("group:"):]
        if not field:
            raise ValueError("group split is group:<meta_field>")
        train, test = group_split(records, field, seed=seed)
        return train, test, {"dropped": 0}
    raise ValueError(f"unknown split {spec!r}; use random, formula, function, group:<meta_field> "
                     "or threshold:<meta_field>:<max_train>")


def build_split(records: Sequence[Record], spec: str, seed: int = 0) -> tuple[list[Record], list[Record]]:
    """``random`` (pair-safe), ``formula``, ``function``, ``group:<meta_field>`` or
    ``threshold:<meta_field>:<max_train>`` (records whose field is None are dropped; use
    :func:`build_split_info` to learn how many)."""
    train, test, _ = build_split_info(records, spec, seed)
    return train, test


def _fmt(x: float, nd: int = 4) -> str:
    return "n/a" if x != x else f"{x:.{nd}f}"


def format_table(rows: Sequence[dict], split: str) -> str:
    grouped = any(r.get("group") for r in rows)
    head = ["baseline", "split"] + (["group"] if grouped else []) + [
        "n_train", "n_test", "ex_overlap", "acc", "ci95", "normalised", "<=0.10", "verdict"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        na = r["acc"] != r["acc"]
        cells = [r["baseline"], split] + ([r.get("group", "")] if grouped else []) + [
            str(r["n_train"]), str(r["n_test"]), _fmt(r.get("overlap", float("nan")), 3),
            _fmt(r["acc"]), "n/a" if na else f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]",
            _fmt(r["normalised"]), "n/a" if na else ("yes" if r["under_010"] else "no"), r["verdict"]]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="latent_logic.data.shortcut", description=__doc__.split("\n")[0])
    ap.add_argument("file", help="JSONL corpus")
    ap.add_argument("--split", default="random", help="random | formula | function | group:<meta_field> | threshold:<meta_field>:<max_train>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by", default="", help="comma-separated meta fields (or eval_depth): one row per baseline x group")
    ap.add_argument("--min-test", type=int, default=MIN_TEST,
                    help="test items below which a row is 'too small' and fails the run")
    args = ap.parse_args(argv)

    records = list(read_jsonl(args.file))
    train, test, info = build_split_info(records, args.split, args.seed)
    if info["dropped"]:
        print(f"# threshold split dropped {info['dropped']} of {len(records)} records "
              f"with meta.{info['field']} = None")
    if info.get("rebalanced_out"):
        print(f"# function split re-balanced the train side per token-multiset cell: {info['rebalanced_out']} "
              f"train records dropped (D5 addendum)")
    by = [f for f in args.by.split(",") if f]
    rows = run_baselines(train, test, seed=args.seed, by=by, min_test=args.min_test)
    print(format_table(rows, args.split))
    for reason in sorted({r["exempt_reason"] for r in rows if r["exempt_reason"]}):
        print(f"# report-only: {reason}")
    return 1 if any(r["failed"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
