"""Train/test splits for compositional and compute generalisation.

* :func:`threshold_split` – train on small values of a meta field, test on
  larger ones (depth, proof length, chain k). For negation-paired ``evaluate`` records
  use ``"pair_depth"`` (depth of the pair's positive member): both members of a pair share
  it, so a pair never straddles the threshold, whereas ``depth`` would put the negative
  member (one level deeper) on the other side.
* :func:`compound_split` – CFQ-style split: every atom is seen in training,
  held-out *combinations* of atoms appear only in test. Reports atom and
  compound divergence (Keysers et al. 2020, Chernoff coefficient with
  alpha 0.5 for atoms and 0.1 for compounds).
* :func:`extrapolation_split` – EXP-2 EX split: train on chain length k <= 4, test on k >= 5.
* :func:`order_transfer_split` – EXP-2 H7: train on one premise order, test on the other.
* :func:`pair_split` – keeps both members of a minimal pair on the same side.
* :func:`formula_split` – EXP-1 formula-held-out split: all assignments of a formula on one side
  (a formula and its negation together, when records carry ``pair_id``).
* :func:`group_split` – hold out whole groups of a meta field; :func:`function_split` – EXP-1 function-held-out
  split (groups by ``function_key``, so all formulas computing a function go to one side; constants stay in
  train and the train side is re-balanced within token-multiset cells by :func:`rebalance_cells`, D5 addendum).
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Callable, Hashable, Iterable, Sequence

Record = dict
Compound = tuple[Hashable, ...]


def threshold_split(records: Iterable[Record], field: str, max_train: int) -> tuple[list[Record], list[Record]]:
    train, test = [], []
    for r in records:
        v = r["meta"].get(field)
        if v is None:
            raise ValueError(f"record {r['id']} has no {field!r}; filter it first")
        (train if v <= max_train else test).append(r)
    return train, test


def chernoff_divergence(p: Counter, q: Counter, alpha: float) -> float:
    """1 - sum_k p_k^alpha q_k^(1-alpha) over normalised distributions."""
    tp, tq = sum(p.values()), sum(q.values())
    if tp == 0 or tq == 0:
        return 1.0
    keys = set(p) | set(q)
    coeff = sum((p[k] / tp) ** alpha * (q[k] / tq) ** (1 - alpha) for k in keys if p[k] and q[k])
    return 1.0 - coeff


def compound_split(records: Sequence[Record], compound_of: Callable[[Record], Compound],
                   test_fraction: float = 0.2, seed: int = 0) -> tuple[list[Record], list[Record], dict]:
    """Hold out whole compounds while keeping every atom in training.

    ``compound_of(record)`` returns a tuple of atoms, e.g.
    ``(meta["rule"], *meta["sub_shape"])`` for validity records.
    """
    rng = random.Random(seed)
    by_compound: dict[Compound, list[Record]] = {}
    for r in records:
        by_compound.setdefault(tuple(compound_of(r)), []).append(r)

    train_atom_support: Counter = Counter()
    for c, rs in by_compound.items():
        for a in set(c):
            train_atom_support[a] += 1

    order = list(by_compound)
    rng.shuffle(order)
    target = test_fraction * len(records)
    test_compounds: set[Compound] = set()
    n_test = 0
    for c in order:
        if n_test >= target:
            break
        # moving c to test must leave each of its atoms in some train compound
        if all(train_atom_support[a] > 1 for a in set(c)):
            test_compounds.add(c)
            n_test += len(by_compound[c])
            for a in set(c):
                train_atom_support[a] -= 1

    train = [r for c, rs in by_compound.items() if c not in test_compounds for r in rs]
    test = [r for c in test_compounds for r in by_compound[c]]

    def counts(rs: Sequence[Record]) -> tuple[Counter, Counter]:
        atoms, comps = Counter(), Counter()
        for r in rs:
            c = tuple(compound_of(r))
            comps[c] += 1
            atoms.update(c)
        return atoms, comps

    tr_a, tr_c = counts(train)
    te_a, te_c = counts(test)
    stats = {
        "n_train": len(train),
        "n_test": len(test),
        "n_test_compounds": len(test_compounds),
        "atom_divergence": chernoff_divergence(te_a, tr_a, 0.5),
        "compound_divergence": chernoff_divergence(te_c, tr_c, 0.1),
    }
    return train, test, stats


def pair_split(records: Sequence[Record], test_fraction: float = 0.2,
               seed: int = 0) -> tuple[list[Record], list[Record]]:
    """Random split by ``meta['pair_id']`` so minimal pairs never straddle the split."""
    rng = random.Random(seed)
    ids = sorted({r["meta"]["pair_id"] for r in records})
    rng.shuffle(ids)
    held = set(ids[: int(round(test_fraction * len(ids)))])
    train = [r for r in records if r["meta"]["pair_id"] not in held]
    test = [r for r in records if r["meta"]["pair_id"] in held]
    return train, test


def extrapolation_split(records: Iterable[Record], key: str = "k",
                        train_max: int = 4) -> tuple[list[Record], list[Record]]:
    """EXP-2 extrapolation: train on ``meta[key] <= train_max``, test on the larger values
    (default k = 5..8 after training on k <= 4). Minimal pairs stay together because both
    members share k."""
    return threshold_split(records, key, train_max)


def order_transfer_split(records: Iterable[Record], key: str = "order", train_value: str = "sorted",
                         test_value: str = "shuffled") -> tuple[list[Record], list[Record]]:
    """EXP-2 H7 order transfer: train on records whose ``meta[key]`` is ``train_value``, test on
    ``test_value``. Other values are dropped. Cells are generated independently per order, so no
    item appears on both sides."""
    train, test = [], []
    for r in records:
        v = r["meta"].get(key)
        if v is None:
            raise ValueError(f"record {r['id']} has no {key!r}")
        if v == train_value:
            train.append(r)
        elif v == test_value:
            test.append(r)
    return train, test


def formula_split(records: Sequence[Record], test_fraction: float = 0.2,
                  stratify: Sequence[str] = ("top", "negations"),
                  seed: int = 0) -> tuple[list[Record], list[Record]]:
    """EXP-1 formula-held-out split of ``evaluate`` records.

    Records are grouped by negation pair (``meta["pair_id"]``) when present, else by formula
    (``meta["formula"]``, else the input up to the ``;``), so a formula and its negation
    always land on the same side. Every group goes wholly to train or to test, so a held-out
    formula never appears in training under another assignment. Groups are
    stratified on the ``meta`` fields in ``stratify`` (default connective at
    the top and negation count; for a pair, the values of its positive member): the test
    count is ``round(test_fraction * n_groups)`` in total, shared out over the strata by largest remainder
    (so each stratum is within one formula of its fair share), then chosen at
    random inside each stratum. Both halves keep the input order. ``stratify=()``
    is a plain random split by formula.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    rng = random.Random(seed)
    keys_of = [r["meta"].get("pair_id") or r["meta"].get("formula") or r["input"].split(";")[0].strip()
               for r in records]
    groups: dict[str, list[Record]] = {}
    for key, r in zip(keys_of, records):
        groups.setdefault(key, []).append(r)
    strata: dict[tuple, list[str]] = {}
    for key, rs in groups.items():
        # a pair is stratified by its positive member (the same whatever the record order)
        rep = next((r for r in rs if r["meta"].get("pair_role") == "pos"), rs[0])
        strata.setdefault(tuple(rep["meta"][f] for f in stratify), []).append(key)
    n_test = int(round(test_fraction * len(groups)))
    shares = {s: test_fraction * len(keys) for s, keys in strata.items()}
    take = {s: int(share) for s, share in shares.items()}
    order = sorted(strata, key=lambda s: (-(shares[s] - take[s]), rng.random()))
    for s in order[: n_test - sum(take.values())]:
        take[s] += 1
    held: set[str] = set()
    for s, keys in sorted(strata.items(), key=lambda kv: repr(kv[0])):
        keys = sorted(keys)
        rng.shuffle(keys)
        held.update(keys[: take[s]])
    train = [r for key, r in zip(keys_of, records) if key not in held]
    test = [r for key, r in zip(keys_of, records) if key in held]
    return train, test


def group_split(records: Sequence[Record], key: str, test_fraction: float = 0.2,
                seed: int = 0) -> tuple[list[Record], list[Record]]:
    """Hold out whole groups: records sharing ``meta[key]`` land on the same side.

    The groups are visited in a seeded random order and moved to test while
    they fit under ``round(test_fraction * len(records))`` records (a group too
    big for the remaining room is skipped, so smaller groups later in the order
    can still fill it; the first group is always taken, so a test side is never
    empty unless there are no records). The fraction is therefore measured in
    records, not groups, and the test side falls short of the target by less
    than the smallest group not placed. Both halves keep the input order. A record
    without ``meta[key]`` (absent or ``None``) raises ``ValueError``.
    """
    return _group_split(records, lambda r: (r.get("meta") or {}).get(key), f"meta[{key!r}]", test_fraction, seed)


def _group_split(records: Sequence[Record], group_of: Callable[[Record], Hashable | None], what: str,
                 test_fraction: float, seed: int,
                 pinned: Callable[[Hashable], bool] | None = None) -> tuple[list[Record], list[Record]]:
    """``pinned(group)``: groups that are never held out (they always land on the train side)."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    groups: dict[Hashable, int] = {}
    keys_of = []
    for r in records:
        k = group_of(r)
        if k is None:
            raise ValueError(f"record {r['id']} has no {what}; filter it first")
        keys_of.append(k)
        groups[k] = groups.get(k, 0) + 1
    order = sorted((g for g in groups if not (pinned and pinned(g))), key=repr)
    random.Random(seed).shuffle(order)
    target = int(round(test_fraction * len(records)))
    held: set[Hashable] = set()
    n_test = 0
    for g in order:
        if n_test >= target:
            break
        if n_test + groups[g] <= target or not held:
            held.add(g)
            n_test += groups[g]
    train = [r for k, r in zip(keys_of, records) if k not in held]
    test = [r for k, r in zip(keys_of, records) if k in held]
    return train, test


def _is_constant_function(key: Hashable) -> bool:
    """A truth-table key (0/1 string) of a constant function: all one character. The constant pair's
    ``function_pair_key`` is the all-zero table."""
    return isinstance(key, str) and len(set(key)) == 1


def _token_bag(r: Record) -> tuple:
    return tuple(sorted(Counter(r["input"].split()).items()))


def rebalance_cells(records: Sequence[Record], seed: int = 0) -> list[Record]:
    """Drop records so that every token-multiset cell (bag of input tokens) has equal numbers of each of its
    two labels; the surplus is chosen by a draw seeded from ``seed``, and the input order is kept. Used on the
    train side of :func:`function_split` (owner decision D5 addendum): a held-out Boolean function's formulas
    share a label at each assignment, so after the holdout the cell-balanced ``evaluate`` corpus leaves train
    cells leaning against their held-out block, and order-free baselines (and a model) learn the complement.
    Cells with a single label are dropped whole."""
    rng = random.Random(f"rebalance-cells-{seed}")
    by_cell: dict[tuple, dict[str, list[int]]] = {}
    for i, r in enumerate(records):
        by_cell.setdefault(_token_bag(r), {}).setdefault(r["target"], []).append(i)
    keep: list[int] = []
    for labels in by_cell.values():
        if len(labels) < 2:
            continue
        k = min(len(v) for v in labels.values())
        for idx in labels.values():
            rng.shuffle(idx)
            keep.extend(idx[:k])
    keep.sort()
    return [records[i] for i in keep]


def function_split(records: Sequence[Record], test_fraction: float = 0.2,
                   seed: int = 0, constants_in_train: bool = True,
                   rebalance_train_cells: bool = True) -> tuple[list[Record], list[Record]]:
    """EXP-1 function-held-out split of ``evaluate`` records.

    Groups by ``meta["function_pair_key"]`` (the smaller of the truth table over the
    record's atoms and its complement) when present, else by ``meta["function_key"]``,
    so every formula computing a held-out Boolean function *or its complement*, with
    all of its assignments, goes to test: a function and its negation are never split, and
    no function is seen in training under another syntax. Stricter than :func:`formula_split`,
    which only holds out syntax: that leaves ``p`` and ``( p ∧ p )`` on opposite sides.
    See :func:`group_split` for how ``test_fraction`` is applied (records, not functions).

    Two defaults from the owner's D5 addendum (2026-10-25), after the cell-balanced corpus made the
    order-free baselines anti-predict on this split (bag of tokens g = -0.12, kNN -0.13 over three seeds,
    down to -0.28 on the seed that held out the constant pair):

    * ``constants_in_train``: the constant functions (truth table all 0 or all 1; 13.9% of depth <= 2
      formulas compute one) are never held out. They were 36% of the test side in the seed that drew them,
      and a bag-of-tokens model scored 0.06 on them: their tautology-shaped bags are distinctive and their
      label is fixed, so the balanced remainder in their cells is the exact complement.
    * ``rebalance_train_cells``: after the holdout the *train* side is re-balanced within every
      token-multiset cell (:func:`rebalance_cells`), so no train cell leans against its held-out block.
      Train shrinks (about 58k of 76.5k records in the gate's corpus); the test side is untouched.
      Measured per seed with both defaults: bag of tokens g -0.05, 0.00, -0.02; kNN -0.02, -0.00, +0.00.

    Both are off for the plain group holdout (``constants_in_train=False, rebalance_train_cells=False``).
    """
    train, test = _group_split(records, lambda r: (r.get("meta") or {}).get("function_pair_key")
                               or (r.get("meta") or {}).get("function_key"),
                               "meta['function_key']", test_fraction, seed,
                               pinned=_is_constant_function if constants_in_train else None)
    if rebalance_train_cells:
        train = rebalance_cells(train, seed)
    return train, test


def ex_coverage(train: Sequence[Record], test: Sequence[Record]) -> dict:
    """What a test side holds that its train side never shows (T1-D13): the tokens absent from every training
    input, and the longest input on each side. ``ok`` when no test token is unseen and no test input is longer
    than the longest training input, so no test item meets an untrained embedding or readout position."""
    seen = {t for r in train for t in r["input"].split()}
    unseen = sorted({t for r in test for t in r["input"].split()} - seen)
    train_max = max(len(r["input"].split()) for r in train)
    test_max = max(len(r["input"].split()) for r in test)
    return {"unseen_tokens": unseen, "train_max_len": train_max, "test_max_len": test_max,
            "ok": not unseen and train_max >= test_max}
