"""The fixed test sample and the pool of prompt examples (plan decision 4). No third-party imports."""

from __future__ import annotations

import hashlib
import random
from typing import Sequence

KINDS = ("GM", "BM", "GN", "BN")
CLASSES = ("good", "bad", "mixed", "neutral")


def _split_evenly(total: int, parts: int) -> list[int]:
    return [total // parts + (i < total % parts) for i in range(parts)]


def draw(records: Sequence[dict], pairs_per_kind: int = 300, shot_pairs_per_kind: int = 50,
         seed: int = 0) -> tuple[list[dict], list[dict]]:
    """``(sample, shots)``. ``sample``: ``pairs_per_kind`` whole twin pairs of each kind, spread evenly over the
    party counts present, in a seeded order with twins adjacent. ``shots``: ``shot_pairs_per_kind`` further whole
    pairs of each kind, none of them in the sample, from which prompt examples are taken. ``ValueError`` when a
    kind and party count has too few pairs."""
    pairs: dict[str, list[dict]] = {}
    for r in records:
        pairs.setdefault(r["meta"]["pair_id"], []).append(r)
    cells: dict[tuple[str, int], list[str]] = {}
    for pid, rs in sorted(pairs.items()):
        if len(rs) != 2:
            raise ValueError(f"pair {pid} has {len(rs)} records")
        cells.setdefault((rs[0]["meta"]["kind"], rs[0]["meta"]["n_parties"]), []).append(pid)
    sizes = sorted({n for _, n in cells})
    rng = random.Random(seed)
    sample_ids, shot_ids = [], []
    for kind in KINDS:
        for n, want, extra in zip(sizes, _split_evenly(pairs_per_kind, len(sizes)),
                                  _split_evenly(shot_pairs_per_kind, len(sizes))):
            ids = cells.get((kind, n), [])
            if len(ids) < want + extra:
                raise ValueError(f"kind {kind}, {n} parties: {len(ids)} pairs, {want + extra} wanted")
            picked = rng.sample(ids, want + extra)
            sample_ids += picked[:want]
            shot_ids += picked[want:]
    rng.shuffle(sample_ids)
    return [r for pid in sample_ids for r in pairs[pid]], [r for pid in sorted(shot_ids) for r in pairs[pid]]


def fingerprint(records: Sequence[dict]) -> str:
    h = hashlib.sha256()
    for r in records:
        h.update(f"{r['id']}\t{r['input']}\t{r['target']}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def shots_for(record: dict, pool: Sequence[dict], per_class: int = 2, seed: int = 0) -> list[dict]:
    """``per_class`` examples of each class for one item, in a shuffled order, the same for the same item and
    seed. The pool shares no pair with the sample, so an item's twin is never among them."""
    rng = random.Random(f"{seed}:{record['id']}")
    out = []
    for c in CLASSES:
        of_class = [r for r in pool if r["target"] == c]
        out += rng.sample(of_class, per_class)
    rng.shuffle(out)
    return out
