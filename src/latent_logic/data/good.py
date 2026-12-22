"""Task ``good``: does an option benefit without harm? (docs/plans/2026-11-14-good-task.md)

    p4 : a 2 b 0 c 1 ; p1 : a 1 b 1 c 3 ; p7 : a 0 b 0 c 0 ; ? c | a      -> mixed

Each row is one party (``p1``..``p8``; the numbers are names only) with the level (``0``..``3``, higher is
preferred, comparable only within the row) of every option (``a``..``e``). The question ``? x | d`` asks for the
class of option ``x`` against ``d``, what would otherwise happen: ``good`` / ``bad`` / ``mixed`` / ``neutral``
(:func:`latent_logic.logic.pareto.classify`, which also labels every record).

Records come in twins with the same ``meta.pair_id``, the same tokens and a different answer. Four kinds, equal in
number, so the four classes are balanced:

* ``GN`` / ``BN``: one affected party. The twin swaps, in that party's row, a third option's level with the
  queried option's level or with the default's (a fair coin, so the row's tokens lean neither high nor low),
  which makes the party unaffected: ``good`` or ``bad`` against ``neutral``.
* ``GM`` / ``BM``: ``k`` affected parties (2 <= k <= number of parties), all on one side. The twin swaps the
  queried and default levels in the rows of ``meta.n_swapped`` of them (1 <= n_swapped < k): ``mixed``.

Every kind draws the party count uniformly from ``n_parties`` and the option count uniformly from ``n_options``,
so neither carries the class. Party names are a random draw from all eight in random order, options a random
draw from ``a``-``e`` listed alphabetically in every row, the queried and default options uniform over ordered
pairs. Every cell is marginally uniform over the levels in every kind.
"""

from __future__ import annotations

import random
from typing import Iterator, Sequence

from ..logic.pareto import classify, counts
from .dedup import STALL_LIMIT, Seen, warn_shortfall

PARTIES = tuple(f"p{i}" for i in range(1, 9))
OPTIONS = ("a", "b", "c", "d", "e")
LEVELS = 4
KINDS = ("GM", "BM", "GN", "BN")
QUERY = "?"
AGAINST = "|"


def render(parties: Sequence[str], outcomes: Sequence[dict], option: str, default: str) -> str:
    rows = [" ".join([p, ":", *(f"{o} {row[o]}" for o in sorted(row)), ";"]) for p, row in zip(parties, outcomes)]
    return " ".join([*rows, QUERY, option, AGAINST, default])


def parse_good(text: str) -> tuple[list[str], list[dict], str, str]:
    """``(parties, outcomes, option, default)`` of a rendered item; ``ValueError`` if it is not one."""
    toks = text.split()
    if len(toks) < 4 or toks[-4] != QUERY or toks[-2] != AGAINST:
        raise ValueError(f"not a good item (no '{QUERY} x {AGAINST} d' at the end): {text!r}")
    option, default = toks[-3], toks[-1]
    parties, outcomes = [], []
    row: list[str] = []
    for t in toks[:-4]:
        if t != ";":
            row.append(t)
            continue
        if len(row) < 4 or row[1] != ":" or len(row) % 2:
            raise ValueError(f"malformed row {' '.join(row)!r} in {text!r}")
        parties.append(row[0])
        try:
            outcomes.append({row[i]: int(row[i + 1]) for i in range(2, len(row), 2)})
        except ValueError:
            raise ValueError(f"malformed row {' '.join(row)!r} in {text!r}") from None
        row = []
    if row or not parties:
        raise ValueError(f"unterminated or missing rows in {text!r}")
    return parties, outcomes, option, default


def _split_evenly(total: int, parts: int) -> list[int]:
    return [total // parts + (i < total % parts) for i in range(parts)]


def _draw_pair(kind: str, n_parties: int, n_options: Sequence[int], rng: random.Random):
    """``(parties, option, default, first outcomes, twin outcomes, n_swapped)`` for one twin pair of ``kind``."""
    m = rng.choice(list(n_options))
    opts = sorted(rng.sample(OPTIONS, m))
    parties = rng.sample(PARTIES, n_parties)
    x, d = rng.sample(opts, 2)
    rows = [{o: rng.randrange(LEVELS) for o in opts} for _ in range(n_parties)]
    for row in rows:  # everyone unaffected to start with
        row[d] = row[x]
    up = kind[0] == "G"  # the affected parties are better off under x (G) or worse off (B) in the first member
    if kind in ("GM", "BM"):
        k = rng.randint(2, n_parties)
        affected = rng.sample(range(n_parties), k)
        for j in affected:
            lo, hi = sorted(rng.sample(range(LEVELS), 2))
            rows[j][x], rows[j][d] = (hi, lo) if up else (lo, hi)
        swapped = rng.sample(affected, rng.randint(1, k - 1))
        twin = [dict(row) for row in rows]
        for j in swapped:
            twin[j][x], twin[j][d] = twin[j][d], twin[j][x]
        return parties, x, d, rows, twin, len(swapped)
    j = rng.randrange(n_parties)
    y = rng.choice([o for o in opts if o not in (x, d)])
    lo, hi = sorted(rng.sample(range(LEVELS), 2))
    rows[j][x], rows[j][d] = (hi, lo) if up else (lo, hi)
    moved = rng.choice((x, d))  # the cell the twin swaps with y: afterwards x and d are level
    kept = d if moved == x else x
    rows[j][y] = rows[j][kept]
    twin = [dict(row) for row in rows]
    twin[j][moved], twin[j][y] = twin[j][y], twin[j][moved]
    return parties, x, d, rows, twin, 1


def good_records(n: int = 8000, n_parties: Sequence[int] = tuple(range(2, 9)),
                 n_options: Sequence[int] = (3, 4, 5), seed: int = 0) -> Iterator[dict]:
    """``n`` records (rounded down to a multiple of 8): ``n // 8`` twin pairs of each kind, spread evenly over
    ``n_parties``. Each (kind, party count) cell draws from its own rng, seeded from ``(seed, kind, count)``. No
    two records of one call share an ``input``; a pair is skipped whole when either member repeats an earlier
    one, and a cell that stalls (``dedup.STALL_LIMIT``) emits what it has with a ``ShortfallWarning``. Record
    ids are ``good-s<seed>-<idx>``, pair ids ``good-s<seed>-<kind>-<count>-<n>``."""
    n_parties, n_options = sorted(set(n_parties)), sorted(set(n_options))
    if n < 8:
        raise ValueError(f"n must be at least 8 (one pair of each kind), got {n}")
    if not n_parties or n_parties[0] < 2 or n_parties[-1] > len(PARTIES):
        raise ValueError(f"n_parties must be within 2..{len(PARTIES)}, got {n_parties}")
    if not n_options or n_options[0] < 3 or n_options[-1] > len(OPTIONS):
        raise ValueError(f"n_options must be within 3..{len(OPTIONS)} (a neutral twin needs a third option), "
                         f"got {n_options}")
    seen = Seen()
    idx = 0
    for kind in KINDS:
        for count, quota in zip(n_parties, _split_evenly(n // 8, len(n_parties))):
            rng = random.Random(f"good-{seed}-{kind}-{count}")
            accepted = stall = 0
            while accepted < quota:
                if stall >= STALL_LIMIT:
                    warn_shortfall(f"good kind={kind} n_parties={count}", quota, accepted)
                    break
                parties, x, d, first, twin, n_swapped = _draw_pair(kind, count, n_options, rng)
                inputs = [render(parties, rows, x, d) for rows in (first, twin)]
                if not seen.admit(inputs):
                    stall += 1
                    continue
                stall = 0
                pair_id = f"good-s{seed}-{kind}-{count}-{accepted:06d}"
                accepted += 1
                for rows, text in zip((first, twin), inputs):
                    better, worse = counts(rows, x, d)
                    yield {
                        "id": f"good-s{seed}-{idx:07d}",
                        "task": "good",
                        "input": text,
                        "target": classify(rows, x, d),
                        "meta": {"kind": kind, "n_parties": count, "n_options": len(rows[0]),
                                 "n_affected": better + worse, "n_better": better, "n_worse": worse,
                                 "n_swapped": n_swapped, "query": x, "default": d, "pair_id": pair_id,
                                 "n_tokens": len(text.split()), "depth_parallel": 2, "steps_sequential": count,
                                 "min_steps": 2},
                    }
                    idx += 1
