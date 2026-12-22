"""Binding tasks (EXP-3 section 3): ``bind``, its control ``bind_light``, and the ``slot_only`` flag.

Dependency-free. Record schema as everywhere: ``{"id", "task", "input", "target", "meta"}``.
There is no ascii style: ``bind`` and ``bind_light`` have a fixed vocabulary (``→ ; <sep> ⊥`` and
single-letter atoms) and no ``--style`` flag. Ids are ``bind-s<seed>-<idx>`` and ``bind_light-s<seed>-<idx>``.
No two records of one call share an ``input`` (see "Duplicates" below).

slot_only
---------
A validity minimal pair is *slot-only* when the valid instance and its shadow
carry the same token multiset (premises plus conclusion): they differ only in
which formula sits in which slot. ``slot_only`` computes this from rendered
tokens; ``slot_only_by_rule`` applies it to every atomic instantiation of every
rule and requires all instantiations of a rule to agree; ``add_slot_only`` returns
copies of ``validity`` records with ``meta["slot_only"]`` set, pairing them by
``meta.pair_id`` (strict: every pair id must have exactly two records).

bind
----
Input (tokens, space-separated)::

    p → q ; r → s ; t → p ; <sep> cons p        target q
    p → q ; r → s ; t → p ; <sep> ante p        target t
    p → q ; r → s ; t → p ; <sep> cons2 t       target q     (t→p→q)

Premises are ``k = n_roles`` conditionals over distinct-per-role atoms: each
atom is the antecedent of at most one premise and the consequent of at most
one (a partial injection ``f``, no self-loops, cycles allowed), in shuffled
order. ``cons X`` asks for ``f(X)`` (what X implies), ``ante X`` for the
atom that implies X, ``f^-1(X)``. Query token format: ``cons`` / ``ante`` for
``binding_depth`` 1 and ``cons2`` / ``ante2`` / ``cons3`` / ``ante3`` for depth
2 / 3 (``<role><depth>``); the target is the atom ``depth`` links along, or
``⊥`` when a link is missing. The queried atom always occurs in the premises
(in the other role, or at a dead end), so absence of the atom never gives the
answer away. ``n_roles`` is at most ``len(POOL) - 1`` (checked up front).

Atom pool: the 20 single letters in ``POOL`` (``a b c d g h j m n p q r s t u v
w x y z``; ``e f i k l o`` are left out as in ``inference._CHAIN_POOL``). With
the structure tokens ``→ ; <sep> cons ante cons2 cons3 ante2 ante3 has ⊥ 0 1``
the vocabulary is 33 tokens (limit 40).

Grid and sizes: ``n`` records are spread evenly over the cells
``(n_roles, binding_depth)`` with ``n_roles >= binding_depth`` (a depth-3 query
over 2 premises can only be ``⊥``, so those cells are skipped). Per cell and
exactly: 20% ``⊥`` (rounded), half ``ante`` / half ``cons``.

How an item is drawn (class-independent structure)
--------------------------------------------------
1. The premise structure (the *shape*: how many paths and cycles of what
   lengths, hence the number of distinct atoms and of atoms in both roles) is
   drawn first, from one distribution per ``(n_roles, binding_depth)`` cell that
   does not look at the class: a random partial injection (the ``_fill``
   process), kept only if the shape admits *both* an answered and a ``⊥`` query
   at this depth. So within a cell the shape distribution is identical for
   ``⊥`` and answered items and ``n_fillers``, the distinct-atom count and the
   shared-atom count carry no information about ``⊥`` (tested per cell; before
   this, MI(⊥; k, depth, distinct atoms) was 0.10 bits).
2. Only then is the query atom chosen among the atoms of that shape that give
   the item's class. Cycles occur at their natural rate, so a depth-2 / 3 target
   can equal the query atom (``x → y``, ``y → x``, ``cons2 x`` is ``x``); a depth-1
   target never does (no self-loops).
3. Answered items get their target atom from a per-cell balanced sequence
   (each atom ``floor`` or ``ceil`` of ``n_answered / 20`` times in every cell,
   so no cell is skewed by a global cap); the atom names of the shape are then
   relabelled by a uniform random permutation constrained to send the true
   target to that atom. Atoms are therefore exchangeable given the shape.

Duplicates
----------
An item whose input already occurred in the call is redrawn with the same class
parameters (``⊥`` or answered, ``ante`` or ``cons``, the assigned target atom), up
to ``MAX_DEDUP_TRIES`` times, so the per-cell class balance stays exact. A cell
whose distinct items run out drops the item instead (never loops) and issues a
:class:`dedup.ShortfallWarning`; the cell is then short of its allocation.
Records carry no ``pair_id`` (the gate's ``random`` split is record-level).

Confusable
----------
*Confusable* (queried atom occurs in both roles) is drawn per item to land near
50% overall (a preference among the candidate query atoms; the true value is
always recomputed from the emitted premises and stored in ``meta.confusable``).
It is **not** independent of the class in every cell, so analyses must
stratify confusable *within answered items* (or filter on
``meta.confusable_eligible``). ``meta.confusable_eligible`` is a per-cell
constant: True iff the cell can show every combination of {``⊥``, answered} x
{confusable, not}. It is False at depth 1, where ``cons X`` is ``⊥`` only if X
is never an antecedent, so ``⊥`` items are never confusable and "confusable"
is just "answered with an incoming link"; and False in cell ``(2, 2)``, where
the only shape with a dead end is the 3-atom path and its answered query (the
path start) occurs in one role only, so confusable is the same event as ``⊥``.
Elsewhere (``depth >= 2`` with ``n_roles >= 3``) a cycle or a longer path makes
all four combinations possible. The realised confusable share is a little under
50% where the cell is ineligible.

Known property: at depth 1 the class is decided by a local pattern (does the
query atom appear in the role that is needed, e.g. does X occur as an
antecedent for ``cons X``), which is inherent to a single lookup and not a
generator defect; depth 1 is a lookup and a local-window baseline can solve it.

bind_light (control=True)
-------------------------
Same premise generator and length (``has X`` is two tokens like ``cons X``).
Target ``1`` iff X is an antecedent of some premise; ``0`` items choose an X
that is absent from the premises entirely, so the label is presence, a
bag-of-tokens property that needs no role-filler retrieval (EXP-3 section 3
(iii)); the shortcut baselines are expected to solve it and the gate is
report-only. 50/50 exactly per cell. Half of the ``1`` items are confusable
(X is also a consequent); ``0`` items never are, so 25% overall. ``binding_depth``
is not a grid axis here: the cells are ``n_roles`` only and ``binding_depth`` is
1, because the query is a single membership test. ``min_steps`` = ``depth_parallel``
= ``steps_sequential`` = 1 (not None: one lookup is real, if trivial, compute, and
a number keeps the stratification columns defined for the matched grid).
``query_role`` is ``"ante"`` (the role asked about).
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Iterable, Iterator, Sequence

from ..logic.formula import render
from ..logic.inference import RULES, Instance, atomic_substitutions, minimal_pair
from .dedup import Seen, warn_shortfall

POOL: tuple[str, ...] = tuple("abcdghjmnpqrstuvwxyz")
BOTTOM = "⊥"
ARROW = "→"
PREMISE_SEP = ";"
QUERY_SEP = "<sep>"
P_BOTTOM = 0.20
MAX_ATTEMPTS = 2000
MAX_SHAPE_TRIES = 200_000
MAX_DEDUP_TRIES = 200  # redraws of one item before the cell is declared short
P_RETURN = 0.5  # answered items, depth >= 2: ask about an atom whose walk returns to itself, if the shape has one
P_CONF_ANSWERED = {1: 0.625, 2: 0.9, 3: 0.9}
P_CONF_BOTTOM = {1: 0.0, 2: 0.9, 3: 0.9}


# ------------------------------------------------------------------ slot_only

def _instance_tokens(inst: Instance) -> Counter:
    c: Counter = Counter()
    for f in (*inst.premises, inst.conclusion):
        c.update(render(f).split())
    return c


def slot_only(valid_instance: Instance, shadow_instance: Instance) -> bool:
    """True iff premises plus conclusion hold the same token multiset in both members."""
    return _instance_tokens(valid_instance) == _instance_tokens(shadow_instance)


def slot_only_by_rule() -> dict[str, bool]:
    """``rule name -> slot_only``, over every atomic instantiation (all must agree)."""
    out: dict[str, bool] = {}
    for rule in RULES:
        flags = {slot_only(*minimal_pair(rule, sub, "slot")) for sub in atomic_substitutions(rule)}
        if len(flags) != 1:  # pragma: no cover - would mean the flag depends on the atoms
            raise AssertionError(f"slot_only differs across substitutions of {rule.name}")
        out[rule.name] = flags.pop()
    return out


def add_slot_only(records: Iterable[dict], strict: bool = True) -> list[dict]:
    """Return the records with ``meta["slot_only"]`` set on ``validity`` records.

    Pairs are formed by ``meta.pair_id`` and the flag is computed from the pair's
    own token multisets. Inputs are **not mutated**: validity records come back
    as copies (record and ``meta`` dicts); other tasks pass through as the same
    objects, in the original order.

    ``pair_id`` must be unique per call. ``validity_records`` numbers its pairs
    per call, so concatenating two calls reuses ids and would pair the wrong
    records (or none); with ``strict=True`` (default) any pair id that does not
    have exactly two records raises ``ValueError`` naming it. ``strict=False``
    gives such records ``slot_only = None`` instead.
    """
    recs = list(records)
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        if r.get("task") == "validity":
            groups.setdefault(r["meta"]["pair_id"], []).append(i)
    if strict:
        bad = [pid for pid, idx in groups.items() if len(idx) != 2]
        if bad:
            raise ValueError(
                f"pair_id {bad[0]!r} has {len(groups[bad[0]])} validity records, expected 2 "
                f"({len(bad)} offending pair ids; concatenated validity_records calls reuse pair ids). "
                "Make pair ids unique or pass strict=False.")
    out = list(recs)
    for idx in groups.values():
        flag = (Counter(recs[idx[0]]["input"].split()) == Counter(recs[idx[1]]["input"].split())
                if len(idx) == 2 else None)
        for i in idx:
            out[i] = {**recs[i], "meta": {**recs[i]["meta"], "slot_only": flag}}
    return out


# ------------------------------------------------------------------ structure

Edge = tuple[str, str]


def _query_token(role: str, depth: int) -> str:
    return role if depth == 1 else f"{role}{depth}"


def _walk(g: dict[str, str], x: str, depth: int) -> str:
    """Follow ``depth`` links of ``g`` (ante -> cons) from x; ``⊥`` if one is missing."""
    for _ in range(depth):
        if x not in g:
            return BOTTOM
        x = g[x]
    return x


def _fill(rng: random.Random, edges: list[Edge], k: int, no_ante: set[str], no_cons: set[str]) -> bool:
    """Add random edges until k, keeping the partial injection; False if stuck."""
    used_a = {a for a, _ in edges}
    used_c = {c for _, c in edges}
    while len(edges) < k:
        free_a = [x for x in POOL if x not in used_a and x not in no_ante]
        free_c = [x for x in POOL if x not in used_c and x not in no_cons]
        if not free_a or not free_c:
            return False
        a = rng.choice(free_a)
        cs = [c for c in free_c if c != a]
        if not cs:
            return False
        c = rng.choice(cs)
        edges.append((a, c))
        used_a.add(a)
        used_c.add(c)
    return True


def _sample_shape(rng: random.Random, k: int, depth: int):
    """A class-independent premise structure for the cell ``(k, depth)``.

    Draws random partial injections (``_fill``) until one admits both an answered
    query and a ``⊥`` query at this depth, and returns ``(edges, answered, bottom)``:
    the cons-direction edges and the atoms (in ``POOL`` order) that give each class.
    The class is not consulted, so the shape distribution is the same for both.
    """
    for _ in range(MAX_SHAPE_TRIES):
        edges: list[Edge] = []
        if not _fill(rng, edges, k, set(), set()):
            continue
        g = dict(edges)
        atoms = {t for e in edges for t in e}
        answered = [x for x in POOL if x in atoms and _walk(g, x, depth) != BOTTOM]
        bottom = [x for x in POOL if x in atoms and _walk(g, x, depth) == BOTTOM]
        if answered and bottom:
            return edges, answered, bottom
    raise RuntimeError(f"no shape with both an answered and a bottom query for k={k} depth={depth}")


def _pick_query(rng: random.Random, edges: Sequence[Edge], cands: list[str], is_bot: bool, d: int) -> str:
    """Choose the query atom among ``cands`` (already shape- and class-feasible).

    Two documented preferences, neither of which touches the shape: with
    probability ``P_RETURN`` an answered depth >= 2 item asks about an atom whose
    walk returns to itself (a cycle member), if the shape has one; otherwise with
    the class- and depth-specific probability a confusable (both-roles) atom is
    preferred. Falls back to any candidate.
    """
    g = dict(edges)
    if not is_bot and d >= 2 and rng.random() < P_RETURN:
        ret = [c for c in cands if _walk(g, c, d) == c]
        if ret:
            return rng.choice(ret)
    p_conf = (P_CONF_BOTTOM if is_bot else P_CONF_ANSWERED).get(d, 0.5)
    want_conf = rng.random() < p_conf
    return rng.choice([c for c in cands if _confusable(edges, c) == want_conf] or cands)


def _balanced_atoms(m: int, rng: random.Random) -> list[str]:
    """``m`` atoms, each ``floor`` or ``ceil`` of ``m / len(POOL)`` times, shuffled."""
    base = list(POOL)
    rng.shuffle(base)
    seq = (base * (m // len(POOL) + 1))[:m]
    rng.shuffle(seq)
    return seq


def _relabel(rng: random.Random, edges: Sequence[Edge], x: str, target: str, new_target: str):
    """Rename atoms by a uniform random permutation that sends ``target`` to ``new_target``."""
    src = [p for p in POOL if p != target]
    dst = [p for p in POOL if p != new_target]
    rng.shuffle(dst)
    sigma = dict(zip(src, dst))
    sigma[target] = new_target
    return [(sigma[a], sigma[c]) for a, c in edges], sigma[x]


def _confusable_eligible(k: int, depth: int) -> bool:
    """Whether the cell can show all of {bottom, answered} x {confusable, not}.

    False at depth 1 (a bottom item is never confusable) and in cell (2, 2) (the
    only shape with a dead end is a 3-atom path, whose answered start atom is in
    one role only). Otherwise a cycle or a longer path supplies every combination;
    ``tests/test_bind.py`` checks this against generated data.
    """
    return depth >= 2 and not (k == 2 and depth == 2)


def _confusable(edges: Sequence[Edge], x: str) -> bool:
    return any(a == x for a, _ in edges) and any(c == x for _, c in edges)


def _emit(kind: str, premises: Sequence[Edge], query: list[str], target: str, meta: dict) -> dict:
    toks: list[str] = []
    for a, c in premises:
        toks += [a, ARROW, c, PREMISE_SEP]
    toks += [QUERY_SEP, *query]
    return {"id": "", "task": kind, "input": " ".join(toks), "target": target, "meta": meta}


def _meta(k: int, premises: Sequence[Edge], depth: int, role: str, conf: bool, control: bool,
          eligible: bool = False) -> dict:
    return {
        "n_roles": k,
        "n_fillers": len({t for e in premises for t in e}),
        "binding_depth": depth,
        "query_role": role,
        "confusable": conf,
        "confusable_eligible": eligible,
        "min_steps": depth,
        "depth_parallel": depth,
        "steps_sequential": depth,
        "control": control,
    }


# ------------------------------------------------------------------ generators

def _alloc(cells: Sequence, n: int, rng: random.Random) -> list[int]:
    base, rem = divmod(n, len(cells))
    counts = [base] * len(cells)
    for i in rng.sample(range(len(cells)), rem):
        counts[i] += 1
    return counts


def _flags(m: int, rng: random.Random, p: float) -> list[bool]:
    nt = round(p * m)
    f = [True] * nt + [False] * (m - nt)
    rng.shuffle(f)
    return f


def bind_records(n_roles: Sequence[int] = (2, 4, 6, 8, 12, 16), binding_depth: Sequence[int] = (1, 2, 3),
                 n: int = 1000, control: bool = False, seed: int = 0) -> Iterator[dict]:
    """``bind`` (or ``bind_light`` with ``control=True``) records; see the module docstring.

    Arguments are validated by the call itself (not lazily on first ``next``).
    """
    if not n_roles or min(n_roles) < 1:
        raise ValueError("n_roles must be non-empty positive integers")
    if max(n_roles) > len(POOL) - 1:
        raise ValueError(f"n_roles up to {len(POOL) - 1} (pool size {len(POOL)} minus one: no self-loops "
                         f"means {len(POOL)} premises would have to close one cycle through every atom)")
    rng = random.Random(seed)
    seen = Seen()
    if control:
        cells = [(k, 1) for k in n_roles]
        records = _light(cells, n, rng, seen)
    else:
        cells = [(k, d) for k in n_roles for d in binding_depth if k >= d]
        if not cells:
            raise ValueError("no feasible (n_roles, binding_depth) cell: need n_roles >= binding_depth")
        records = _bind(cells, n, rng, seen)
    rng.shuffle(records)
    kind = "bind_light" if control else "bind"
    for i, r in enumerate(records):
        r["id"] = f"{kind}-s{seed}-{i:07d}"
    return iter(records)


def _bind(cells: list[tuple[int, int]], n: int, rng: random.Random, seen: Seen) -> list[dict]:
    counts = _alloc(cells, n, rng)
    out: list[dict] = []
    for (k, d), m in zip(cells, counts):
        bots = _flags(m, rng, P_BOTTOM)
        antes = _flags(m, rng, 0.5)
        new_targets = iter(_balanced_atoms(m - sum(bots), rng))  # per-cell balance, not a global cap
        eligible = _confusable_eligible(k, d)
        made = 0
        for is_bot, is_ante in zip(bots, antes):
            role = "ante" if is_ante else "cons"
            want = BOTTOM if is_bot else next(new_targets)
            for _ in range(MAX_DEDUP_TRIES):
                edges, answered, bottom = _sample_shape(rng, k, d)  # shape first: class-independent
                x = _pick_query(rng, edges, bottom if is_bot else answered, is_bot, d)
                if not is_bot:
                    edges, x = _relabel(rng, edges, x, _walk(dict(edges), x, d), want)
                premises = [(c, a) for a, c in edges] if is_ante else list(edges)
                rng.shuffle(premises)
                conf = _confusable(premises, x)
                rec = _emit("bind", premises, [_query_token(role, d), x], want,
                            _meta(k, premises, d, role, conf, False, eligible))
                if seen.admit([rec["input"]]):
                    out.append(rec)
                    made += 1
                    break
        if made < m:
            warn_shortfall(f"bind n_roles={k} binding_depth={d}", m, made, unit="records")
    return out


def _random_injection(rng: random.Random, k: int) -> list[Edge]:
    edges: list[Edge] = []
    for _ in range(MAX_ATTEMPTS):
        edges = []
        if _fill(rng, edges, k, set(), set()):
            return edges
    raise RuntimeError(f"could not build a {k}-premise injection")


def _light(cells: list[tuple[int, int]], n: int, rng: random.Random, seen: Seen) -> list[dict]:
    counts = _alloc(cells, n, rng)
    out: list[dict] = []
    for (k, _), m in zip(cells, counts):
        ones = _flags(m, rng, 0.5)
        made = 0
        for is_one in ones:
            for _ in range(MAX_DEDUP_TRIES):
                want_conf = rng.random() < 0.5
                for _ in range(MAX_ATTEMPTS):
                    edges = _random_injection(rng, k)
                    antes = [a for a, _ in edges]
                    atoms = {t for e in edges for t in e}
                    if is_one:
                        cands = [a for a in antes if _confusable(edges, a) == want_conf]
                    else:
                        cands = [z for z in POOL if z not in atoms]
                    if cands:
                        x = rng.choice(cands)
                        break
                else:
                    raise RuntimeError(f"could not generate a bind_light item for k={k}")
                rng.shuffle(edges)
                rec = _emit("bind_light", edges, ["has", x], "1" if is_one else "0",
                            _meta(k, edges, 1, "ante", _confusable(edges, x), True))
                if seen.admit([rec["input"]]):
                    out.append(rec)
                    made += 1
                    break
        if made < m:
            warn_shortfall(f"bind_light n_roles={k}", m, made, unit="records")
    return out
