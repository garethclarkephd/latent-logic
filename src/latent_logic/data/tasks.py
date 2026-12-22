"""Task generators. Every record has the same shape:

    {"id": str, "task": str, "input": str, "target": str, "meta": {...}}

``input`` is space-separated tokens. Every record carries
``meta["depth_parallel"]`` (minimum depth with independent work done in
parallel) and ``meta["steps_sequential"]`` (minimum number of one-at-a-time
steps), both None where undefined. ``meta["min_steps"]`` is kept as an alias
equal to ``depth_parallel``. Neither is ever a halting target.

| task        | depth_parallel (= min_steps) | steps_sequential           |
|-------------|------------------------------|----------------------------|
| evaluate    | formula depth                | number of connectives      |
| validity    | 1 for valid, None for invalid| same as depth_parallel     |
| chain       | k for valid, None for broken | same as depth_parallel     |
| sat         | None (see meta["n_models"])  | None                       |
| fixedpoint  | Kripke stages (<= n_vars)    | None                       |
| compose     | ceil(log2 k) + 1 (R0: 1)     | k, on valid and invalid    |
| entail      | proof DAG depth (None unproved) | minimal proof length (None) |
| bind        | binding_depth                | binding_depth              |

``evaluate`` is negation-paired (every formula comes with its negation, exactly 50% true; see
``evaluate_records``); ``evaluate_pos`` is not.

``evaluate_pos``, ``entail_pos`` (negation-free fragments) and ``bind_light``
(the bag-of-tokens control) are registered as their own generators; ``entail``
and ``bind`` live in ``entail.py`` and ``bind.py``.

Conventions shared by every generator:

* **No duplicate ``input`` within one call** (``evaluate`` by construction: each
  formula is enumerated once). Paired tasks (``validity``, ``chain`` and its
  families, ``compose``) skip a whole pair when either member duplicates an earlier
  input, so pairs stay intact and valid/invalid stay exactly balanced; unpaired
  tasks (``sat``, ``fixedpoint``, ``entail``, ``bind``, ``bind_light``) skip or
  redraw the item. A cell that cannot reach its requested size emits what exists
  and issues a :class:`dedup.ShortfallWarning`; nothing loops forever.
* **Ids are ``<task>-s<seed>-<index>``** (``validity-<mode>-s<seed>-...``,
  ``chain-<family>-s<seed>-...``, ``compose-<rung>-s<seed>-...``) and every
  ``pair_id`` carries the seed, so corpora of different seeds can be concatenated
  without clashes.
* ``style="ascii"`` (``evaluate``, ``validity``, ``chain``, ``sat``, ``fixedpoint``,
  ``entail``) swaps the connectives for ``~ & | ->`` and the turnstile for ``|-``;
  ``compose``, ``bind`` and ``bind_light`` have no ascii style.
"""

from __future__ import annotations

import functools
import itertools
import random
from collections import Counter
from typing import Iterator, Sequence

from ..logic.composition import MAX_TOKENS, POSITIVE_MARKER, RUNGS, composition_chain, fill_target, max_distractors_for, render_instance
from ..logic.fixedpoint import BooleanSystem, random_system
from ..logic.formula import (
    DEFAULT_ATOMS,
    Formula,
    Not,
    assignments,
    atoms_of,
    depth,
    enumerate_formulas,
    models,
    negations,
    random_formula,
    render,
    size,
    tokens,
    top_connective,
)
from ..logic.inference import (
    RULES,
    Instance,
    atomic_substitutions,
    chain,
    flip_chain,
    minimal_pair,
    random_substitution,
)
from ..logic.kripke import kleene_eval, kripke_class, least_fixed_point
from ..logic.walsh import fourier_degree, spectral_entropy, walsh_transform
from .bind import add_slot_only, bind_records
from .dedup import STALL_LIMIT, Seen, warn_shortfall
from .entail import entail_records
from .good import good_records
from .style import TURNSTILE, turnstile  # noqa: F401  (TURNSTILE re-exported)

SEP = ";"
TASKS = ("evaluate", "evaluate_pos", "validity", "chain", "sat", "fixedpoint", "compose", "entail", "entail_pos",
         "bind", "bind_light", "good")
POS_OPS: tuple[str, ...] = ("and", "or", "imp")


def _bit(b: bool) -> str:
    return "1" if b else "0"


def _assignment_tokens(a: dict[str, bool]) -> list[str]:
    toks: list[str] = []
    for name in sorted(a):
        toks += [name, "=", _bit(a[name])]
    return toks


# ------------------------------------------------------------------ evaluate


EVALUATE_ATOMS: tuple[str, ...] = ("p", "q", "r", "s", "t")
EVALUATE_OPS: tuple[str, ...] = ("not", "and", "or", "imp")
MAX_EXHAUSTIVE_RECORDS = 2_000_000


def evaluate_formula_count(n_atoms: int, max_depth: int, ops: Sequence[str] = EVALUATE_OPS) -> int:
    """Number of formulas of depth <= ``max_depth`` that ``enumerate_formulas`` would build, without building them.

    A binary formula of depth d has at least one child of depth exactly d-1,
    so level d has ``len(level d-1)`` negations plus, per binary connective,
    ``upto(d-1)^2 - upto(d-2)^2`` pairs. 5 atoms, depth 2, all connectives: 21,765.
    This is the *base* set. ``evaluate`` (with ``"not"`` in ``ops``) is built on it
    by negation pairing: see :func:`evaluate_pair_count`.
    """
    return sum(_evaluate_level_sizes(n_atoms, max_depth, ops))


def _evaluate_level_sizes(n_atoms: int, max_depth: int, ops: Sequence[str]) -> list[int]:
    """Number of formulas at each exact depth 0..max_depth."""
    n_bin = len([o for o in ops if o != "not"])
    has_not = "not" in ops
    sizes = [n_atoms]
    upto, below = n_atoms, 0  # size of depth <= d-1, of depth <= d-2
    for _ in range(max_depth):
        new = (sizes[-1] if has_not else 0) + n_bin * (upto * upto - below * below)
        sizes.append(new)
        upto, below = upto + new, upto
    return sizes


def evaluate_pair_count(n_atoms: int, max_depth: int, ops: Sequence[str] = EVALUATE_OPS) -> int:
    """Number of negation pairs ``evaluate_records`` emits for an exhaustive ``max_depth`` (before the
    ``max_tokens`` filter and with ``balance_cells=False``; balancing drops pair-assignments, and a pair
    whose every assignment is dropped is not emitted): the base formulas with an even number of leading
    negations.

    Formulas with exactly j leading negations over a core (non-negation) formula of depth e sit at depth
    e + j, and there are ``K(e)`` cores of depth e (``K(0)`` = atoms, ``K(e)`` = level e minus level e-1
    when ``"not"`` is in ``ops``), so the odd-j formulas number ``sum_d sum_{j odd <= d} K(d - j)``; each is
    the negation of an even-j base formula already in the set, and ``pairs = base - odd``.
    5 atoms, depth 2: 21,765 - 80 = 21,685 pairs = 43,370 formulas = 1,387,840 records.
    Requires ``"not"`` in ``ops`` (``evaluate_pos`` is unpaired).
    """
    if "not" not in ops:
        raise ValueError("pairing by negation needs 'not' in ops; evaluate_pos is unpaired")
    levels = _evaluate_level_sizes(n_atoms, max_depth, ops)
    cores = [levels[0]] + [levels[d] - levels[d - 1] for d in range(1, len(levels))]
    odd = sum(cores[d - j] for d in range(1, max_depth + 1) for j in range(1, d + 1, 2))
    return sum(levels) - odd


def evaluate_record_count(n_atoms: int, max_depth: int, ops: Sequence[str] = EVALUATE_OPS) -> int:
    """Upper bound on the records of an exhaustive ``evaluate_records(max_depth)`` (before ``max_tokens``,
    exact with ``balance_cells=False``): ``2 * pairs * 2^n`` with ``"not"`` in ``ops``, ``formulas * 2^n`` for
    the unpaired ``evaluate_pos``. 5 atoms, depth 2: 1,387,840 for ``evaluate`` (about 46% survive balancing)."""
    n_assign = 1 << n_atoms
    if "not" in ops:
        return 2 * evaluate_pair_count(n_atoms, max_depth, ops) * n_assign
    return evaluate_formula_count(n_atoms, max_depth, ops) * n_assign


def _evaluate_task_name(ops: Sequence[str]) -> str:
    return "evaluate" if "not" in ops else "evaluate_pos"


def _leading_negations(f: Formula) -> int:
    k = 0
    while isinstance(f, Not):
        f, k = f.arg, k + 1
    return k


def evaluate_records(max_depth: int | None = 2, atoms: Sequence[str] = EVALUATE_ATOMS, style: str = "symbolic",
                     sample_depths: Sequence[int] = (), n_per_sampled_depth: int = 0,
                     ops: Sequence[str] = EVALUATE_OPS, max_tokens: int = 64, shuffle_labels: bool = False,
                     balance_cells: bool = True, seed: int = 0) -> Iterator[dict]:
    """Truth evaluation of a formula under an assignment (task ``evaluate``).

    Input: ``<formula> ; p = b q = b ...`` with every atom listed in sorted order.
    Exhaustive over all formulas up to ``max_depth`` (``None``: none) and all
    ``2^len(atoms)`` assignments; ``sample_depths`` adds ``n_per_sampled_depth``
    sampled formulas at each of the given (greater) depths, redrawn until they
    are distinct from every earlier formula and the whole input fits in
    ``max_tokens``. Exhaustive enumeration is bounded: a request that would
    exceed ``MAX_EXHAUSTIVE_RECORDS`` (2M; ``evaluate`` at depth 2 and 5 atoms is
    1,387,840; depth 3 is ~36M) raises ``ValueError`` before anything is built; use
    ``sample_depths`` for deeper formulas.

    **Negation pairing (``evaluate``; owner decision D1).** Every formula f is paired with
    its negation, so the corpus is the closure of the base set (the enumerated and
    sampled formulas) under one negation, with no formula twice, and is exactly 50%
    true: on each of the ``2^n`` assignments exactly one member of a pair is true.
    Because f and not-f share every formula-level surface feature, the label is
    independent of all of them by construction. Canonical rule: write a formula as
    ``(not)^k g`` with ``g`` not starting with a negation. The *positive* member of
    a pair has even ``k``, its partner is ``not`` applied once more (odd ``k``); a
    base formula with odd ``k`` is the negative member of the pair whose positive
    member is itself with one negation stripped (so ``a, not a`` and ``not not a,
    not not not a`` are the pairs over the core ``a``; no formula is in two pairs).
    The pair is emitted positive member first, then negative, each as its own
    ``2^n`` records; a pair is dropped whole when either member exceeds
    ``max_tokens`` (the negative member is longer: a leading negation, plus a
    bracket pair when the positive member is a binary at the top level).
    Sampled depths draw positive members at the requested depth (draws with an odd
    number of leading negations are rejected, so the sampled depth is the
    positive member's depth) and add their negations. Exhaustive depth <= d
    therefore also contains depth d+1 negative members, whose ``pair_depth`` is d.

    ``evaluate_pos`` (``ops`` without ``"not"``) cannot be paired by negation (the
    negation of a negation-free formula is not negation-free) and stays unpaired:
    each formula once, no pair meta, labels about 65% true before cell balancing.

    **Cell balance (``balance_cells``, default on; owner decision D5).** Negation pairing
    leaves an assignment-dependent signal: random formulas over ∧ ∨ → are close to
    monotone, so the number of true atoms (the count of ``1`` tokens) crossed with the
    number of ``¬`` tokens predicts the label (cell-majority 0.622 on the paired corpus),
    and order-free baselines read it from token counts (kNN on bags 0.737 on the
    formula-held-out split). The corpus is therefore balanced within every *order-free
    signature cell*: the multiset of input tokens, which is the formula's token multiset
    plus the number of true atoms (the assignment tokens name every atom once, so only the
    ``1``/``0`` counts vary). For ``evaluate`` the unit kept or dropped is a pair-assignment
    ``(f, a), (¬f, a)`` and the cell is the pair of both members' multisets; within a cell,
    equal numbers of pair-assignments with a true and with a false positive member are
    kept (the surplus is dropped by a seeded draw), which balances every positive-member
    cell and every negative-member cell exactly, since each is a disjoint union of such
    pair cells. For ``evaluate_pos`` the unit is a record and the cell its own multiset.
    Every cell is then exactly 50% true, so no function of the bag of tokens carries label
    information, and the corpus as a whole is exactly 50% true (``evaluate_pos`` too). The
    cost at 5 atoms, depth ≤ 2 plus 2,000 sampled formulas at depths 3 and 4: 46% of
    pair-assignments survive (depth 2: 47%, depth 3: 43%, depth 4: 37%); the all-true
    assignment nearly vanishes (6%; 0% for ``evaluate_pos``, whose formulas are all true
    there), and a formula no longer carries all ``2^n`` assignments. Balancing runs as a
    first pass over the same deterministic enumeration (about the generation time again);
    ``balance_cells=False`` emits the full paired enumeration. ``meta.function_key`` still
    describes the whole truth table.

    ``ops`` without ``"not"`` is the negation-free fragment and yields
    ``task="evaluate_pos"`` (record ids use that name).

    Every formula's Walsh spectrum is computed once (bitmask order, +-1
    convention, true -> +1; see ``logic/walsh.py``) and shared by its
    ``2^n`` records (the same list object: copy before mutating); the negative
    member's spectrum is the positive member's, negated. Meta adds
    ``walsh_spectrum`` (``2^n`` floats), ``fourier_degree``,
    ``spectral_entropy``, ``n_atoms_used`` (atoms in the formula),
    ``formula`` (rendered), ``label_shuffled`` and ``function_key``: the truth
    table of the labels served, as a ``2^n``-character 0/1 string in
    assignment-index order, i.e. character ``m`` is the label at the assignment
    whose bit ``i`` is the value of ``atoms[i]`` (the ``walsh.character_index``
    bit order; ``"".join(r["target"] ...)`` over a formula's records sorted by
    that mask). Two formulas computing the same Boolean function share a key.
    Paired records also carry ``pair_id`` (``evaluate-s<seed>-p<index>``, shared
    by the ``2 * 2^n`` records of a pair), ``pair_depth`` (depth of the positive
    member: the depth for depth splits and stratification, while ``depth``,
    ``size``, ``negations``, ``top``, ``depth_parallel`` and ``min_steps`` stay
    the record's own), ``pair_role`` (``"pos"`` or ``"neg"``) and
    ``function_pair_key`` (the smaller of ``function_key`` and its complement,
    the grouping field for ``splits.function_split``).

    ``shuffle_labels`` is the EXP-1 section 6 control: each positive member's ``2^n``
    labels are permuted among its assignments by a permutation seeded from
    ``(seed, formula)``, giving a deterministic random Boolean function with
    the same number of true values; the negative member serves the complement,
    so the pairing and the 50% balance survive the control. The Walsh meta then
    describes the labels actually served, not the formula (so ``fourier_degree`` can
    exceed ``n_atoms_used``); ``formula``, ``depth``, ``size``, ``top`` and
    ``negations`` still describe the formula.
    """
    atoms = tuple(atoms)
    ops = tuple(ops)
    if unknown := set(ops) - set(EVALUATE_OPS):
        raise ValueError(f"unknown ops {sorted(unknown)}; expected a subset of {EVALUATE_OPS}")
    n = len(atoms)
    n_assign = 1 << n
    task = _evaluate_task_name(ops)
    paired = "not" in ops
    if max_depth is not None:
        n_records = evaluate_record_count(n, max_depth, ops)
        if n_records > MAX_EXHAUSTIVE_RECORDS:
            raise ValueError(
                f"exhaustive evaluate at max_depth={max_depth} with {n} atoms is {n_records:,} records "
                f"(limit {MAX_EXHAUSTIVE_RECORDS:,}); enumerate at most depth 2 "
                f"and reach deeper formulas through sample_depths / n_per_sampled_depth")

    # bitmask order (bit i <-> atoms[i]) for the spectrum; record order is the sorted-atom product order
    by_mask = [{atoms[i]: bool((m >> i) & 1) for i in range(n)} for m in range(n_assign)]
    record_order = [(sum(1 << i for i, a in enumerate(atoms) if asg[a]), _assignment_tokens(asg))
                    for asg in assignments(atoms)]
    subsets = [frozenset(atoms[i] for i in range(n) if (m >> i) & 1) for m in range(n_assign)]
    fixed_tokens = 1 + 3 * n  # separator plus "name = bit" per atom

    def fits(f: Formula) -> bool:
        return len(tokens(f, style)) + fixed_tokens <= max_tokens

    def units(rng: random.Random) -> Iterator[Formula]:
        """Pair-positive formulas (``paired``) or plain formulas, each unit once, every member within ``max_tokens``.
        Deterministic given ``rng``'s state, so the balancing pass and the emitting pass see the same sequence."""
        seen: set[str] = set()

        def admit(f: Formula) -> bool:
            members = [f, Not(f)] if paired else [f]
            keys = [render(m, style) for m in members]
            if any(k in seen for k in keys) or not all(fits(m) for m in members):
                return False
            seen.update(keys)
            return True

        if max_depth is not None:
            for f in enumerate_formulas(atoms, max_depth, ops):
                if paired and _leading_negations(f) % 2:
                    f = f.arg  # the negative member of a pair: its positive member is the unit
                if admit(f):
                    yield f
        for d in sample_depths:
            kept, attempts = 0, 0
            while kept < n_per_sampled_depth:
                attempts += 1
                if attempts > 1000 * n_per_sampled_depth:
                    raise RuntimeError(f"could not draw {n_per_sampled_depth} distinct depth-{d} formulas "
                                       f"within {max_tokens} tokens over {n} atoms")
                f = random_formula(rng, atoms, d, ops)
                if paired and _leading_negations(f) % 2:
                    continue  # sampled depth is the positive member's depth
                if admit(f):
                    kept += 1
                    yield f

    def label_values(f: Formula, key: str) -> list[float]:
        """+1/-1 per assignment index (bitmask order), after the ``shuffle_labels`` permutation."""
        values = [1.0 if f.evaluate(by_mask[m]) else -1.0 for m in range(n_assign)]
        if shuffle_labels:
            perm = list(range(n_assign))
            random.Random(f"evaluate-shuffle-{seed}-{key}").shuffle(perm)
            values = [values[perm[m]] for m in range(n_assign)]
        return values

    def multiset(f: Formula) -> tuple:
        return tuple(sorted(Counter(render(f, style).split()).items()))

    keep: set[tuple[int, int]] | None = None
    if balance_cells:
        # pass 1 (D5): cell = (positive member's token multiset, negative member's when paired, number of true
        # atoms); keep equal numbers of true- and false-labelled units per cell, the surplus dropped by a seeded draw
        cells: dict[tuple, tuple[list[tuple[int, int]], list[tuple[int, int]]]] = {}
        for u, f in enumerate(units(random.Random(seed))):
            values = label_values(f, render(f, style))
            cell_f = (multiset(f), multiset(Not(f))) if paired else (multiset(f),)
            for m in range(n_assign):
                lists = cells.setdefault((*cell_f, m.bit_count()), ([], []))
                lists[values[m] > 0].append((u, m))
        balance_rng = random.Random(f"evaluate-balance-{seed}")
        keep = set()
        for falses, trues in cells.values():
            k = min(len(falses), len(trues))
            for lst in (falses, trues):
                balance_rng.shuffle(lst)
                keep.update(lst[:k])

    i = 0
    pair_index = 0
    for u, f in enumerate(units(random.Random(seed))):
        masks = [m for m in range(n_assign) if keep is None or (u, m) in keep]
        if not masks:
            continue
        key = render(f, style)
        values = label_values(f, key)
        coeffs = walsh_transform(values)
        spec = dict(zip(subsets, coeffs))
        degree, entropy = fourier_degree(spec), spectral_entropy(spec)
        members = [("pos", f, values, coeffs)]
        if paired:  # the negation's labels are the complement; its spectrum is the negated one (+0.0 turns -0.0 into 0.0)
            members.append(("neg", Not(f), [-v for v in values], [-c + 0.0 for c in coeffs]))
        for role, g, vals, cf in members:
            gkey = key if role == "pos" else render(g, style)
            fkey = "".join(_bit(v > 0) for v in vals)
            shared = {
                "walsh_spectrum": cf,
                "fourier_degree": degree,
                "spectral_entropy": entropy,
                "n_atoms_used": len(atoms_of(g)),
                "formula": gkey,
                "label_shuffled": shuffle_labels,
                "function_key": fkey,
                "min_steps": depth(g),
                "depth_parallel": depth(g),
                "steps_sequential": size(g),
                "depth": depth(g),
                "size": size(g),
                "negations": negations(g),
                "top": top_connective(g),
            }
            if paired:
                complement = "".join("1" if c == "0" else "0" for c in fkey)
                shared.update({
                    "pair_id": f"{task}-s{seed}-p{pair_index:06d}",
                    "pair_depth": depth(f),
                    "pair_role": role,
                    "function_pair_key": min(fkey, complement),
                })
            prefix = gkey.split()
            for mask, a_tokens in record_order:
                if keep is not None and (u, mask) not in keep:
                    continue
                yield {
                    "id": f"{task}-s{seed}-{i:07d}",
                    "task": task,
                    "input": " ".join([*prefix, SEP, *a_tokens]),
                    "target": _bit(vals[mask] > 0),
                    "meta": dict(shared),
                }
                i += 1
        pair_index += 1


def evaluate_pos_records(ops: Sequence[str] = POS_OPS, **kwargs) -> Iterator[dict]:
    """``evaluate`` over the negation-free fragment (task ``evaluate_pos``): ``ops`` defaults to
    ``("and", "or", "imp")`` and may not contain ``"not"``; every other argument is
    :func:`evaluate_records`'s.

    **Unpaired**: the negation of a negation-free formula is not negation-free, so the
    negation pairing of ``evaluate`` does not apply. Each formula appears once, with no
    ``pair_*`` meta, and labels stay about 65% true."""
    if "not" in ops:
        raise ValueError("evaluate_pos is the negation-free fragment: ops may not contain 'not'")
    return evaluate_records(ops=ops, **kwargs)


# ------------------------------------------------------------------ validity


def _instance_input(inst: Instance, style: str) -> str:
    toks: list[str] = []
    for j, p in enumerate(inst.premises):
        if j:
            toks.append(",")
        toks += render(p, style).split()
    toks += [turnstile(style), *render(inst.conclusion, style).split()]
    return " ".join(toks)


def _instance_record(inst: Instance, task: str, rid: str, style: str, **extra_meta) -> dict:
    return {
        "id": rid,
        "task": task,
        "input": _instance_input(inst, style),
        "target": "valid" if inst.valid else "invalid",
        "meta": {
            "min_steps": inst.proof_depth,
            "depth_parallel": inst.proof_depth,
            "steps_sequential": inst.proof_depth,
            "rule": inst.rule,
            "form": inst.form,
            "template_valid": inst.template_valid,
            "uses_negation": inst.uses_negation,
            "n_negations": inst.n_negations,
            "pair_id": inst.pair_id,
            "counterexample": inst.counterexample,
            **inst.extra,
            **extra_meta,
        },
    }


def validity_records(mode: str = "atomic", n_per_rule: int = 200, max_sub_depth: int = 1,
                     atoms: Sequence[str] = DEFAULT_ATOMS, style: str = "symbolic",
                     drop_degenerate: bool = True, seed: int = 0) -> Iterator[dict]:
    """Valid rule instances paired with their surface-matched fallacies.

    ``mode="atomic"``: every injective atom substitution for every rule
    (exhaustive). ``mode="sampled"``: ``n_per_rule`` random substitutions with
    sub-formulas up to ``max_sub_depth``.

    Labels are semantic. With sampled sub-formulas some shadows turn out
    valid (about 14% at sub-depth 2, e.g. when A and B coincide);
    ``drop_degenerate`` keeps only pairs where the rule form is valid and the
    shadow invalid, so every pair is a true minimal pair.

    ``meta["sub_shape"]`` (top connective of each metavariable's
    substitution) supports compound splits over (rule, shape).

    ``meta["slot_only"]`` is set by ``bind.add_slot_only`` (strict): True iff
    the pair's two members carry the same token multiset (EXP-3 section 3 (i)).
    Pair ids encode the call's mode, atoms, ``max_sub_depth`` and ``seed``
    (``validity-<mode>-<atoms>-d<max_sub_depth>-s<seed>-<rule>-<n>``), so the
    output of calls that differ in any of those can be concatenated safely;
    two calls with identical arguments reuse ids, as they reuse records. Record
    ids are ``validity-<mode>-s<seed>-<idx>``. The records are built eagerly,
    because the flag needs both members of a pair.

    No two records of one call share an ``input``: a pair is skipped whole when
    either member's input duplicates an earlier record's (or its partner's), so
    pairs stay intact. In ``sampled`` mode a rule that cannot reach
    ``n_per_rule`` pairs from its ``50 * n_per_rule`` candidate substitutions
    emits what it has and issues a :class:`dedup.ShortfallWarning`. ``style="ascii"``
    renders the turnstile as ``|-``.
    """
    if mode not in ("atomic", "sampled"):
        raise ValueError(f"unknown mode {mode!r}")
    tag = f"validity-{mode}-{''.join(atoms)}-d{max_sub_depth}-s{seed}"
    return iter(add_slot_only(_validity_raw(mode, n_per_rule, max_sub_depth, atoms, style, drop_degenerate,
                                            seed, tag)))


def _validity_raw(mode: str, n_per_rule: int, max_sub_depth: int, atoms: Sequence[str], style: str,
                  drop_degenerate: bool, seed: int, tag: str) -> Iterator[dict]:
    rng = random.Random(seed)
    seen = Seen()
    idx = 0
    for rule in RULES:
        if mode == "atomic":
            candidates: Iterator = iter(atomic_substitutions(rule, atoms))
            target = None
        else:
            candidates = (random_substitution(rule, rng, atoms, max_sub_depth) for _ in range(50 * n_per_rule))
            target = n_per_rule
        kept = 0
        for sub in candidates:
            if target is not None and kept >= target:
                break
            pair_id = f"{tag}-{rule.name}-{kept:05d}"
            pair = minimal_pair(rule, sub, pair_id, rng)
            if drop_degenerate and (not pair[0].valid or pair[1].valid):
                continue
            if not seen.admit(_instance_input(inst, style) for inst in pair):
                continue
            shape = [top_connective(sub[m]) for m in rule.metavars]
            sub_depth = max(depth(sub[m]) for m in rule.metavars)
            for inst in pair:
                yield _instance_record(inst, "validity", f"validity-{mode}-s{seed}-{idx:07d}", style,
                                       sub_shape=shape, sub_depth=sub_depth)
                idx += 1
            kept += 1
        if target is not None and kept < target:
            warn_shortfall(f"validity {mode} rule={rule.name}", target, kept)


# --------------------------------------------------------------------- chain


def chain_records(ks: Sequence[int] = (1, 2, 3, 4, 5, 6), kinds: Sequence[str] = ("mp", "mt"),
                  per_cell: int = 20, max_distractors: int = 2, style: str = "symbolic",
                  seed: int = 0, families: Sequence[str] = (),
                  family_ks: Sequence[int] = tuple(range(1, 9)),
                  family_pairs: int = 40) -> Iterator[dict]:
    """k-link chains, valid and broken, MP (negation-free) and MT (negation-heavy).

    Each cell (k, kind) holds ``per_cell`` valid/broken minimal pairs with
    matched distractor counts and premise order shuffled.

    ``families`` (default none, so the output above is unchanged) appends:

    * ``"contra_m"``: m of k links written contraposed, m in {0, ceil(k/2), k}.
      Labels equal the uncontraposed chain's; negation count is exactly 2m.
      The pair is valid / one-link-reversed. ``meta["m"]``, ``meta["contra"]``.
    * ``"flip"``: random polarity flips per link and a random start polarity
      (EXP-2 Z2). The pair is valid / opposite-polarity conclusion over the
      same premises. ``meta["flips"]`` is the per-link list (e.g. ``[1, 0, 1]``,
      as in EXP-2 §3.2), ``meta["n_flips"]`` its sum; ``meta["flip_pattern"]``
      repeats the list. Every link is a map on both states (two
      implications, exactly two ``¬`` whatever the flip), so no premise
      states the final polarity and the negation count carries no label
      information without any balancing. Every flip record has
      1..``max_distractors`` random-polarity distractors (so
      ``max_distractors >= 1`` is required).

    No two records of one call share an ``input``: a pair is skipped whole when
    either member duplicates an earlier input, so pairs stay intact and the
    valid/broken balance stays exact. A cell that cannot reach its requested
    number of pairs (a small item space; ``dedup.STALL_LIMIT`` consecutive
    rejected draws) emits what it has and issues a :class:`dedup.ShortfallWarning`.
    Record ids are ``chain-s<seed>-<idx>`` (legacy mp / mt) or
    ``chain-<family>-s<seed>-<idx>``; pair ids carry the seed too.

    Each (k in ``family_ks``, family, m) cell holds ``family_pairs`` pairs;
    ``meta["family"]`` and ``meta["k"]`` are set (``meta["family"]`` is also
    the kind, ``"mp"`` or ``"mt"``, on the legacy records), depth_parallel =
    steps_sequential = k for the valid member and None for the other. Pass
    ``ks=()`` to emit only the new families.
    """
    unknown = set(families) - {"contra_m", "flip"}
    if unknown:
        raise ValueError(f"unknown chain families {sorted(unknown)}")
    if "flip" in families and max_distractors < 1:
        raise ValueError("the flip family needs max_distractors >= 1")
    rng = random.Random(seed)
    seen = Seen()
    idx = 0

    def pair_records(insts: list[Instance], tag: str, family: str) -> list[dict] | None:
        """Both members as records, or None when either input duplicates an earlier one."""
        if not seen.admit(_instance_input(inst, style) for inst in insts):
            return None
        return [_instance_record(inst, "chain", f"chain-{tag}s{seed}-{idx + j:07d}", style, family=family)
                for j, inst in enumerate(insts)]

    for k in ks:
        for kind in kinds:
            made = stall = 0
            while made < per_cell:
                if stall >= STALL_LIMIT:
                    warn_shortfall(f"chain {kind} k={k}", per_cell, made)
                    break
                d = rng.randint(0, max_distractors)
                pair_id = f"chain-s{seed}-{kind}-{k}-{made:04d}"
                broken = rng.randrange(k)
                order_seed = rng.random()  # same premise order for both members of the pair
                insts = [chain(k, kind, broken_at=b, distractors=d, rng=random.Random(order_seed), pair_id=pair_id)
                         for b in (None, broken)]
                recs = pair_records(insts, "", kind)
                if recs is None:
                    stall += 1
                    continue
                stall = 0
                made += 1
                idx += 2
                yield from recs
    # new families draw from their own streams: the legacy records above never depend on them
    frng = random.Random(f"chain-families-{seed}")
    for family in families:
        if family == "flip":
            idx = yield from _flip_records(idx, family_ks, family_pairs, max_distractors, style, seed, seen)
            continue
        for k in family_ks:
            for m in dict.fromkeys((0, -(-k // 2), k)):
                made = stall = 0
                while made < family_pairs:
                    if stall >= STALL_LIMIT:
                        warn_shortfall(f"chain {family} m={m} k={k}", family_pairs, made)
                        break
                    d = frng.randint(0, max_distractors)
                    order_seed = frng.random()  # same premise order for both members
                    pair_id = f"chain-s{seed}-{family}{m}-{k}-{made:04d}"
                    contra = tuple(sorted(frng.sample(range(k), m)))
                    broken = frng.randrange(k)
                    insts = [chain(k, "contra", broken_at=b, distractors=d, contra=contra,
                                   rng=random.Random(order_seed), pair_id=pair_id) for b in (None, broken)]
                    recs = pair_records(insts, f"{family}-", family)
                    if recs is None:
                        stall += 1
                        continue
                    stall = 0
                    made += 1
                    idx += 2
                    yield from recs


def _flip_records(idx: int, ks: Sequence[int], pairs: int, max_distractors: int, style: str,
                  seed: int, seen: Seen):
    """The ``flip`` family. Ids continue from ``idx``; own rng stream; returns the next ``idx``.

    No label balancing is needed: each link has two implications with
    exactly two ``¬`` whatever its flip, so the premises' negation count is
    ``[start negated] + 2k + distractor negations``, and the label is the
    conclusion polarity against ``start xor flip parity`` (flips uniform and
    independent of start), which makes the count and its parity independent
    of the label. Tested by the MI tests in ``tests/test_tasks.py``.
    """
    rng = random.Random(f"chain-flip-{seed}")
    for k in ks:
        made = stall = 0
        while made < pairs:
            if stall >= STALL_LIMIT:
                warn_shortfall(f"chain flip k={k}", pairs, made)
                break
            d = rng.randint(1, max_distractors)
            order_seed = rng.random()  # same premise order for both members
            flips = [rng.random() < 0.5 for _ in range(k)]
            start = rng.random() < 0.5
            pair_id = f"chain-s{seed}-flip-{k}-{made:04d}"
            insts = [flip_chain(k, flips, start, wrong=w, distractors=d, rng=random.Random(order_seed),
                                pair_id=pair_id) for w in (False, True)]
            if not seen.admit(_instance_input(inst, style) for inst in insts):
                stall += 1
                continue
            stall = 0
            made += 1
            for inst in insts:
                yield _instance_record(inst, "chain", f"chain-flip-s{seed}-{idx:07d}", style, family="flip")
                idx += 1
    return idx


# ----------------------------------------------------------------------- sat


def sat_records(n: int = 2000, set_size: Sequence[int] = (2, 3, 4), max_depth: int = 2,
                atoms: Sequence[str] = DEFAULT_ATOMS, style: str = "symbolic", balance: bool = True,
                seed: int = 0) -> Iterator[dict]:
    """Is a set of formulas jointly satisfiable? Balanced sat/unsat by rejection.

    Inputs are distinct within a call (a duplicate draw is skipped). If ``200 * n``
    draws do not yield ``n`` balanced distinct records, the records found are
    emitted and a :class:`dedup.ShortfallWarning` is issued. Ids are ``sat-s<seed>-<idx>``.
    """
    rng = random.Random(seed)
    want = {"sat": n // 2, "unsat": n - n // 2} if balance else None
    got: Counter = Counter()
    seen = Seen()
    idx = 0
    attempts = 0
    while sum(got.values()) < n:
        attempts += 1
        if attempts > 200 * n:
            warn_shortfall("sat", n, sum(got.values()), unit="records")
            break
        m = rng.choice(list(set_size))
        fs = [random_formula(rng, atoms, rng.randint(0, max_depth)) for _ in range(m)]
        ms = models(fs, atoms)
        label = "sat" if ms else "unsat"
        if want is not None and got[label] >= want[label]:
            continue
        toks: list[str] = []
        for j, f in enumerate(fs):
            if j:
                toks.append(",")
            toks += render(f, style).split()
        if not seen.admit([" ".join(toks)]):
            continue
        got[label] += 1
        yield {
            "id": f"sat-s{seed}-{idx:07d}",
            "task": "sat",
            "input": " ".join(toks),
            "target": label,
            "meta": {
                "min_steps": None,
                "depth_parallel": None,
                "steps_sequential": None,
                "n_models": len(ms),
                "set_size": m,
                "max_depth": max(depth(f) for f in fs),
                "negations": sum(negations(f) for f in fs),
                "witness": ms[0] if ms else None,
            },
        }
        idx += 1


# ---------------------------------------------------------------- fixedpoint

CANONICAL_SYSTEMS = {
    "liar": "x = ¬ x",
    "truth_teller": "x = x",
    "liar_pair": "x = ¬ y ; y = x",
    "mutual_denial": "x = ¬ y ; y = ¬ x",
}


def parse_system(text: str) -> BooleanSystem:
    from ..logic.formula import parse

    eqs = {}
    for part in text.split(";"):
        name, rhs = part.split("=", 1)
        eqs[name.strip()] = parse(rhs)
    return BooleanSystem.from_mapping(eqs)


_GROUND_SYMBOL = {True: "T", False: "F", None: "⊥"}
FIXEDPOINT_CLASSES = ("determined", "underdetermined", "paradoxical", "unique_ungrounded")


_KLEENE_VALUES = (True, False, None)
_KLEENE_CHAR = {True: "T", False: "F", None: "⊥"}


@functools.lru_cache(maxsize=None)
def _equation_column(eq: Formula, variables: tuple[str, ...]) -> tuple:
    """``eq`` under every strong-Kleene valuation of ``variables`` (cached: formulas repeat across systems)."""
    return tuple(kleene_eval(eq, dict(zip(variables, v)))
                 for v in itertools.product(_KLEENE_VALUES, repeat=len(variables)))


def system_equiv_key(sys_: BooleanSystem) -> str:
    """Canonical key of a system's strong-Kleene transition table up to variable renaming.

    The table maps each of the ``3^n`` valuations over {T, F, ⊥} to its
    successor under the system's operator. Renaming variables by a permutation
    ``sigma`` relabels both the valuations and the successor positions; the key
    is the lexicographically smallest encoding over all ``n!`` permutations
    (``n`` is part of the key). Syntactically different systems with the same
    table (``x = x`` and ``x = ( x ∧ x )``) share a key. Everything the Kripke
    label depends on (the least fixed point and the classical fixed points) is a
    function of this table, so records sharing a key share the label.
    """
    n = len(sys_.variables)
    cols = [_equation_column(eq, sys_.variables) for eq in sys_.equations]
    rows = ["".join(_KLEENE_CHAR[col[j]] for col in cols) for j in range(3 ** n)]  # successor of valuation j
    best = None
    for src, inv in _relabelings(n):
        # row j of the relabelled table: successor of the source valuation, positions permuted
        enc = "".join("".join([rows[src[j]][k] for k in inv]) for j in range(3 ** n))
        if best is None or enc < best:
            best = enc
    return f"n{n}:{best}"


@functools.lru_cache(maxsize=None)
def _relabelings(n: int) -> tuple:
    """For each variable permutation ``sigma``: (source valuation index per valuation, inverse permutation)."""
    vals = list(itertools.product(_KLEENE_VALUES, repeat=n))
    index = {v: j for j, v in enumerate(vals)}
    out = []
    for sigma in itertools.permutations(range(n)):
        # relabel variable i as sigma[i]: u'[sigma[i]] = u[i], F'(u')[sigma[i]] = F(u)[i]
        src = tuple(index[tuple(u2[sigma[i]] for i in range(n))] for u2 in vals)
        inv = [0] * n
        for i in range(n):
            inv[sigma[i]] = i
        out.append((src, tuple(inv)))
    return tuple(out)


def _split_evenly(total: int, parts: int) -> list[int]:
    return [total // parts + (1 if i < total % parts else 0) for i in range(parts)]


def _fixedpoint_record(sys_: BooleanSystem, label: str, rid: str, style: str, name: str | None = None,
                       task: str = "fixedpoint") -> dict:
    fps = sys_.fixed_points()
    traj = sys_.trajectory()
    trajs = sys_.all_trajectories()
    values, stages = least_fixed_point(sys_)
    return {
        "id": rid,
        "task": task,
        "input": sys_.render(style),
        "target": label,
        "meta": {
            "min_steps": stages,
            "depth_parallel": stages,
            "steps_sequential": None,
            "kripke_stages": stages,
            "grounded": [_GROUND_SYMBOL[v] for v in values],
            "n_classical_fixed_points": len(fps),
            "n_fixed_points": len(fps),
            "fixed_points": [list(fp) for fp in fps],
            "n_vars": len(sys_.variables),
            "trajectory": {"transient": traj["transient"], "cycle_length": traj["cycle_length"]},
            "oscillating_starts": sum(t["cycle_length"] > 1 for t in trajs),
            "max_depth": max(depth(e) for e in sys_.equations),
            "canonical": name,
            "equiv_key": system_equiv_key(sys_),
        },
    }


def _fp_subformulas(f: Formula) -> Iterator[Formula]:
    from ..logic.formula import Binary, Not

    yield f
    if isinstance(f, Not):
        yield from _fp_subformulas(f.arg)
    elif isinstance(f, Binary):
        yield from _fp_subformulas(f.left)
        yield from _fp_subformulas(f.right)


def _fp_cell(sys_: BooleanSystem, text: str) -> tuple:
    """Surface profile a class must not predict: the cell the matched sampler equalises.

    ``(n_vars, negations, constants, max equation depth, tokens, #and, #or, #imp,
    #(A -> 0), #equations that are a bare constant, #self-referential equations)``.
    Equal counts of every class in every cell make each of these features, and any
    joint of them, exactly independent of the label in the emitted corpus. The last
    four are the local patterns a bigram or window model reads (``-> 0`` is a
    negation in disguise; a bare constant grounds its variable; ``x = ... x ...`` is the
    classic ungrounded loop), which the five headline counts do not cover.
    """
    from ..logic.formula import And, Const, Implies, Or

    subs = [g for e in sys_.equations for g in _fp_subformulas(e)]
    return (
        len(sys_.variables),
        sum(negations(e) for e in sys_.equations),
        sum(isinstance(g, Const) for g in subs),
        max(depth(e) for e in sys_.equations),
        len(text.split()),
        sum(isinstance(g, And) for g in subs),
        sum(isinstance(g, Or) for g in subs),
        sum(isinstance(g, Implies) for g in subs),
        sum(isinstance(g, Implies) and g.right == Const(False) for g in subs),
        sum(isinstance(e, Const) for e in sys_.equations),
        sum(v in atoms_of(e) for v, e in zip(sys_.variables, sys_.equations)),
    )


def _allocate_cells(avail: dict[tuple, int], quota: int) -> dict[tuple, int]:
    """Per-cell counts ``q <= avail`` summing to ``quota``, proportional to ``avail`` (largest remainder)."""
    total = sum(avail.values())
    if quota >= total:
        return dict(avail)
    cells = sorted(avail)
    exact = {c: avail[c] * quota / total for c in cells}
    q = {c: int(exact[c]) for c in cells}
    left = quota - sum(q.values())
    for c in sorted(cells, key=lambda c: (-(exact[c] - q[c]), c))[:left]:
        q[c] += 1
    return q


FP_POOL_MARGIN = 3
"""The matched sampler keeps drawing until the cells all four classes share hold at least
this many times the per-class quota, so the cell mix is a thinning of the pool rather than
its exhaustion."""

def _fixedpoint_matched(n: int, n_vars: tuple[int, ...], max_depth: int, style: str, const_prob: float,
                        seed: int, first_idx: int, seen: set[str]) -> Iterator[dict]:
    """Class-balanced systems with every surface feature independent of the class.

    Draw random systems (at least one truth constant; distinct by text) into a pool
    keyed by ``(cell, class)`` (see :func:`_fp_cell`). A class can only be exactly
    balanced against a feature where all four classes occur, so each cell contributes
    the same number of systems per class, proportional to the least frequent class
    there, thinned to ``n // 4`` per class (the first ``n % 4`` classes get one more,
    from the spare systems). The emitted order is a seeded shuffle.
    """
    rng = random.Random(seed)
    classes = FIXEDPOINT_CLASSES
    quotas = dict(zip(classes, _split_evenly(n, len(classes))))
    base = n // len(classes)
    pool: dict[tuple, dict[str, list[tuple[str, BooleanSystem]]]] = {}
    drawn = 0
    max_draws = 2000 * max(n, 1)
    chunk = max(4 * n, 2000)

    def matched() -> int:
        return sum(min(len(by.get(c, ())) for c in classes) for by in pool.values())

    while matched() < FP_POOL_MARGIN * max(base, 1) and drawn < max_draws:
        for _ in range(chunk):
            drawn += 1
            sys_ = random_system(rng, rng.choice(n_vars), max_depth, const_prob=const_prob)
            text = sys_.render(style)
            if text in seen or not any(t in ("0", "1") for t in text.split()):
                continue
            seen.add(text)
            pool.setdefault(_fp_cell(sys_, text), {}).setdefault(kripke_class(sys_), []).append((text, sys_))

    avail = {cell: min(len(by.get(c, ())) for c in classes) for cell, by in pool.items()}
    avail = {cell: m for cell, m in avail.items() if m}
    per_cell = _allocate_cells(avail, base)
    chosen: list[tuple[str, BooleanSystem, str]] = []
    spare: dict[str, list[tuple[str, BooleanSystem]]] = {c: [] for c in classes}
    for cell in sorted(pool):
        for c in classes:
            items = list(pool[cell].get(c, ()))
            rng.shuffle(items)
            take = per_cell.get(cell, 0)
            chosen += [(t, s, c) for t, s in items[:take]]
            spare[c] += items[take:]
    for c in classes:  # remainder classes: one extra system each, from the spare systems
        for _ in range(quotas[c] - base):
            if spare[c]:
                t, s = spare[c].pop(rng.randrange(len(spare[c])))
                chosen.append((t, s, c))
    got = Counter(c for _, _, c in chosen)
    if len(chosen) < n:
        warn_shortfall(f"fixedpoint matched quotas {quotas}, got {dict(got)}", n, len(chosen), unit="records")
    rng.shuffle(chosen)
    for k, (_, sys_, label) in enumerate(chosen):
        yield _fixedpoint_record(sys_, label, f"fixedpoint-s{seed}-{first_idx + k:07d}", style)


def _fixedpoint_probes(style: str, seed: int) -> Iterator[dict]:
    """The canonical systems, then one shortest representative of each other one-variable transition table.

    Up to equivalence (:func:`system_equiv_key`) there are only 8 one-variable systems over ``x``,
    ``0``, ``1`` at any depth, however many formulas (3,300 at depth <= 2) write them down.
    """
    seen: set[str] = set()
    keys: set[str] = set()
    idx = 0

    def probe(sys_: BooleanSystem, name: str | None = None) -> dict | None:
        nonlocal idx
        key = system_equiv_key(sys_)
        if key in keys:
            return None
        keys.add(key)
        rec = _fixedpoint_record(sys_, kripke_class(sys_), f"fixedpoint-probe-s{seed}-{idx:07d}", style, name,
                                 task="fixedpoint_probe")
        idx += 1
        return rec

    for name, text in CANONICAL_SYSTEMS.items():
        yield probe(parse_system(text), name)
    from ..logic.formula import Atom, Const

    for f in _enumerate_with_leaves([Atom("x"), Const(True), Const(False)], 2):
        rec = probe(BooleanSystem(("x",), (f,)))
        if rec is not None:
            yield rec


def _enumerate_with_leaves(leaves: Sequence[Formula], max_depth: int) -> list[Formula]:
    """All formulas up to ``max_depth`` over the given leaves with every connective, by exact depth."""
    from ..logic.formula import Not, binary

    levels: list[list[Formula]] = [list(leaves)]
    upto: list[Formula] = list(leaves)
    for _ in range(max_depth):
        prev = levels[-1]
        prev_set = set(prev)
        level: list[Formula] = [Not(f) for f in prev]
        for op in ("and", "or", "imp"):
            for l in upto:
                for r in upto:
                    if l in prev_set or r in prev_set:
                        level.append(binary(op, l, r))
        levels.append(level)
        upto = upto + level
    return [f for lv in levels for f in lv]


def fixedpoint_records(n: int = 6000, n_vars: Sequence[int] = (2, 3), max_depth: int = 2,
                       style: str = "symbolic", balance: bool = True, include_canonical: bool = False,
                       const_prob: float = 0.35, decorrelate: bool = True, probes: bool = False,
                       seed: int = 0) -> Iterator[dict]:
    """Kripke class of a boolean system (design review Part 1, F2).

    Target is ``kripke.kripke_class``: ``determined`` (every variable grounded
    in the strong-Kleene least fixed point), ``underdetermined`` (some variable
    ungrounded, two or more classical fixed points), ``paradoxical`` (no
    classical fixed point) or ``unique_ungrounded`` (one classical fixed point
    but some variable ungrounded, e.g. ``x = x ∧ ¬x``; a fourth label, see
    ``kripke.py``).

    **Decorrelated sampling** (default; ``balance`` and ``decorrelate``). Left
    alone, the class is partly readable off the surface (a bag-of-tokens model
    scored 0.48 on a group split against 0.25 chance; the constant-token count,
    the negation count and the token count each carried 0.09 to 0.14 bits).
    Systems are therefore drawn into a pool and thinned so that, in every cell of
    ``(n_vars, negation count, constant count, max equation depth, token count)``,
    the four classes appear equally often: each of those features, and every joint
    of them, is independent of the class. Every system has at least one truth
    constant (a constant-free system can never be ``determined``, spec issue 1),
    so the class is balanced within the constant-bearing systems. ``n_vars``
    defaults to ``(2, 3)``: one-variable systems are too few to balance (about 1%
    of the corpus) and live in the probe set instead (``probes=True``, below).
    Systems are distinct by rendered text; ``n`` is split evenly over the four
    classes; if the cells the classes share cannot fill the quotas within the
    draw budget the records found are emitted with a :class:`dedup.ShortfallWarning`.

    ``decorrelate=False`` (or ``balance=False``) is the legacy sampler: draw
    ``n_vars`` uniformly, reject a draw whose class quota is full. It does not
    require constants (``const_prob=0`` gives no ``determined`` class) and leaves the
    surface correlations in place.

    **Probes** (``probes=True``; ignores ``n``, ``n_vars``, ``balance``). A small,
    unbalanced evaluation set, ``task`` ``fixedpoint_probe``: the four canonical
    systems (liar, truth-teller, liar pair, mutual denial; ``meta.canonical``) and every
    distinct one-variable system of depth <= 2 over ``x``, ``0``, ``1``. It is never
    training data. ``include_canonical`` prepends the canonical four to a normal corpus
    for old callers; they have no constants, so the default is off.

    ``min_steps`` = ``depth_parallel`` = ``meta["kripke_stages"]``, the stages
    to the least fixed point (at most ``n_vars``); ``steps_sequential`` is
    None. It is a descriptive ground truth, never a halting target.
    ``meta["grounded"]`` is the per-variable least-fixed-point value
    (``"T"``/``"F"``/``"⊥"``); ``meta["n_classical_fixed_points"]`` the
    classical count. ``meta["trajectory"]`` (the synchronous dynamics from
    all-False) and ``meta["oscillating_starts"]`` are descriptive only.

    ``meta["equiv_key"]`` is :func:`system_equiv_key`, the canonical strong-Kleene
    transition table up to variable renaming. Systems are distinct by rendered
    text only, so semantic duplicates occur (``x = x`` and ``x = ( x ∧ x )``);
    split with ``splits.group_split(records, "equiv_key")`` to keep them on one side.
    Ids are ``fixedpoint-s<seed>-<idx>`` (``fixedpoint-probe-s<seed>-<idx>`` for probes).
    """
    if probes:
        yield from _fixedpoint_probes(style, seed)
        return
    n_vars = tuple(n_vars)
    seen: set[str] = set()
    idx = 0
    if include_canonical:
        for name, text in CANONICAL_SYSTEMS.items():
            sys_ = parse_system(text)
            seen.add(sys_.render(style))
            yield _fixedpoint_record(sys_, kripke_class(sys_), f"fixedpoint-s{seed}-{idx:07d}", style, name)
            idx += 1

    if balance and decorrelate:
        if const_prob <= 0:
            raise ValueError("decorrelated fixedpoint needs const_prob > 0 (every system carries a truth constant)")
        yield from _fixedpoint_matched(n, n_vars, max_depth, style, const_prob, seed, idx, seen)
        return

    rng = random.Random(seed)
    quota = dict(zip(FIXEDPOINT_CLASSES, _split_evenly(n, len(FIXEDPOINT_CLASSES)))) if balance else {}
    got: Counter = Counter()
    attempts = 0
    while sum(got.values()) < n:
        attempts += 1
        if attempts > 500 * max(n, 1):
            warn_shortfall(f"fixedpoint quotas {quota}, got {dict(got)}", n, sum(got.values()), unit="records")
            break
        nv = rng.choice(n_vars)
        sys_ = random_system(rng, nv, max_depth, const_prob=const_prob)
        label = kripke_class(sys_)
        if balance and got[label] >= quota[label]:
            continue
        text = sys_.render(style)
        if text in seen:
            continue
        seen.add(text)
        got[label] += 1
        yield _fixedpoint_record(sys_, label, f"fixedpoint-s{seed}-{idx:07d}", style)
        idx += 1


# ------------------------------------------------------------------- compose


def composition_records(rungs: Sequence[str], ks: Sequence[int] = range(1, 9),
                        orders: Sequence[str] = ("sorted", "shuffled"), per_cell: int = 600,
                        max_distractors: int = 3, seed: int = 0, stage_base: str = "zero",
                        distractors: str = "uniform", literal_width: str = "natural") -> Iterator[dict]:
    """EXP-2 group-composition ladder: ``per_cell`` minimal pairs per (rung, order, k).

    ``rungs`` are drawn from R0, Z2, Z5, F20, S5 (and A5). Each pair shares
    structure, distractors, premise order and conclusion and differs in one
    link broken in place (R0: reversed; Z2: flip toggled; group rungs:
    permutation replaced so the tracked letter goes elsewhere), so on Z2 and
    the group rungs both members have the same token and bigram multisets
    (:mod:`latent_logic.logic.composition`). Distractor count is uniform
    on 1..min(``max_distractors``, what fits in 256 tokens): group rungs get
    1 distractor at k = 8 and up to 3 from k <= 7. Z2 pairs alternate
    plain / contra families. Z2 links are maps on both polarities, so every
    link has two negations whatever its flip and no premise states the final
    polarity; the negation count then carries no label information without
    rejection sampling. Every record carries the section 3.3 meta,
    ``depth_parallel`` and ``steps_sequential`` on valid and invalid members
    alike; ``min_steps`` aliases ``depth_parallel``.

    Each (rung, order, k) cell draws from its own rng, seeded from
    ``(seed, rung, order, k)``, so a rung's records do not depend on which
    other rungs, orders or ks are generated alongside it, except through
    duplicate removal: no two records of one call share an ``input``, and a
    pair is skipped whole when either member duplicates an earlier input (so
    pairs stay intact and the labels stay balanced). Cells are visited rung by
    rung, then order, then k, so a later cell (``shuffled`` at k = 1, which
    often coincides with ``sorted``) can find fewer distinct items than an
    earlier one. A cell that cannot reach ``per_cell`` pairs
    (``dedup.STALL_LIMIT`` consecutive duplicate draws) emits what it has and
    issues a :class:`dedup.ShortfallWarning`. Record ids are
    ``compose-<rung>-s<seed>-<idx>``, pair ids ``compose-s<seed>-<rung>-<order>-<k>-<n>``.
    There is no ascii style: stage atoms are two tokens (``x 3``) and the
    turnstile is ``⊢``.

    Two opt-in options (T1-D13) make the ``ex`` split test chain length
    alone; the defaults draw nothing extra, so default corpora are unchanged.
    ``stage_base="random"`` starts each pair's chain at a stage drawn
    uniformly from 0..8-k (``meta.stage_base``), so chains of k <= 4 show
    every stage token. ``distractors="fill"`` (R0 and Z2) starts from one
    distractor and pads to a target length drawn uniformly up to
    :func:`fill_target`, so short chains reach the long chains' lengths.

    ``literal_width="fixed"`` (T1-D15) renders the same draws with a marker before each positive literal, so that
    every literal takes three tokens and ``¬`` moves nothing; it refuses ``distractors="fill"``, whose target
    lengths assume the natural rendering.
    """
    rungs = [rungs] if isinstance(rungs, str) else list(rungs)
    unknown = set(rungs) - set(RUNGS)
    if unknown:
        raise ValueError(f"unknown rungs {sorted(unknown)}; expected a subset of {RUNGS}")
    if "Z2" in rungs and max_distractors < 1:
        raise ValueError("Z2 needs max_distractors >= 1")
    if literal_width not in ("natural", "fixed"):
        raise ValueError(f"literal_width must be 'natural' or 'fixed', not {literal_width!r}")
    if literal_width == "fixed" and distractors == "fill":
        raise ValueError("literal_width='fixed' does not combine with distractors='fill' (its targets assume natural)")
    marker = POSITIVE_MARKER if literal_width == "fixed" else None
    if stage_base not in ("zero", "random"):
        raise ValueError(f"stage_base must be 'zero' or 'random', not {stage_base!r}")
    if distractors not in ("uniform", "fill"):
        raise ValueError(f"distractors must be 'uniform' or 'fill', not {distractors!r}")
    fill = {r: fill_target(r) for r in rungs} if distractors == "fill" else None
    seen = Seen()
    idx = 0
    for rung in rungs:
        for order in orders:
            for k in ks:
                rng = random.Random(f"compose-{seed}-{rung}-{order}-{k}")
                cap = max_distractors_for(rung, k, max_distractors)
                accepted = stall = 0
                while accepted < per_cell:
                    if stall >= STALL_LIMIT:
                        warn_shortfall(f"compose rung={rung} order={order} k={k}", per_cell, accepted)
                        break
                    pair_seed = rng.getrandbits(64)
                    d = rng.randint(min(1, cap), cap)
                    base = rng.randint(0, 8 - k) if stage_base == "random" else None
                    family = ("plain", "contra")[accepted % 2] if rung == "Z2" else None
                    pair_id = f"compose-s{seed}-{rung}-{order}-{k}-{accepted:05d}"
                    insts = [composition_chain(rung, k, order, 1 if fill else d, invalid, random.Random(pair_seed),
                                               pair_id, family, base=base, fill_to=fill[rung] if fill else None)
                             for invalid in (False, True)]
                    inputs = [render_instance(inst, marker) for inst in insts]
                    if not seen.admit(inputs):
                        stall += 1
                        continue
                    stall = 0
                    accepted += 1
                    for inst, text in zip(insts, inputs):
                        n_tokens = len(text.split())
                        if n_tokens > MAX_TOKENS:
                            raise AssertionError(f"{rung} k={k} rendered {n_tokens} tokens")
                        yield {
                            "id": f"compose-{rung}-s{seed}-{idx:07d}",
                            "task": "compose",
                            "input": text,
                            "target": "valid" if inst.valid else "invalid",
                            "meta": {**inst.extra, "n_tokens": n_tokens, "pair_id": pair_id},
                        }
                        idx += 1


def entail_pos_records(ops: Sequence[str] = POS_OPS, **kwargs) -> Iterator[dict]:
    """``entail`` over the negation-free fragment (task ``entail_pos``); ``ops`` may not contain ``"not"``."""
    if "not" in ops:
        raise ValueError("entail_pos is the negation-free fragment: ops may not contain 'not'")
    return entail_records(ops=ops, **kwargs)


def bind_light_records(**kwargs) -> Iterator[dict]:
    """``bind_light``: ``bind_records`` with ``control=True`` (the bag-of-tokens control, EXP-3 section 3 (iii))."""
    kwargs.pop("control", None)
    return bind_records(control=True, **kwargs)


GENERATORS = {
    "evaluate": evaluate_records,
    "evaluate_pos": evaluate_pos_records,
    "validity": validity_records,
    "chain": chain_records,
    "sat": sat_records,
    "fixedpoint": fixedpoint_records,
    "compose": composition_records,
    "entail": entail_records,
    "entail_pos": entail_pos_records,
    "bind": bind_records,
    "bind_light": bind_light_records,
    "good": good_records,
}
