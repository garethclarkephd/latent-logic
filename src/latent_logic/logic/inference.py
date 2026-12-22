"""Inference rules, their surface-matched fallacy shadows, and inference chains.

Each valid rule is paired with a *shadow*: an invalid pattern whose surface
form differs only in which slot holds which formula (modus ponens vs
affirming the consequent). Labels are always computed semantically by truth
table, so a substitution that happens to make a shadow valid is labelled
valid; ``template_valid`` records what the template intended.

Ground-truth compute
--------------------
``proof_depth`` is the minimum number of rule applications needed to derive
the conclusion: 1 for a single-rule instance, k for a k-link chain, and
``None`` for invalid instances.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import permutations
from typing import Callable, Sequence

from .formula import (
    DEFAULT_ATOMS,
    Atom,
    Formula,
    Implies,
    Not,
    Or,
    And,
    entails,
    negations,
    random_formula,
)

Sub = dict[str, Formula]
Template = Callable[[Sub], list[Formula]]
Single = Callable[[Sub], Formula]


@dataclass(frozen=True)
class Pattern:
    name: str
    premises: Template
    conclusion: Single


@dataclass(frozen=True)
class Rule:
    name: str
    metavars: tuple[str, ...]
    valid: Pattern
    shadow: Pattern
    uses_negation: bool


def _r(name, metavars, prem, concl, sname, sprem, sconcl, neg) -> Rule:
    return Rule(name, metavars, Pattern(name, prem, concl), Pattern(sname, sprem, sconcl), neg)


RULES: tuple[Rule, ...] = (
    _r("modus_ponens", ("A", "B"),
       lambda m: [Implies(m["A"], m["B"]), m["A"]], lambda m: m["B"],
       "affirming_consequent",
       lambda m: [Implies(m["A"], m["B"]), m["B"]], lambda m: m["A"], False),
    _r("modus_tollens", ("A", "B"),
       lambda m: [Implies(m["A"], m["B"]), Not(m["B"])], lambda m: Not(m["A"]),
       "denying_antecedent",
       lambda m: [Implies(m["A"], m["B"]), Not(m["A"])], lambda m: Not(m["B"]), True),
    _r("hypothetical_syllogism", ("A", "B", "C"),
       lambda m: [Implies(m["A"], m["B"]), Implies(m["B"], m["C"])], lambda m: Implies(m["A"], m["C"]),
       "converse_syllogism",
       lambda m: [Implies(m["A"], m["B"]), Implies(m["B"], m["C"])], lambda m: Implies(m["C"], m["A"]), False),
    _r("disjunctive_syllogism", ("A", "B"),
       lambda m: [Or(m["A"], m["B"]), Not(m["A"])], lambda m: m["B"],
       "affirming_disjunct",
       lambda m: [Or(m["A"], m["B"]), m["A"]], lambda m: Not(m["B"]), True),
    _r("constructive_dilemma", ("A", "B", "C", "D"),
       lambda m: [Implies(m["A"], m["B"]), Implies(m["C"], m["D"]), Or(m["A"], m["C"])],
       lambda m: Or(m["B"], m["D"]),
       "converse_dilemma",
       lambda m: [Implies(m["A"], m["B"]), Implies(m["C"], m["D"]), Or(m["B"], m["D"])],
       lambda m: Or(m["A"], m["C"]), False),
    _r("destructive_dilemma", ("A", "B", "C", "D"),
       lambda m: [Implies(m["A"], m["B"]), Implies(m["C"], m["D"]), Or(Not(m["B"]), Not(m["D"]))],
       lambda m: Or(Not(m["A"]), Not(m["C"])),
       "inverse_dilemma",
       lambda m: [Implies(m["A"], m["B"]), Implies(m["C"], m["D"]), Or(Not(m["A"]), Not(m["C"]))],
       lambda m: Or(Not(m["B"]), Not(m["D"])), True),
    _r("conjunction", ("A", "B"),
       lambda m: [m["A"], m["B"]], lambda m: And(m["A"], m["B"]),
       "conjunction_from_disjunction",
       lambda m: [Or(m["A"], m["B"]), m["B"]], lambda m: And(m["A"], m["B"]), False),
    _r("simplification", ("A", "B"),
       lambda m: [And(m["A"], m["B"])], lambda m: m["A"],
       "simplification_of_disjunction",
       lambda m: [Or(m["A"], m["B"])], lambda m: m["A"], False),
    _r("addition", ("A", "B"),
       lambda m: [m["A"]], lambda m: Or(m["A"], m["B"]),
       "conjunctive_addition",
       lambda m: [m["A"]], lambda m: And(m["A"], m["B"]), False),
    _r("resolution", ("A", "B", "C"),
       lambda m: [Or(m["A"], m["B"]), Or(Not(m["A"]), m["C"])], lambda m: Or(m["B"], m["C"]),
       "resolution_without_complement",
       lambda m: [Or(m["A"], m["B"]), Or(m["A"], m["C"])], lambda m: Or(m["B"], m["C"]), True),
    _r("reductio", ("A", "B"),
       lambda m: [Implies(m["A"], m["B"]), Implies(m["A"], Not(m["B"]))], lambda m: Not(m["A"]),
       "reductio_inverted",
       lambda m: [Implies(m["A"], m["B"]), Implies(Not(m["A"]), Not(m["B"]))], lambda m: m["A"], True),
)

RULES_BY_NAME: dict[str, Rule] = {r.name: r for r in RULES}


@dataclass
class Instance:
    premises: list[Formula]
    conclusion: Formula
    rule: str
    form: str  # pattern name actually used (rule name or shadow name)
    template_valid: bool
    valid: bool
    counterexample: dict[str, bool] | None
    proof_depth: int | None
    uses_negation: bool
    pair_id: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def n_negations(self) -> int:
        return sum(negations(p) for p in self.premises) + negations(self.conclusion)


def instantiate(rule: Rule, sub: Sub, shadow: bool = False, order: Sequence[int] | None = None,
                pair_id: str | None = None) -> Instance:
    """Build one instance. ``order`` permutes the premises (same length as the pattern)."""
    pat = rule.shadow if shadow else rule.valid
    premises = pat.premises(sub)
    if order is not None:
        premises = [premises[i] for i in order]
    conclusion = pat.conclusion(sub)
    valid, cex = entails(premises, conclusion)
    return Instance(
        premises=premises,
        conclusion=conclusion,
        rule=rule.name,
        form=pat.name,
        template_valid=not shadow,
        valid=valid,
        counterexample=cex,
        proof_depth=1 if valid else None,
        uses_negation=rule.uses_negation,
        pair_id=pair_id,
    )


def atomic_substitutions(rule: Rule, atoms: Sequence[str] = DEFAULT_ATOMS) -> list[Sub]:
    """All injective maps from the rule's metavariables to atoms.

    Rules with more metavariables than atoms (constructive dilemma needs 4)
    get atoms from an extended pool.
    """
    pool = list(atoms)
    extra = (a for a in "stuvwxyz" if a not in pool)
    while len(pool) < len(rule.metavars):
        pool.append(next(extra))
    return [dict(zip(rule.metavars, (Atom(a) for a in combo)))
            for combo in permutations(pool, len(rule.metavars))]


def random_substitution(rule: Rule, rng: random.Random, atoms: Sequence[str] = DEFAULT_ATOMS,
                        max_sub_depth: int = 1) -> Sub:
    return {mv: random_formula(rng, atoms, rng.randint(0, max_sub_depth)) for mv in rule.metavars}


def minimal_pair(rule: Rule, sub: Sub, pair_id: str, rng: random.Random | None = None) -> tuple[Instance, Instance]:
    """Valid instance and its surface-matched shadow under the same substitution.

    Both members share one premise order, so they differ only in which
    formula fills which slot.
    """
    n_valid = len(rule.valid.premises(sub))
    n_shadow = len(rule.shadow.premises(sub))
    order = None
    if rng is not None and n_valid == n_shadow:
        order = list(range(n_valid))
        rng.shuffle(order)
    return (instantiate(rule, sub, shadow=False, order=order, pair_id=pair_id),
            instantiate(rule, sub, shadow=True, order=order, pair_id=pair_id))


# -------------------------------------------------------------------- chains

# Single lowercase letters only. The first eleven are the original pool; the rest extend it for
# long chains with distractors (k = 8 with 2 distractors needs 13). Skipped on purpose: d e f (compose's distractor letters), i l o (read as
# digits), k (the chain length in the docs).
_CHAIN_POOL = tuple("pqrstuvwxyz") + tuple("abcghjmn")


def _chain_atoms(n: int, rng: random.Random) -> list[str]:
    """``n`` distinct chain atoms: the first ``n`` of a fresh random permutation of the pool.

    The permutation is drawn from ``rng`` per item, so which letter sits at which chain position
    (and which letters are distractors) carries no information. With a fixed assignment a
    reversed link produced bigrams (``→ p``) that never occur in valid chains, and a
    position-blind bigram model read the label off them. Both members of a minimal pair are built
    from an identically seeded ``rng`` and draw this first, so they share the assignment.
    """
    if n > len(_CHAIN_POOL):
        raise ValueError(f"chain needs {n} atoms but the pool has {len(_CHAIN_POOL)}; "
                         "lower k or the distractor count")
    pool = list(_CHAIN_POOL)
    rng.shuffle(pool)
    return pool[:n]


def chain(k: int, kind: str = "mp", broken_at: int | None = None, distractors: int = 0,
          rng: random.Random | None = None, pair_id: str | None = None,
          contra: Sequence[int] = ()) -> Instance:
    """A k-link implication chain.

    ``kind="mp"``: a0, a0→a1, …, a(k-1)→ak ⊢ ak       (k modus ponens steps)
    ``kind="mt"``: ¬ak, a0→a1, …, a(k-1)→ak ⊢ ¬a0     (k modus tollens steps)

    The two kinds have identical proof depth and differ in negation load,
    which is the matched comparison the SAFER iteration-savings prediction
    needs. ``broken_at=i`` reverses link i, which keeps the token multiset
    identical and makes the inference invalid.

    ``kind="contra"``: the ``mp`` chain with the links at indices ``contra``
    written contraposed (``a_i → a_(i+1)`` as ``¬a_(i+1) → ¬a_i``). Semantics
    are unchanged, so the label equals the uncontraposed chain's, while the
    negation count rises by exactly ``2 * len(contra)``. A broken contraposed
    link is its reversal in the same written form (``¬a_i → ¬a_(i+1)``).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    contra = tuple(sorted(set(contra)))
    if contra and kind != "contra":
        raise ValueError("contra links need kind='contra'")
    if any(not 0 <= i < k for i in contra):
        raise ValueError("contra index out of range")
    rng = rng or random.Random(0)
    names = _chain_atoms(k + 1 + 2 * distractors, rng)
    a = [Atom(n) for n in names[: k + 1]]
    links: list[Formula] = []
    for i in range(k):
        src, dst = a[i], a[i + 1]
        if broken_at == i:
            src, dst = dst, src
        links.append(Implies(Not(dst), Not(src)) if i in contra else Implies(src, dst))
    if kind in ("mp", "contra"):
        premises, conclusion = [a[0], *links], a[k]
    elif kind == "mt":
        premises, conclusion = [Not(a[k]), *links], Not(a[0])
    else:
        raise ValueError(f"unknown chain kind {kind!r}")
    spare = [Atom(n) for n in names[k + 1:]]
    for j in range(distractors):
        # links among atoms outside the chain: never help the derivation
        premises.append(Implies(spare[2 * j], spare[2 * j + 1]))
    rng.shuffle(premises)
    valid, cex = entails(premises, conclusion)
    template_valid = broken_at is None
    return Instance(
        premises=premises,
        conclusion=conclusion,
        rule=f"chain_{kind}",
        form=f"chain_{kind}" if template_valid else f"chain_{kind}_broken",
        template_valid=template_valid,
        valid=valid,
        counterexample=cex,
        proof_depth=k if valid else None,
        uses_negation=(kind == "mt" or bool(contra)),
        pair_id=pair_id,
        extra={"k": k, "broken_at": broken_at, "distractors": distractors,
               "atoms": names[: k + 1],
               **({"m": len(contra), "contra": list(contra)} if kind == "contra" else {})},
    )


def flip_chain(k: int, flips: Sequence[bool], start_negative: bool = False, wrong: bool = False,
               distractors: int = 0, rng: random.Random | None = None,
               pair_id: str | None = None) -> Instance:
    """A k-link polarity chain (EXP-2 Z2 rung).

    Polarities ``s_0 … s_k`` with ``s_(i+1) = s_i`` xor ``flips[i]`` (``s = −``
    is written ``¬x``). Every link is a map on BOTH states, so no link states
    the final polarity outright: link i is the two implications
    ``x_i → x_(i+1)`` and ``¬x_i → ¬x_(i+1)`` (no flip) or ``x_i → ¬x_(i+1)``
    and ``¬x_i → x_(i+1)`` (flip). Each link therefore carries exactly two
    ``¬`` whatever its flip. The premise is ``s_0 x_0`` and the valid
    conclusion is ``s_k x_k``, so its polarity is the start polarity times the
    parity of the flips. ``wrong=True`` keeps all premises and asserts the
    opposite polarity, which is not entailed. Distractor links over spare
    atoms carry random polarities.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    flips = tuple(bool(f) for f in flips)
    if len(flips) != k:
        raise ValueError("need exactly k flips")
    rng = rng or random.Random(0)
    names = _chain_atoms(k + 1 + 2 * distractors, rng)
    a = [Atom(n) for n in names[: k + 1]]
    neg = [start_negative]
    for f in flips:
        neg.append(neg[-1] != f)

    def lit(atom: Atom, negative: bool) -> Formula:
        return Not(atom) if negative else atom

    premises: list[Formula] = [lit(a[0], neg[0])]
    for i in range(k):
        for src_neg in (False, True):
            premises.append(Implies(lit(a[i], src_neg), lit(a[i + 1], src_neg != flips[i])))
    conclusion = lit(a[k], neg[k] != wrong)
    spare = [Atom(n) for n in names[k + 1:]]
    for j in range(distractors):
        premises.append(Implies(lit(spare[2 * j], rng.random() < 0.5), lit(spare[2 * j + 1], rng.random() < 0.5)))
    rng.shuffle(premises)
    valid, cex = entails(premises, conclusion)
    return Instance(
        premises=premises,
        conclusion=conclusion,
        rule="chain_flip",
        form="chain_flip_wrong" if wrong else "chain_flip",
        template_valid=not wrong,
        valid=valid,
        counterexample=cex,
        proof_depth=k if valid else None,
        uses_negation=True,
        pair_id=pair_id,
        extra={"k": k, "broken_at": None, "distractors": distractors,
               "atoms": names[: k + 1],
               "flips": [int(f) for f in flips], "n_flips": sum(flips),
               "flip_pattern": [int(f) for f in flips], "start_negative": start_negative,
               "conclusion_negative": neg[k] != wrong},
    )
