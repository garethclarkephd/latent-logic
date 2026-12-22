"""Bounded forward-chaining proof search over the 11 valid inference rules.

Ground-truth compute for entailment items (design review spec M6, §4.2):

* ``steps_sequential``: the minimal number of rule applications in any proof
  of the conclusion from the premises (breadth-first, so the first level that
  reaches the conclusion is minimal). A conclusion that is a premise needs 0.
* ``depth_parallel``: the depth of the proof DAG, premises at depth 0 and a
  derived formula at 1 + the maximum depth of the formulas it was derived
  from. Reported for the minimal-step proof; if several minimal-step proofs
  exist, the shallowest.

Search is finite because only *admissible* formulas can be derived: the
sub-formulas of the premises and the conclusion, plus their negations.
Rules whose conclusion is not admissible (addition with an arbitrary
disjunct, conjunction of unrelated formulas, ...) simply never fire for that
instance. A valid entailment that needs a non-admissible intermediate, or
that needs more than ``cap`` steps, or that no rule set reaches at all (the
11 rules are not complete), returns ``None``.

**``None`` means "no proof using the 11 rules within the admissible set and
the cap". It does NOT mean "invalid".** It includes valid entailments:
tautologies (``p |- q -> q``), double negation (``~~p |- p``), and some
inconsistent premise sets (``[q | r, ~q, ~r] |- p``: the premises are
unsatisfiable so everything follows, but no rule chain reaches ``p``).
Consumers must decide validity with the truth table
(``formula.entails``) and use ``prove`` only for the compute of provable items.

Matching is modulo commutativity of ``&`` and ``|``: a rule premise written
``A & B`` also matches ``B' & A'`` (so ``p & q |- q`` is one simplification
step, and ``[q | p, ~p] |- q`` is one disjunctive syllogism), applied at every
nesting level with consistent metavariable binding, at no extra step cost.
``->`` is not commutative and is matched in the order written. Rule
*conclusions* are built exactly as written; a commuted form of a conclusion
is a different formula and is derived (or not) in its own right, e.g. by
conjunction with the arguments swapped.

The rule patterns are taken from :data:`inference.RULES` (valid patterns
only, never the shadows): each premise template is instantiated once with
placeholder atoms ``?A``, ``?B``, ... and matched structurally.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterator, Sequence

from .formula import And, Atom, Binary, Formula, Not, Or
from .inference import RULES

DEFAULT_CAP = 6


@dataclass(frozen=True)
class ProofResult:
    steps_sequential: int
    depth_parallel: int


# ----------------------------------------------------------------- admissible set


def _subformulas(f: Formula) -> Iterator[Formula]:
    yield f
    if isinstance(f, Not):
        yield from _subformulas(f.arg)
    elif isinstance(f, Binary):
        yield from _subformulas(f.left)
        yield from _subformulas(f.right)


def _universe(premises: Sequence[Formula], conclusion: Formula) -> list[Formula]:
    """Sub-formulas of premises and conclusion plus their negations, in first-seen order."""
    seen: dict[Formula, None] = {}
    for root in (*premises, conclusion):
        for sub in _subformulas(root):
            seen.setdefault(sub)
            seen.setdefault(Not(sub))
    return list(seen)


# ------------------------------------------------------------------ rule matching


_VAR = "?"
_PATTERNS = tuple(
    (rule, tuple(rule.valid.premises({mv: Atom(_VAR + mv) for mv in rule.metavars})))
    for rule in RULES
)


def _match(pat: Formula, f: Formula, b: dict[str, Formula]) -> Iterator[dict[str, Formula]]:
    """Structural matches of ``pat`` (placeholder atoms ``?X``) against ``f``, extending ``b``.

    ``&`` and ``|`` nodes are matched in both argument orders (so this yields
    up to two bindings per such node); ``->`` and ``~`` only as written.
    """
    if isinstance(pat, Atom):
        if pat.name.startswith(_VAR):
            key = pat.name[1:]
            if key in b:
                if b[key] == f:
                    yield b
            else:
                yield {**b, key: f}
        elif pat == f:
            yield b
        return
    if type(pat) is not type(f):
        return
    if isinstance(pat, Not):
        yield from _match(pat.arg, f.arg, b)
        return
    assert isinstance(pat, Binary) and isinstance(f, Binary)
    orders = [(f.left, f.right)]
    if isinstance(pat, (And, Or)) and f.left != f.right:
        orders.append((f.right, f.left))
    for fl, fr in orders:
        for b1 in _match(pat.left, fl, b):
            yield from _match(pat.right, fr, b1)


def _applications(rule, pats, universe: Sequence[Formula]) -> Iterator[tuple[tuple[Formula, ...], Formula]]:
    """All (inputs, output) instances of ``rule`` with inputs drawn from ``universe``."""

    def rec(i: int, b: dict[str, Formula], used: tuple[Formula, ...]):
        if i == len(pats):
            free = [mv for mv in rule.metavars if mv not in b]
            for extra in product(universe, repeat=len(free)):  # e.g. addition's free disjunct
                yield used, rule.valid.conclusion({**b, **dict(zip(free, extra))})
            return
        for f in universe:
            for b1 in _match(pats[i], f, b):
                yield from rec(i + 1, b1, used + (f,))

    yield from rec(0, {}, ())


def _edges(premises: frozenset[Formula], universe: list[Formula]) -> dict[Formula, set[frozenset[Formula]]]:
    """output -> set of input-sets, for every rule application staying inside the universe."""
    allowed = set(universe)
    edges: dict[Formula, set[frozenset[Formula]]] = {}
    for rule, pats in _PATTERNS:
        for inputs, out in _applications(rule, pats, universe):
            ins = frozenset(inputs)
            if out in allowed and out not in premises and out not in ins:
                edges.setdefault(out, set()).add(ins)
    return edges


# ----------------------------------------------------------------------- search


def _dag_depth(conclusion: Formula, premises: frozenset[Formula], proof: frozenset[Formula],
               edges: dict[Formula, set[frozenset[Formula]]]) -> int:
    """Shallowest DAG depth of ``conclusion`` using only formulas in ``proof``."""
    depth = {f: 0 for f in premises}
    pending = set(proof)
    level = 0
    while conclusion not in depth:
        level += 1
        ready = {f for f in pending if any(all(i in depth for i in ins) for ins in edges.get(f, ()))}
        if not ready:  # cannot happen for a proof found by search
            raise AssertionError("proof set is not derivable")
        for f in ready:
            depth[f] = level
        pending -= ready
    return depth[conclusion]


def prove(premises: Sequence[Formula], conclusion: Formula, cap: int = DEFAULT_CAP) -> ProofResult | None:
    """Minimal-step proof of ``conclusion`` from ``premises``, or ``None`` if none within ``cap``.

    Sound by construction (every rule is valid), incomplete by design: see the
    module docstring.
    """
    prem = frozenset(premises)
    if conclusion in prem:
        return ProofResult(0, 0)
    if cap < 1:
        return None

    universe = _universe(premises, conclusion)
    edges = _edges(prem, universe)

    # Forward reachability from the premises (ignoring step counts).
    reach = set(prem)
    changed = True
    while changed:
        changed = False
        for out, ins_sets in edges.items():
            if out not in reach and any(ins <= reach for ins in ins_sets):
                reach.add(out)
                changed = True
    if conclusion not in reach:
        return None

    # Backward relevance: only formulas that can feed the conclusion are worth deriving.
    relevant = {conclusion}
    frontier = [conclusion]
    while frontier:
        out = frontier.pop()
        for ins in edges.get(out, ()):
            for i in ins:
                if i not in relevant:
                    relevant.add(i)
                    frontier.append(i)
    live_edges: dict[Formula, set[frozenset[Formula]]] = {}
    for out, ins_sets in edges.items():
        if out in relevant and out in reach:
            kept = {ins for ins in ins_sets if ins <= reach}
            if kept:
                live_edges[out] = kept

    # Breadth-first over sets of derived formulas: level n holds every set of n
    # relevant derived formulas reachable by n rule applications.
    level: set[frozenset[Formula]] = {frozenset()}
    for n in range(1, cap + 1):
        nxt: set[frozenset[Formula]] = set()
        proofs: set[frozenset[Formula]] = set()
        for state in level:
            known = prem | state
            for out, ins_sets in live_edges.items():
                if out in known:
                    continue
                if any(ins <= known for ins in ins_sets):
                    new = state | {out}
                    if out == conclusion:
                        proofs.add(new)
                    else:
                        nxt.add(new)
        if proofs:
            d = min(_dag_depth(conclusion, prem, p, live_edges) for p in proofs)
            return ProofResult(n, d)
        level = nxt
        if not level:
            return None
    return None
