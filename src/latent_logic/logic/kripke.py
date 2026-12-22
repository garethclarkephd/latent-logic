"""Kripke least fixed points of Boolean systems in strong Kleene logic.

Values are ``True``, ``False`` and ``None`` (undefined, written ⊥). The
information order is ⊥ below both True and False, which are incomparable.
Strong Kleene evaluation is monotone in that order, so iterating the system's
operator from the all-⊥ valuation climbs to a least fixed point (Knaster-Tarski),
changing at least one variable per stage, hence in at most n stages for n
variables. A variable still ⊥ at that point is *ungrounded*. Grounded values
hold in every classical fixed point.

Classes (:func:`kripke_class`), from the grounded values and the classical
fixed-point count ``BooleanSystem.fixed_points()``:

``determined``        every variable grounded. The least fixed point is then
                      itself classical and is contained in every classical
                      fixed point, so there is exactly one.
``underdetermined``   some variable ungrounded and two or more classical fixed points.
``paradoxical``       no classical fixed point (then some variable is necessarily ungrounded).
``unique_ungrounded`` FOURTH LABEL, outside design review Part 1's three names:
                      exactly one classical fixed point but some variable is
                      ungrounded, e.g. ``x = x ∧ ¬x`` (classically x = False,
                      strong Kleene leaves it ⊥).

Grounding comes from truth constants (``Const``, written ``1`` / ``0``) in the
formula grammar: every connective maps all-⊥ to ⊥, so without a constant the
least fixed point of a system is all-⊥ at 0 stages (``determined`` never
occurs and stages carry no information). With constants, ``x = 1`` grounds x at
stage 1 and a dependency chain of length k grounds in k stages. ``random_system``
only emits constants when asked (``const_prob``). ``least_fixed_point`` also
accepts a ``start`` valuation, kept only so the iteration machinery can be
exercised on constant-free systems; :func:`kripke_class` does not use it.

Stage bound: the iterates climb monotonically (⊥ → True/False, never back), so
every iteration that changes the valuation grounds at least one more variable;
``stages`` counts those iterations and is therefore at most n for n variables.
"""

from __future__ import annotations

from typing import Mapping, NamedTuple, Optional

from .fixedpoint import BooleanSystem
from .formula import And, Atom, Const, Formula, Implies, Not, Or

Value = Optional[bool]  # True, False, or None for undefined (⊥)


class KripkeResult(NamedTuple):
    values: tuple[Value, ...]  # per variable, aligned with ``system.variables``
    stages: int  # iterations that changed the valuation; at most len(variables)


def kleene_eval(f: Formula, a: Mapping[str, Value]) -> Value:
    """Strong-Kleene value of ``f`` under the partial valuation ``a``."""
    if isinstance(f, Atom):
        return a[f.name]
    if isinstance(f, Const):
        return f.value
    if isinstance(f, Not):
        v = kleene_eval(f.arg, a)
        return None if v is None else (not v)
    if isinstance(f, Implies):  # a → b  ≡  ¬a ∨ b
        l = kleene_eval(f.left, a)
        r = kleene_eval(f.right, a)
        return _or(None if l is None else (not l), r)
    if isinstance(f, And):
        l, r = kleene_eval(f.left, a), kleene_eval(f.right, a)
        if l is False or r is False:
            return False
        return None if (l is None or r is None) else True
    if isinstance(f, Or):
        return _or(kleene_eval(f.left, a), kleene_eval(f.right, a))
    raise TypeError(f"unsupported formula node {type(f).__name__}")


def _or(l: Value, r: Value) -> Value:
    if l is True or r is True:
        return True
    return None if (l is None or r is None) else False


def _step(system: BooleanSystem, vals: tuple[Value, ...]) -> tuple[Value, ...]:
    a = dict(zip(system.variables, vals))
    return tuple(kleene_eval(eq, a) for eq in system.equations)


def _leq(a: Value, b: Value) -> bool:
    return a is None or a == b


def least_fixed_point(system: BooleanSystem, start: Mapping[str, bool] | None = None) -> KripkeResult:
    """Iterate the strong-Kleene operator from all-⊥ until stable.

    ``stages`` counts the iterations that changed the valuation (the index of
    the first stable stage), at most ``len(system.variables)``.

    ``start`` optionally grounds some variables before iterating (default
    none). It must satisfy start ⊑ F(start), otherwise the iteration is not an
    ascent and :class:`ValueError` is raised.
    """
    seed = start or {}
    unknown = set(seed) - set(system.variables)
    if unknown:
        raise ValueError(f"start names undeclared variables {sorted(unknown)}")
    cur: tuple[Value, ...] = tuple(seed.get(v) for v in system.variables)
    if not all(_leq(c, n) for c, n in zip(cur, _step(system, cur))):
        raise ValueError("start is not below its image under the operator")
    stages = 0
    while True:
        nxt = _step(system, cur)
        if nxt == cur:
            return KripkeResult(cur, stages)
        cur = nxt
        stages += 1


def kripke_class(system: BooleanSystem) -> str:
    """One of determined / underdetermined / paradoxical / unique_ungrounded (see module docstring)."""
    values, _ = least_fixed_point(system)
    n_fp = len(system.fixed_points())
    if all(v is not None for v in values):
        if n_fp != 1:  # cannot happen: a total least fixed point is the unique classical one
            raise AssertionError(f"fully grounded system with {n_fp} classical fixed points")
        return "determined"
    if n_fp == 0:
        return "paradoxical"
    if n_fp == 1:
        return "unique_ungrounded"
    return "underdetermined"
