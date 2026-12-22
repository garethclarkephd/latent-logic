"""Systems of boolean equations and their dynamics.

A system assigns each variable a formula over the system's variables, e.g.

    x = ¬ y ; y = x          (no fixed point: a liar-style paradox)
    x = ¬ y ; y = ¬ x        (two fixed points)

A fixed point is an assignment s with s == F(s). Iterating the synchronous
update s ← F(s) from a start state always enters a cycle (finite state
space). Consistent systems can still cycle from some starts, so both the
fixed-point set and the trajectory are recorded: the first is the logical
answer, the second is the ground truth for a looped model's dynamics
(convergence vs oscillation).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from .formula import Formula, assignments, atoms_of, random_formula, render

VARIABLES: tuple[str, ...] = ("x", "y", "z")

State = tuple[bool, ...]


@dataclass(frozen=True)
class BooleanSystem:
    variables: tuple[str, ...]
    equations: tuple[Formula, ...]  # equations[i] defines variables[i]

    def __post_init__(self) -> None:
        if len(self.variables) != len(self.equations):
            raise ValueError("one equation per variable")
        for eq in self.equations:
            unknown = atoms_of(eq) - set(self.variables)
            if unknown:
                raise ValueError(f"equation uses undeclared variables {sorted(unknown)}")

    @classmethod
    def from_mapping(cls, eqs: Mapping[str, Formula]) -> "BooleanSystem":
        names = tuple(sorted(eqs))
        return cls(names, tuple(eqs[n] for n in names))

    def step(self, state: State) -> State:
        a = dict(zip(self.variables, state))
        return tuple(eq.evaluate(a) for eq in self.equations)

    def fixed_points(self) -> list[State]:
        out = []
        for a in assignments(self.variables):
            s = tuple(a[v] for v in self.variables)
            if self.step(s) == s:
                out.append(s)
        return out

    def trajectory(self, start: State | None = None) -> dict:
        """Iterate from ``start`` (default all-False) until a state repeats.

        Returns transient length (steps before entering the cycle), cycle
        length (1 = converged to a fixed point) and the cycle's states.
        """
        s = start if start is not None else tuple(False for _ in self.variables)
        seen: dict[State, int] = {}
        path: list[State] = []
        while s not in seen:
            seen[s] = len(path)
            path.append(s)
            s = self.step(s)
        first = seen[s]
        cycle = path[first:]
        return {"transient": first, "cycle_length": len(cycle), "cycle": cycle}

    def all_trajectories(self) -> list[dict]:
        out = []
        for a in assignments(self.variables):
            start = tuple(a[v] for v in self.variables)
            t = self.trajectory(start)
            t["start"] = start
            out.append(t)
        return out

    def tokens(self, style: str = "symbolic") -> list[str]:
        toks: list[str] = []
        for i, (v, eq) in enumerate(zip(self.variables, self.equations)):
            if i:
                toks.append(";")
            toks += [v, "=", *render(eq, style).split()]
        return toks

    def render(self, style: str = "symbolic") -> str:
        return " ".join(self.tokens(style))


def classify(n_fixed: int) -> str:
    return "none" if n_fixed == 0 else "one" if n_fixed == 1 else "many"


def random_system(rng: random.Random, n_vars: int = 2, max_depth: int = 2,
                  variables: Sequence[str] = VARIABLES, const_prob: float = 0.0) -> BooleanSystem:
    """Random system; ``const_prob`` is the chance each leaf is a truth constant (see ``random_formula``)."""
    names = tuple(variables[:n_vars])
    eqs = tuple(random_formula(rng, names, rng.randint(0, max_depth), const_prob=const_prob) for _ in names)
    return BooleanSystem(names, eqs)
