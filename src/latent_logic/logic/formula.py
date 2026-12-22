"""Propositional formulas: AST, semantics, rendering, parsing and enumeration.

Grammar (from the SAFER brief):

    φ → Atom | Const | ¬φ | φ ∧ φ | φ ∨ φ | φ → φ | (φ)
    Atom → p | q | r
    Const → 1 | 0

Truth constants ``1`` and ``0`` are leaves like atoms (depth 0, no atoms). The
random generators never emit them unless asked (``const_prob``), so the
constant-free grammar above is the default; they exist so that systems of
equations can be grounded (see ``kripke.py``).

Rendering is fully parenthesised below the top level, so every rendered
string has exactly one parse and no precedence rules are needed.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from itertools import product
from typing import Iterable, Iterator, Mapping, Sequence

Assignment = Mapping[str, bool]

DEFAULT_ATOMS: tuple[str, ...] = ("p", "q", "r")


# --------------------------------------------------------------------------- AST


@dataclass(frozen=True)
class Formula:
    def evaluate(self, a: Assignment) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError


@dataclass(frozen=True)
class Atom(Formula):
    name: str

    def evaluate(self, a: Assignment) -> bool:
        return bool(a[self.name])


@dataclass(frozen=True)
class Const(Formula):
    """Truth constant, rendered ``1`` (True) or ``0`` (False)."""

    value: bool

    def evaluate(self, a: Assignment) -> bool:
        return self.value


@dataclass(frozen=True)
class Not(Formula):
    arg: Formula

    def evaluate(self, a: Assignment) -> bool:
        return not self.arg.evaluate(a)


@dataclass(frozen=True)
class Binary(Formula):
    left: Formula
    right: Formula
    op: str = ""  # set by subclasses; used for rendering and keys


@dataclass(frozen=True)
class And(Binary):
    op: str = "and"

    def evaluate(self, a: Assignment) -> bool:
        return self.left.evaluate(a) and self.right.evaluate(a)


@dataclass(frozen=True)
class Or(Binary):
    op: str = "or"

    def evaluate(self, a: Assignment) -> bool:
        return self.left.evaluate(a) or self.right.evaluate(a)


@dataclass(frozen=True)
class Implies(Binary):
    op: str = "imp"

    def evaluate(self, a: Assignment) -> bool:
        return (not self.left.evaluate(a)) or self.right.evaluate(a)


BINARY_TYPES: dict[str, type[Binary]] = {"and": And, "or": Or, "imp": Implies}


def binary(op: str, left: Formula, right: Formula) -> Binary:
    return BINARY_TYPES[op](left, right)


# ------------------------------------------------------------------ measures


def depth(f: Formula) -> int:
    """Tree height. Atoms have depth 0.

    This is the minimum number of sequential evaluation steps when each
    connective at the same depth is evaluated in parallel, and is the
    ground-truth compute budget for the evaluation task.
    """
    if isinstance(f, (Atom, Const)):
        return 0
    if isinstance(f, Not):
        return 1 + depth(f.arg)
    assert isinstance(f, Binary)
    return 1 + max(depth(f.left), depth(f.right))


def size(f: Formula) -> int:
    """Number of connectives."""
    if isinstance(f, (Atom, Const)):
        return 0
    if isinstance(f, Not):
        return 1 + size(f.arg)
    assert isinstance(f, Binary)
    return 1 + size(f.left) + size(f.right)


def negations(f: Formula) -> int:
    if isinstance(f, (Atom, Const)):
        return 0
    if isinstance(f, Not):
        return 1 + negations(f.arg)
    assert isinstance(f, Binary)
    return negations(f.left) + negations(f.right)


def atoms_of(f: Formula) -> frozenset[str]:
    if isinstance(f, Atom):
        return frozenset({f.name})
    if isinstance(f, Const):
        return frozenset()
    if isinstance(f, Not):
        return atoms_of(f.arg)
    assert isinstance(f, Binary)
    return atoms_of(f.left) | atoms_of(f.right)


def top_connective(f: Formula) -> str:
    if isinstance(f, Atom):
        return "atom"
    if isinstance(f, Const):
        return "const"
    if isinstance(f, Not):
        return "not"
    assert isinstance(f, Binary)
    return f.op


# ----------------------------------------------------------------- semantics


def assignments(names: Iterable[str]) -> Iterator[dict[str, bool]]:
    names = sorted(set(names))
    for values in product((False, True), repeat=len(names)):
        yield dict(zip(names, values))


def entails(premises: Sequence[Formula], conclusion: Formula) -> tuple[bool, dict[str, bool] | None]:
    """Semantic entailment by truth table. Returns (valid, counterexample)."""
    names = set(atoms_of(conclusion))
    for p in premises:
        names |= atoms_of(p)
    for a in assignments(names):
        if all(p.evaluate(a) for p in premises) and not conclusion.evaluate(a):
            return False, a
    return True, None


def models(formulas: Sequence[Formula], names: Iterable[str] | None = None) -> list[dict[str, bool]]:
    if names is None:
        names = set()
        for f in formulas:
            names |= atoms_of(f)
    return [a for a in assignments(names) if all(f.evaluate(a) for f in formulas)]


def equivalent(f: Formula, g: Formula) -> bool:
    names = atoms_of(f) | atoms_of(g)
    return all(f.evaluate(a) == g.evaluate(a) for a in assignments(names))


# ----------------------------------------------------------------- rendering

STYLES: dict[str, dict[str, str]] = {
    "symbolic": {"not": "¬", "and": "∧", "or": "∨", "imp": "→"},
    "ascii": {"not": "~", "and": "&", "or": "|", "imp": "->"},
}


def tokens(f: Formula, style: str = "symbolic", _top: bool = True) -> list[str]:
    """Render to a token list.

    Styles: ``symbolic`` (¬ ∧ ∨ →), ``ascii`` (~ & | ->) and ``english``
    (not / and / or / if … then …, with [ ] marking nested binaries).
    """
    if style == "english":
        return _english(f, _top)
    sym = STYLES[style]
    if isinstance(f, Atom):
        return [f.name]
    if isinstance(f, Const):
        return ["1" if f.value else "0"]
    if isinstance(f, Not):
        return [sym["not"], *tokens(f.arg, style, _top=False)]
    assert isinstance(f, Binary)
    inner = [*tokens(f.left, style, False), sym[f.op], *tokens(f.right, style, False)]
    return inner if _top else ["(", *inner, ")"]


def _english(f: Formula, top: bool) -> list[str]:
    if isinstance(f, Atom):
        return [f.name]
    if isinstance(f, Const):
        return ["1" if f.value else "0"]
    if isinstance(f, Not):
        return ["not", *_english(f.arg, False)]
    assert isinstance(f, Binary)
    l, r = _english(f.left, False), _english(f.right, False)
    inner = ["if", *l, "then", *r] if f.op == "imp" else [*l, f.op, *r]
    return inner if top else ["[", *inner, "]"]


def render(f: Formula, style: str = "symbolic") -> str:
    return " ".join(tokens(f, style))


# ------------------------------------------------------------------- parsing

_TOKEN_RE = re.compile(r"->|[()¬∧∨→~&|]|[A-Za-z]\w*|[01]")
_OPS = {"¬": "not", "~": "not", "∧": "and", "&": "and", "∨": "or", "|": "or", "→": "imp", "->": "imp"}


class ParseError(ValueError):
    pass


def tokenize(text: str) -> list[str]:
    out = _TOKEN_RE.findall(text)
    if "".join(out) != re.sub(r"\s+", "", text):
        raise ParseError(f"unrecognised characters in {text!r}")
    return out


def parse(text: str | Sequence[str]) -> Formula:
    """Parse symbolic or ascii style. Binary sub-formulas must be parenthesised."""
    toks = tokenize(text) if isinstance(text, str) else list(text)
    f, pos = _parse_formula(toks, 0)
    if pos != len(toks):
        raise ParseError(f"trailing tokens: {toks[pos:]}")
    return f


def _parse_formula(t: list[str], i: int) -> tuple[Formula, int]:
    left, i = _parse_term(t, i)
    if i < len(t) and _OPS.get(t[i]) in BINARY_TYPES:
        op = _OPS[t[i]]
        right, i = _parse_term(t, i + 1)
        if i < len(t) and _OPS.get(t[i]) in BINARY_TYPES:
            raise ParseError("chained binary connectives need parentheses")
        return binary(op, left, right), i
    return left, i


def _parse_term(t: list[str], i: int) -> tuple[Formula, int]:
    if i >= len(t):
        raise ParseError("unexpected end of input")
    tok = t[i]
    if _OPS.get(tok) == "not":
        arg, i = _parse_term(t, i + 1)
        return Not(arg), i
    if tok == "(":
        f, i = _parse_formula(t, i + 1)
        if i >= len(t) or t[i] != ")":
            raise ParseError("missing ')'")
        return f, i + 1
    if tok in ("0", "1"):
        return Const(tok == "1"), i + 1
    if re.fullmatch(r"[A-Za-z]\w*", tok):
        return Atom(tok), i + 1
    raise ParseError(f"unexpected token {tok!r}")


# --------------------------------------------------------------- enumeration


def enumerate_by_depth(atoms: Sequence[str] = DEFAULT_ATOMS, max_depth: int = 2,
                       ops: Sequence[str] = ("not", "and", "or", "imp")) -> list[list[Formula]]:
    """All formulas grouped by exact depth 0..max_depth.

    Counts with 3 atoms and all four connectives: 3, 30, 3270 (total 3303).
    Depth 3 exceeds 10^7 formulas; sample it with :func:`random_formula`.
    """
    levels: list[list[Formula]] = [[Atom(a) for a in atoms]]
    upto: list[Formula] = list(levels[0])
    for d in range(1, max_depth + 1):
        prev = levels[d - 1]
        prev_set = set(prev)
        level: list[Formula] = []
        if "not" in ops:
            level.extend(Not(f) for f in prev)
        for op in ops:
            if op == "not":
                continue
            for l in upto:
                for r in upto:
                    if l in prev_set or r in prev_set:
                        level.append(binary(op, l, r))
        levels.append(level)
        upto = upto + level
    return levels


def enumerate_formulas(atoms: Sequence[str] = DEFAULT_ATOMS, max_depth: int = 2,
                       ops: Sequence[str] = ("not", "and", "or", "imp")) -> list[Formula]:
    return [f for level in enumerate_by_depth(atoms, max_depth, ops) for f in level]


def random_formula(rng: random.Random, atoms: Sequence[str] = DEFAULT_ATOMS, depth_: int = 2,
                   ops: Sequence[str] = ("not", "and", "or", "imp"),
                   const_prob: float = 0.0) -> Formula:
    """Sample a formula of *exactly* the given depth.

    Each depth-0 leaf is a truth constant with probability ``const_prob``
    (default 0: no constants, and no extra random draws, so seeded output is
    identical to the constant-free sampler).
    """
    if depth_ == 0:
        if const_prob > 0 and rng.random() < const_prob:
            return Const(rng.random() < 0.5)
        return Atom(rng.choice(list(atoms)))
    op = rng.choice(list(ops))
    if op == "not":
        return Not(random_formula(rng, atoms, depth_ - 1, ops, const_prob))
    deep = random_formula(rng, atoms, depth_ - 1, ops, const_prob)
    shallow = random_formula(rng, atoms, rng.randint(0, depth_ - 1), ops, const_prob)
    l, r = (deep, shallow) if rng.random() < 0.5 else (shallow, deep)
    return binary(op, l, r)
