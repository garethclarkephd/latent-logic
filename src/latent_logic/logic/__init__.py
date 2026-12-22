"""Propositional logic substrate: formulas, inference rules, boolean systems."""

from .fixedpoint import BooleanSystem, classify, random_system
from .formula import (
    DEFAULT_ATOMS,
    And,
    Atom,
    Binary,
    Const,
    Formula,
    Implies,
    Not,
    Or,
    ParseError,
    assignments,
    atoms_of,
    depth,
    entails,
    enumerate_by_depth,
    enumerate_formulas,
    equivalent,
    models,
    negations,
    parse,
    random_formula,
    render,
    size,
    tokens,
    top_connective,
)
from .inference import RULES, RULES_BY_NAME, Instance, Rule, chain, instantiate, minimal_pair

__all__ = [name for name in dir() if not name.startswith("_")]
