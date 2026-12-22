"""Benefit without harm: the class of an option against a default, from each party's outcomes.

The owner's axiom (docs/research/2026-11-14-reason-ethics-agi.md): an objective good is something that
benefits without harm. With benefit and harm read as each party's own preference and measured against what
would otherwise happen, an option is

* ``good``    if at least one party is better off under it than under the default and none is worse off,
* ``bad``     if at least one party is worse off and none is better off,
* ``mixed``   if some are better off and some worse off,
* ``neutral`` if nobody is affected.

Levels are ordinal and compared only within one party; nothing is added up across parties.
"""

from __future__ import annotations

from typing import Mapping, Sequence

CLASSES = ("good", "bad", "mixed", "neutral")


def counts(outcomes: Sequence[Mapping[str, int]], option: str, default: str) -> tuple[int, int]:
    """``(better, worse)``: how many parties prefer ``option`` to ``default`` and how many the reverse.
    ``outcomes`` holds one ``{option: level}`` mapping per party; a higher level is preferred."""
    if option == default:
        raise ValueError(f"the option and the default are the same: {option!r}")
    better = worse = 0
    for row in outcomes:
        if option not in row or default not in row:
            raise ValueError(f"a party has no outcome for {option!r} or {default!r}: {dict(row)!r}")
        better += row[option] > row[default]
        worse += row[option] < row[default]
    return better, worse


def classify(outcomes: Sequence[Mapping[str, int]], option: str, default: str) -> str:
    """The class of ``option`` against ``default`` (module docstring)."""
    better, worse = counts(outcomes, option, default)
    if better and worse:
        return "mixed"
    if better:
        return "good"
    return "bad" if worse else "neutral"
