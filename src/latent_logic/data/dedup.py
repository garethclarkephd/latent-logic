"""Duplicate control shared by the generators.

Every generator emits no two records with the same ``input`` within one call.
:class:`Seen` is the set of inputs emitted so far; ``admit`` takes the inputs of
one unit (a record, or both members of a minimal pair) and accepts the unit only
if none of them has been seen and they are distinct from each other, so a pair is
kept whole or skipped whole.

A cell (a bounded part of the output, such as one ``(rung, order, k)`` of
``compose``) that cannot reach its requested size, because the item space is
small or the cell has used up its distinct items, gives up after
``STALL_LIMIT`` consecutive rejected draws, emits what it has and issues a
:class:`ShortfallWarning` carrying ``cell``, ``wanted`` and ``got``. Nothing
loops forever. The gate records these warnings per corpus.
"""

from __future__ import annotations

import warnings
from typing import Iterable

STALL_LIMIT = 5000
"""Consecutive rejected draws after which a cell stops trying."""


class ShortfallWarning(UserWarning):
    """A cell emitted fewer records (or pairs) than requested because it ran out of distinct items."""

    def __init__(self, cell: str, wanted: int, got: int, unit: str = "pairs"):
        super().__init__(f"shortfall in {cell}: wanted {wanted} {unit}, emitted {got}")
        self.cell, self.wanted, self.got, self.unit = cell, wanted, got, unit


def warn_shortfall(cell: str, wanted: int, got: int, unit: str = "pairs") -> None:
    warnings.warn(ShortfallWarning(cell, wanted, got, unit), stacklevel=3)


class Seen:
    """Inputs emitted so far in one generator call."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def admit(self, inputs: Iterable[str]) -> bool:
        """True (and the inputs are recorded) iff all are new and pairwise distinct."""
        inputs = list(inputs)
        if len(set(inputs)) < len(inputs) or any(i in self._seen for i in inputs):
            return False
        self._seen.update(inputs)
        return True

    def __contains__(self, item: str) -> bool:
        return item in self._seen

    def __len__(self) -> int:
        return len(self._seen)
