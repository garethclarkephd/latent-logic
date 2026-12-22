"""Surface style of the sign that separates premises from a conclusion.

``logic.formula.STYLES`` covers the connectives; the entailment sign is a data
token, so it lives here. ``ascii`` records are pure ASCII: ``~ & | ->`` and ``|-``.
"""

from __future__ import annotations

TURNSTILE = "⊢"
TURNSTILES = {"symbolic": TURNSTILE, "ascii": "|-"}


def turnstile(style: str = "symbolic") -> str:
    """``⊢``, or ``|-`` in ascii style."""
    return TURNSTILES.get(style, TURNSTILE)
