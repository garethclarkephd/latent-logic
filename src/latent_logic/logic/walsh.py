"""Walsh-Hadamard analysis of Boolean functions (EXP-1 section 10).

Conventions, fixed here and nowhere else:

* An assignment x in {0,1}^n is indexed by its bitmask ``m = sum_i x_i 2^i``,
  where bit i belongs to ``atoms[i]`` and 1 means true.
* Function values are +-1 with true -> +1.
* The character of S is chi_S(x) = (-1)^{sum_{i in S} x_i}, so chi_S is indexed
  by the same bitmask (bit i set iff ``atoms[i]`` is in S).
* Coefficients are f^(S) = 2^-n sum_x f(x) chi_S(x), so Parseval reads
  sum_S f^(S)^2 = 2^-n sum_x f(x)^2 (= 1 for a +-1 function).

``character_index`` is the only place the atom order is turned into bit
positions; everything else goes through it.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from .formula import Formula

Spectrum = Mapping[frozenset, float]


def _fwht(values: Sequence[float]) -> list[float]:
    """Unnormalised in-place butterfly Walsh-Hadamard transform."""
    a = [float(v) for v in values]
    n = len(a)
    if n == 0 or n & (n - 1):
        raise ValueError(f"length must be a power of two, got {n}")
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x, y = a[j], a[j + h]
                a[j], a[j + h] = x + y, x - y
        h *= 2
    return a


def walsh_transform(values: Sequence[float]) -> list[float]:
    """Fast WHT of a length-2^n vector, normalised by 2^-n. O(n 2^n)."""
    a = _fwht(values)
    scale = 1.0 / len(a)
    return [v * scale for v in a]


def inverse_walsh(coeffs: Sequence[float]) -> list[float]:
    """Inverse of :func:`walsh_transform`: f(x) = sum_S f^(S) chi_S(x)."""
    return _fwht(coeffs)


def character_index(S: frozenset[str], atoms: Sequence[str]) -> int:
    """Bitmask of S: bit i is set iff ``atoms[i]`` is in S.

    The same index addresses both the assignment x (bit i = value of
    ``atoms[i]``) and the character chi_S.
    """
    pos = {a: i for i, a in enumerate(atoms)}
    idx = 0
    for a in S:
        idx |= 1 << pos[a]  # KeyError on an atom outside ``atoms`` is intended
    return idx


def formula_spectrum(f: Formula, atoms: Sequence[str]) -> dict[frozenset[str], float]:
    """Dense Walsh spectrum of ``f`` over ``atoms``: one entry for each of the 2^n subsets.

    ``f`` may use only a subset of ``atoms``; the others then have zero
    coefficients wherever they appear. +-1 convention, true -> +1.
    """
    atoms = tuple(atoms)
    n = len(atoms)
    values = []
    for m in range(1 << n):
        a = {atoms[i]: bool((m >> i) & 1) for i in range(n)}
        values.append(1.0 if f.evaluate(a) else -1.0)
    coeffs = walsh_transform(values)
    spec: dict[frozenset[str], float] = {}
    for m in range(1 << n):
        spec[frozenset(atoms[i] for i in range(n) if (m >> i) & 1)] = coeffs[m]
    return spec


def fourier_degree(spec: Spectrum, eps: float = 1e-9) -> int:
    """Largest |S| with |f^(S)| > eps (0 for a constant)."""
    return max((len(S) for S, c in spec.items() if abs(c) > eps), default=0)


def degree_energies(spec: Spectrum) -> list[float]:
    """W^0 .. W^n with W^k = sum_{|S|=k} f^(S)^2, where n = the largest |S| in ``spec``."""
    n = max((len(S) for S in spec), default=0)
    out = [0.0] * (n + 1)
    for S, c in spec.items():
        out[len(S)] += c * c
    return out


def spectral_entropy(spec: Spectrum) -> float:
    """Shannon entropy of the energy distribution f^(S)^2 / sum f^2, normalised to [0, 1].

    The normaliser is log2 of the number of entries in ``spec`` (2^n for a
    dense spectrum), so a single character scores 0 and a flat spectrum
    scores 1. A zero function or a one-entry spectrum scores 0.
    """
    total = sum(c * c for c in spec.values())
    if total <= 0.0 or len(spec) < 2:
        return 0.0
    h = 0.0
    for c in spec.values():
        p = c * c / total
        if p > 0.0:
            h -= p * math.log2(p)
    return min(1.0, max(0.0, h / math.log2(len(spec))))
