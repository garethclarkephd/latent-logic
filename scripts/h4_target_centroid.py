"""How far does the target's Walsh degree climb with formula depth? (Tier 1 ledger spec issue 8, EXP-1 H4.)

    py scripts/h4_target_centroid.py

Population: every depth 1-2 formula over p q r s t plus 2,000 random formulas at each of
depth 3 and 4 (seed 0), as the evaluate corpus is built before negation pairing and cell
balancing. Negation pairing leaves energies unchanged. Cell balancing changes the mix and is
not applied here. Reports, by depth, the degree centroid sum_k k W^k of the target function,
Spearman correlations of depth with centroid and with Fourier degree, and a crude ground-truth
settle level: the lowest height at which some subformula already has the root's centroid.
"""

from __future__ import annotations

import random
import statistics as st

from latent_logic.logic.formula import Atom, Const, Not, depth, enumerate_formulas, random_formula
from latent_logic.logic.walsh import degree_energies, formula_spectrum, fourier_degree

ATOMS = ("p", "q", "r", "s", "t")


def centroid(f) -> float:
    e = degree_energies(formula_spectrum(f, ATOMS))
    return sum(k * w for k, w in enumerate(e)) / sum(e)


def subformulas(f) -> list:
    if isinstance(f, (Atom, Const)):
        return [f]
    if isinstance(f, Not):
        return [f] + subformulas(f.arg)
    return [f] + subformulas(f.left) + subformulas(f.right)


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = _rank(a), _rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den


def population() -> list[tuple[int, float, int, int]]:
    """``(depth, target centroid, Fourier degree, settle level)`` for every formula of the population."""
    forms = [f for f in enumerate_formulas(ATOMS, max_depth=2) if depth(f) >= 1]
    rng = random.Random(0)
    for d in (3, 4):
        forms += [random_formula(rng, ATOMS, depth_=d) for _ in range(2000)]
    rows = []
    for f in forms:
        c = centroid(f)
        settle = min(depth(g) for g in subformulas(f) if abs(centroid(g) - c) < 1e-9)
        rows.append((depth(f), c, fourier_degree(formula_spectrum(f, ATOMS)), settle))
    return rows


def stats(rows: list[tuple[int, float, int, int]]) -> dict:
    """The population statistics T1-D6 (c) prints beside the H4 reading (and ``main`` prints alone)."""
    by_depth = []
    for d in sorted({r[0] for r in rows}):
        sel = [r for r in rows if r[0] == d]
        cs = [r[1] for r in sel]
        by_depth.append({"depth": d, "n": len(sel), "mean": st.mean(cs), "median": st.median(cs),
                         "share_le_1": sum(c <= 1 + 1e-9 for c in cs) / len(cs),
                         "share_reached_below": sum(r[3] < d for r in sel) / len(sel)})
    D = [r[0] for r in rows]
    return {"n": len(rows), "by_depth": by_depth,
            "spearman_centroid": spearman(D, [r[1] for r in rows]),
            "spearman_degree": spearman(D, [r[2] for r in rows]),
            "spearman_settle": spearman(D, [r[3] for r in rows])}


def main() -> None:
    s = stats(population())
    print(f"n formulas: {s['n']}")
    print("| depth | n | mean centroid | median | share with centroid <= 1.0 | root centroid already reached below the root |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in s["by_depth"]:
        print(f"| {r['depth']} | {r['n']} | {r['mean']:.3f} | {r['median']:.3f} | "
              f"{r['share_le_1']:.3f} | {r['share_reached_below']:.3f} |")
    print(f"Spearman(depth, centroid) = {s['spearman_centroid']:.3f}")
    print(f"Spearman(depth, Fourier degree) = {s['spearman_degree']:.3f}")
    print(f"Spearman(depth, ground-truth settle level) = {s['spearman_settle']:.3f}")


if __name__ == "__main__":
    main()
