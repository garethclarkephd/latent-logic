import math
import random

import pytest

from latent_logic.logic.formula import And, Atom, Not, Or, atoms_of, random_formula
from latent_logic.logic.walsh import (
    character_index,
    degree_energies,
    formula_spectrum,
    fourier_degree,
    inverse_walsh,
    spectral_entropy,
    walsh_transform,
)

ATOMS5 = ("p", "q", "r", "s", "t")


def xor(a, b):
    """XOR from the grammar's own connectives."""
    return And(Or(a, b), Not(And(a, b)))


def truth_vector(f, atoms):
    """±1 values (true -> +1) in bitmask order: bit i of the index is atoms[i]."""
    n = len(atoms)
    out = []
    for m in range(2**n):
        a = {atoms[i]: bool((m >> i) & 1) for i in range(n)}
        out.append(1.0 if f.evaluate(a) else -1.0)
    return out


def nonzero(spec, eps=1e-9):
    return {S: c for S, c in spec.items() if abs(c) > eps}


def test_round_trip_on_1000_random_formulas():
    rng = random.Random(12345)
    for _ in range(1000):
        f = random_formula(rng, ATOMS5, rng.randint(0, 4))
        values = truth_vector(f, ATOMS5)
        spec = formula_spectrum(f, ATOMS5)
        # dense spectrum, one entry per subset of atoms
        assert len(spec) == 2**5
        coeffs = [0.0] * 32
        for S, c in spec.items():
            coeffs[character_index(S, ATOMS5)] = c
        assert coeffs == walsh_transform(values)
        back = inverse_walsh(coeffs)
        assert all(abs(a - b) < 1e-9 for a, b in zip(back, values))


def test_character_index_bitmask_order():
    atoms = ("p", "q", "r")
    assert character_index(frozenset(), atoms) == 0
    assert character_index(frozenset({"p"}), atoms) == 1
    assert character_index(frozenset({"q"}), atoms) == 2
    assert character_index(frozenset({"r"}), atoms) == 4
    assert character_index(frozenset({"p", "r"}), atoms) == 5
    assert character_index(frozenset(atoms), atoms) == 7


def test_single_atom_is_a_degree_one_character():
    # f(x) = +1 iff p true; in the ±1 output convention with chi_{p}(x) = (-1)^{x_p}
    # (x_p = 1 for true) that is f = -chi_{p}
    spec = formula_spectrum(Atom("q"), ATOMS5)
    assert nonzero(spec) == {frozenset({"q"}): pytest.approx(-1.0)}


def test_parity_has_exactly_one_nonzero_coefficient():
    p, q, r = Atom("p"), Atom("q"), Atom("r")
    spec2 = formula_spectrum(xor(p, q), ("p", "q"))
    nz = nonzero(spec2)
    assert list(nz) == [frozenset({"p", "q"})] and abs(nz[frozenset({"p", "q"})]) == pytest.approx(1.0)

    spec3 = formula_spectrum(xor(xor(p, q), r), ("p", "q", "r"))
    nz = nonzero(spec3)
    assert list(nz) == [frozenset({"p", "q", "r"})] and abs(nz[frozenset({"p", "q", "r"})]) == pytest.approx(1.0)
    assert fourier_degree(spec3) == 3
    assert spectral_entropy(spec3) == pytest.approx(0.0)

    # non-adjacent atoms pin the atom-to-bit order; XOR is +1 when false, so its coefficient is -1
    spec_pr = formula_spectrum(xor(p, r), ("p", "q", "r"))
    assert nonzero(spec_pr) == {frozenset({"p", "r"}): pytest.approx(-1.0)}


def test_constants_have_only_the_empty_character():
    p = Atom("p")
    top = formula_spectrum(Or(p, Not(p)), ("p", "q", "r"))
    bot = formula_spectrum(And(p, Not(p)), ("p", "q", "r"))
    assert nonzero(top) == {frozenset(): pytest.approx(1.0)}
    assert nonzero(bot) == {frozenset(): pytest.approx(-1.0)}
    assert fourier_degree(top) == 0
    assert degree_energies(top) == pytest.approx([1.0, 0.0, 0.0, 0.0])


def test_parseval_and_degree_bounds():
    rng = random.Random(7)
    for _ in range(300):
        f = random_formula(rng, ATOMS5, rng.randint(0, 4))
        spec = formula_spectrum(f, ATOMS5)
        energies = degree_energies(spec)
        assert len(energies) == 6
        assert sum(c * c for c in spec.values()) == pytest.approx(1.0)  # ±1 function
        assert sum(energies) == pytest.approx(1.0)
        n_used = len(atoms_of(f))
        assert fourier_degree(spec) <= n_used
        h = spectral_entropy(spec)
        assert 0.0 <= h <= 1.0 + 1e-12



def test_and_spreads_energy_and_entropy_is_normalised():
    p, q = Atom("p"), Atom("q")
    spec = formula_spectrum(And(p, q), ("p", "q"))
    # AND on two atoms: all four coefficients have magnitude 1/2
    assert all(abs(abs(c) - 0.5) < 1e-12 for c in spec.values())
    assert spectral_entropy(spec) == pytest.approx(1.0)
    assert degree_energies(spec) == pytest.approx([0.25, 0.5, 0.25])


def test_walsh_transform_is_normalised_and_self_consistent():
    # constant +1 -> coefficient 1 at index 0
    assert walsh_transform([1.0] * 8) == [1.0] + [0.0] * 7
    with pytest.raises(ValueError):
        walsh_transform([1.0, 2.0, 3.0])


def test_unused_atoms_do_not_leak():
    # a formula on p only, over 4 atoms: spectrum supported on subsets of {p}
    spec = formula_spectrum(Not(Atom("p")), ("p", "q", "r", "s"))
    assert set(nonzero(spec)) == {frozenset({"p"})}
    assert math.isclose(spec[frozenset({"p"})], 1.0)


# ------------------------------------------------------- evaluate records (5 atoms)

from collections import Counter  # noqa: E402

from latent_logic.data.splits import formula_split  # noqa: E402
from latent_logic.data.tasks import (  # noqa: E402
    evaluate_formula_count,
    evaluate_pair_count,
    evaluate_record_count,
)
from latent_logic.data.tasks import evaluate_records as _evaluate_records  # noqa: E402
from latent_logic.logic.formula import enumerate_formulas, parse, render  # noqa: E402


def evaluate_records(**kwargs):
    """The paired enumeration itself (``balance_cells=False``): the tests in this file check pairing, counts, splits
    and spectra over every assignment. The D5 cell balance, which drops pair-assignments, has its own tests in
    ``tests/test_tasks.py`` (``test_evaluate_cells_are_balanced*``)."""
    return _evaluate_records(**{"balance_cells": False, **kwargs})


def _assignment_mask(rec, atoms):
    toks = rec["input"].split()
    vals = toks[toks.index(";") + 1:]
    got = {vals[i]: vals[i + 2] == "1" for i in range(0, len(vals), 3)}
    return sum(1 << i for i, a in enumerate(atoms) if got[a])


def _label_from_spectrum(spec, x):
    return sum(c * (-1) ** bin(S & x).count("1") for S, c in enumerate(spec))


def test_five_atom_depth_two_formula_and_record_counts():
    # EXP-1 section 3 says 21,765 formulas and 696,480 records; the enumerator agrees.
    assert len(enumerate_formulas(ATOMS5, 2)) == 21_765
    assert evaluate_formula_count(5, 2) == 21_765
    assert evaluate_formula_count(5, 2) * 2**5 == 696_480
    # the closed-form estimate (used to refuse oversized requests without enumerating) matches the enumerator
    for n, d, ops in [(3, 2, ("not", "and", "or", "imp")), (5, 1, ("not", "and", "or", "imp")),
                      (5, 2, ("and", "or", "imp")), (4, 2, ("not", "and")), (3, 3, ("and",)), (2, 2, ("not",))]:
        assert evaluate_formula_count(n, d, ops) == len(enumerate_formulas(ATOMS5[:n], d, ops)), (n, d, ops)


def test_default_evaluate_is_five_atoms():
    recs = list(evaluate_records(max_depth=1))
    # negation-paired: 85 base formulas, 5 of them (not p, ...) the negative member of an atom's pair -> 80 pairs
    assert len(recs) == evaluate_record_count(5, 1) == 2 * 80 * 32 == 5120
    assert all(r["task"] == "evaluate" for r in recs)
    toks = recs[0]["input"].split()
    assert toks[toks.index(";") + 1:] == ["p", "=", "0", "q", "=", "0", "r", "=", "0", "s", "=", "0", "t", "=", "0"]


def test_exhaustive_enumeration_above_depth_two_is_refused_before_enumerating():
    with pytest.raises(ValueError, match="sample_depths"):
        next(evaluate_records(max_depth=3))  # ~18M records at 5 atoms; must fail instantly, not allocate
    with pytest.raises(ValueError, match="sample_depths"):
        next(evaluate_records(max_depth=3, atoms=("p", "q", "r")))  # ~10^7 formulas at 3 atoms too
    assert next(evaluate_records(max_depth=2, atoms=("p", "q", "r")))["id"]  # 26K records are fine


@pytest.fixture(scope="module")
def mixed_records():
    """Exhaustive depth <= 1 plus 60 sampled formulas at each of depths 3 and 4."""
    return list(evaluate_records(max_depth=1, sample_depths=(3, 4), n_per_sampled_depth=60, seed=11))


def test_sampled_depths_add_exact_depth_distinct_length_filtered_formulas(mixed_records):
    formulas = {}
    for r in mixed_records:
        formulas.setdefault(r["meta"]["formula"], []).append(r)
        assert len(r["input"].split()) <= 64
    assert all(len(rs) == 32 for rs in formulas.values())  # every formula once, all assignments
    by_depth = Counter(rs[0]["meta"]["depth"] for rs in formulas.values() if rs[0]["meta"]["pair_role"] == "pos")
    assert by_depth == {0: 5, 1: 75, 3: 60, 4: 60}  # positive members (a pair's negative member is one level deeper)
    assert Counter(rs[0]["meta"]["pair_depth"] for rs in formulas.values() if rs[0]["meta"]["pair_role"] == "pos")         == {0: 5, 1: 75, 3: 60, 4: 60}
    # tighter token budget: drawn formulas are resampled until they fit, still n of each
    tight = list(evaluate_records(max_depth=None, sample_depths=(4,), n_per_sampled_depth=30, max_tokens=36, seed=2))
    assert len(tight) == 2 * 30 * 32 and all(len(r["input"].split()) <= 36 for r in tight)


def test_walsh_meta_parseval_degree_and_label_agree_on_every_record(mixed_records):
    for r in mixed_records:
        m = r["meta"]
        spec = m["walsh_spectrum"]
        assert len(spec) == 32
        assert sum(c * c for c in spec) == pytest.approx(1.0)  # Parseval for a +-1 function
        f = parse(m["formula"])
        assert render(f) == m["formula"]
        assert m["n_atoms_used"] == len(atoms_of(f))
        assert m["fourier_degree"] <= m["n_atoms_used"]
        assert 0.0 <= m["spectral_entropy"] <= 1.0 + 1e-12
        assert m["label_shuffled"] is False
        # the stored spectrum reproduces this record's label at this record's assignment (bitmask order)
        value = _label_from_spectrum(spec, _assignment_mask(r, ATOMS5))
        assert value == pytest.approx(1.0 if r["target"] == "1" else -1.0)
        assert m["depth_parallel"] == m["depth"] == m["min_steps"]


def test_walsh_meta_matches_walsh_module_and_is_shared_per_formula(mixed_records):
    seen = {}
    for r in mixed_records:
        m = r["meta"]
        spec = formula_spectrum(parse(m["formula"]), ATOMS5)
        dense = [spec[S] for S in sorted(spec, key=lambda S: character_index(S, ATOMS5))]
        assert m["walsh_spectrum"] == pytest.approx(dense)
        assert m["fourier_degree"] == fourier_degree(spec)
        assert m["spectral_entropy"] == pytest.approx(spectral_entropy(spec))
        seen.setdefault(m["formula"], set()).add(id(m["walsh_spectrum"]))
    assert all(len(ids) == 1 for ids in seen.values())  # computed once, shared by the 32 records


def test_evaluate_pos_has_no_negation_token():
    ops = ("and", "or", "imp")
    recs = list(evaluate_records(max_depth=2, atoms=("p", "q", "r"), ops=ops))
    assert recs and len(recs) == evaluate_formula_count(3, 2, ops) * 8
    assert all(r["task"] == "evaluate_pos" and r["id"].startswith("evaluate_pos-") for r in recs)
    assert not any("¬" in r["input"].split() for r in recs)
    assert all(r["meta"]["negations"] == 0 for r in recs)
    for r in recs[::37]:  # labels still semantic
        toks = r["input"].split()
        f = parse(toks[: toks.index(";")])
        a = {toks[i]: toks[i + 2] == "1" for i in range(toks.index(";") + 1, len(toks), 3)}
        assert (r["target"] == "1") == f.evaluate(a)
    sampled = list(evaluate_records(max_depth=None, sample_depths=(3,), n_per_sampled_depth=20, ops=ops))
    assert sampled and not any("¬" in r["input"].split() for r in sampled)
    assert all(r["task"] == "evaluate_pos" for r in sampled)


def test_unknown_ops_rejected():
    with pytest.raises(ValueError):
        next(evaluate_records(max_depth=1, ops=("and", "xor")))


def test_shuffle_labels_is_deterministic_per_formula_and_flagged():
    kw = dict(max_depth=1, sample_depths=(3,), n_per_sampled_depth=15, seed=5)
    plain = list(evaluate_records(**kw))
    a = list(evaluate_records(shuffle_labels=True, **kw))
    b = list(evaluate_records(shuffle_labels=True, **kw))
    assert [r["target"] for r in a] == [r["target"] for r in b]  # deterministic
    assert [r["input"] for r in a] == [r["input"] for r in plain]  # same items, same order
    assert all(r["meta"]["label_shuffled"] is True for r in a)
    assert all(r["meta"]["label_shuffled"] is False for r in plain)
    flipped = sum(x["target"] != y["target"] for x, y in zip(plain, a))
    assert flipped > 0.2 * len(plain)
    by_f = {}
    for x, y in zip(plain, a):
        by_f.setdefault(x["meta"]["formula"], []).append((x["target"], y["target"]))
    for f, pairs in by_f.items():  # a permutation of the formula's own 32 values: the number of true labels is kept
        assert sorted(p for p, _ in pairs) == sorted(s for _, s in pairs), f
    # the spectrum describes the labels actually served: Parseval holds and it reproduces them
    for r in a[::13]:
        spec = r["meta"]["walsh_spectrum"]
        assert sum(c * c for c in spec) == pytest.approx(1.0)
        value = _label_from_spectrum(spec, _assignment_mask(r, ATOMS5))
        assert value == pytest.approx(1.0 if r["target"] == "1" else -1.0)
    for x, y in zip(plain, a):
        assert x["meta"]["formula"] == y["meta"]["formula"] and x["meta"]["depth"] == y["meta"]["depth"]


# ------------------------------------------------------------------ formula_split


def test_formula_split_is_disjoint_and_keeps_all_assignments(mixed_records):
    train, test = formula_split(mixed_records, test_fraction=0.2, seed=3)
    f_train = {r["meta"]["formula"] for r in train}
    f_test = {r["meta"]["formula"] for r in test}
    assert f_train and f_test and not (f_train & f_test)
    assert len(train) + len(test) == len(mixed_records)
    assert set(Counter(r["meta"]["formula"] for r in test).values()) == {2**5}  # EXP-1 acceptance 3
    assert set(Counter(r["meta"]["formula"] for r in train).values()) == {2**5}
    pairs = lambda rs: {r["meta"]["pair_id"] for r in rs}  # noqa: E731
    assert not (pairs(train) & pairs(test))  # a formula and its negation are never separated
    assert len(pairs(test)) == round(0.2 * (len(pairs(train)) + len(pairs(test))))


def test_formula_split_stratifies_by_top_and_negations_and_is_seeded():
    recs = list(evaluate_records(max_depth=2, atoms=("p", "q", "r")))
    key = lambda r: (r["meta"]["top"], r["meta"]["negations"])  # noqa: E731
    train, test = formula_split(recs, 0.2, seed=0)
    n_all = Counter()
    for r in recs[::16]:  # one record per pair (positive member first, 8 assignments each, then the negative)
        assert r["meta"]["pair_role"] == "pos"
        n_all[key(r)] += 1
    n_test = Counter(key(r) for r in test[::16])  # strata are those of the pair's positive member
    assert len(test) % 16 == 0 and sum(n_test.values()) == round(0.2 * sum(n_all.values()))
    for k, total in n_all.items():
        # largest-remainder allocation: each stratum's test count is within 1 of its fair share
        assert abs(n_test.get(k, 0) - 0.2 * total) < 1.0 + 1e-9, (k, total, n_test.get(k, 0))
    again = formula_split(recs, 0.2, seed=0)
    assert [r["id"] for r in again[1]] == [r["id"] for r in test]
    other = formula_split(recs, 0.2, seed=1)
    assert {r["meta"]["formula"] for r in other[1]} != {r["meta"]["formula"] for r in test}
    ids = [r["id"] for r in train]
    assert ids == sorted(ids)  # original order preserved


def test_formula_split_without_stratification_and_validation():
    recs = list(evaluate_records(max_depth=1, atoms=("p", "q")))
    train, test = formula_split(recs, 0.25, stratify=(), seed=1)
    assert not ({r["meta"]["formula"] for r in train} & {r["meta"]["formula"] for r in test})
    assert set(Counter(r["meta"]["formula"] for r in test).values()) == {4}
    with pytest.raises(ValueError):
        formula_split(recs, 1.5)
    with pytest.raises(KeyError):
        formula_split(recs, 0.2, stratify=("no_such_field",))


def test_five_atom_depth_two_generates_1387840_records():
    """The generator itself (not only the enumerator): bounded, one pass, no materialisation.
    21,765 base formulas -> 21,685 negation pairs (80 base formulas are the negative member of an atom's or a
    depth-1 binary's pair) = 43,370 formulas x 32 = 1,387,840 records."""
    n = 0
    formulas = set()
    true = 0
    for r in evaluate_records(max_depth=2):
        n += 1
        true += r["target"] == "1"
        if n % 32 == 1:
            formulas.add(r["meta"]["formula"])
    assert n == 1_387_840 == evaluate_record_count(5, 2)
    assert len(formulas) == 43_370 == 2 * evaluate_pair_count(5, 2) and evaluate_pair_count(5, 2) == 21_685
    assert true * 2 == n  # exactly 50% true


# ------------------------------------------------------------------ function_key and function_split


def test_function_key_is_the_truth_table_in_assignment_index_order(mixed_records):
    for r in mixed_records[::7]:
        key = r["meta"]["function_key"]
        assert len(key) == 32 and set(key) <= {"0", "1"}
        # character m is the label at the assignment with bitmask m (walsh.character_index order)
        assert key[_assignment_mask(r, ATOMS5)] == r["target"]
        assert key == "".join("1" if _label_from_spectrum(r["meta"]["walsh_spectrum"], m) > 0 else "0"
                              for m in range(32))
    by_formula = {}
    for r in mixed_records:
        by_formula.setdefault(r["meta"]["formula"], set()).add(r["meta"]["function_key"])
    assert all(len(keys) == 1 for keys in by_formula.values())  # one key per formula
    # syntactically different formulas computing one function share a key
    by_key = {}
    for f, keys in by_formula.items():
        by_key.setdefault(next(iter(keys)), []).append(f)
    assert any(len(fs) > 1 for fs in by_key.values()), "depth <= 1 over 5 atoms has p and (p ∧ p)"
    assert by_key["".join("1" if (m & 1) else "0" for m in range(32))] >= ["p"]


def test_function_key_describes_the_shuffled_labels_under_the_control():
    kw = dict(max_depth=1, atoms=("p", "q", "r"))
    plain = list(evaluate_records(**kw))
    shuffled = list(evaluate_records(shuffle_labels=True, **kw))
    for r in shuffled:
        assert len(r["meta"]["function_key"]) == 8
    by = {}
    for r in shuffled:
        by.setdefault(r["meta"]["formula"], {})[_assignment_mask(r, ("p", "q", "r"))] = r["target"]
    for r in shuffled:
        key = r["meta"]["function_key"]
        assert key == "".join(by[r["meta"]["formula"]][m] for m in range(8))
    assert any(a["meta"]["function_key"] != b["meta"]["function_key"] for a, b in zip(plain, shuffled))


def test_function_split_leaves_no_function_on_both_sides(mixed_records):
    from latent_logic.data.splits import function_split

    # the plain group holdout; the D5-addendum defaults (constants pinned to train, train cells re-balanced)
    # have their own test in tests/test_tasks.py
    plain = dict(constants_in_train=False, rebalance_train_cells=False)
    train, test = function_split(mixed_records, test_fraction=0.2, seed=3, **plain)
    k_train = {r["meta"]["function_key"] for r in train}
    k_test = {r["meta"]["function_key"] for r in test}
    assert k_train and k_test and not (k_train & k_test)
    f_train = {r["meta"]["formula"] for r in train}
    f_test = {r["meta"]["formula"] for r in test}
    assert not (f_train & f_test)  # implied, but it is the formula-split guarantee too
    assert len(train) + len(test) == len(mixed_records)
    # every held-out formula arrives whole, as does every training formula (EXP-1 acceptance 3)
    assert set(Counter(r["meta"]["formula"] for r in test).values()) == {2**5}
    assert set(Counter(r["meta"]["formula"] for r in train).values()) == {2**5}
    # all formulas computing a held-out function are held out
    held = {r["meta"]["formula"] for r in mixed_records if r["meta"]["function_key"] in k_test}
    assert held == f_test
    # the fraction is measured in records and lands close to the target
    assert abs(len(test) / len(mixed_records) - 0.2) < 0.03
    ids = [r["id"] for r in train]
    assert ids == sorted(ids)  # input order preserved
    again = function_split(mixed_records, test_fraction=0.2, seed=3, **plain)
    assert [r["id"] for r in again[1]] == [r["id"] for r in test]
    other = function_split(mixed_records, test_fraction=0.2, seed=4, **plain)
    assert {r["meta"]["function_key"] for r in other[1]} != k_test


def test_group_split_generic_and_validation():
    from latent_logic.data.splits import group_split

    recs = list(evaluate_records(max_depth=1, atoms=("p", "q")))
    train, test = group_split(recs, "top", test_fraction=0.4, seed=0)
    assert not ({r["meta"]["top"] for r in train} & {r["meta"]["top"] for r in test})
    # a group too big for the room left is skipped, never split
    train, test = group_split(recs, "formula", test_fraction=0.25, seed=2)
    assert set(Counter(r["meta"]["formula"] for r in test).values()) == {4}
    assert len(test) == round(0.25 * len(recs))
    with pytest.raises(ValueError):
        group_split(recs, "no_such_field")
    with pytest.raises(ValueError):
        group_split(recs, "formula", test_fraction=0.0)
    train, test = group_split(recs, "top", test_fraction=0.01, seed=0)
    assert test  # the first group is always taken, so the test side is not empty


# ------------------------------------------------------------------ negation pairing (owner decision D1)

from latent_logic.data.shortcut import mutual_information  # noqa: E402
from latent_logic.data.splits import function_split, threshold_split  # noqa: E402
from latent_logic.logic.formula import depth as formula_depth  # noqa: E402
from latent_logic.logic.formula import top_connective  # noqa: E402

ATOMS3 = ("p", "q", "r")


@pytest.fixture(scope="module")
def paired3():
    """Exhaustive depth <= 2 over 3 atoms: 3,273 pairs = 6,546 formulas = 52,368 records."""
    return list(evaluate_records(max_depth=2, atoms=ATOMS3))


def _by_pair(recs):
    out = {}
    for r in recs:
        out.setdefault(r["meta"]["pair_id"], []).append(r)
    return out


def _leading_not(formula_text):
    """Number of negations at the root of the parsed formula (``¬ ( a ∧ b ) → c`` has none: its root is →)."""
    k, f = 0, parse(formula_text)
    while isinstance(f, Not):
        f, k = f.arg, k + 1
    return k


def _complement(key):
    return "".join("1" if c == "0" else "0" for c in key)


def test_exhaustive_corpus_is_exactly_half_true_overall_and_per_assignment(paired3):
    assert len(paired3) == 52_368 == evaluate_record_count(3, 2)
    assert sum(r["target"] == "1" for r in paired3) * 2 == len(paired3)
    per_mask = Counter()
    seen_mask = Counter()
    for r in paired3:
        m = _assignment_mask(r, ATOMS3)
        seen_mask[m] += 1
        per_mask[m] += r["target"] == "1"
    assert set(seen_mask) == set(range(8))
    assert all(per_mask[m] * 2 == seen_mask[m] for m in range(8))  # 50% at every assignment index


def test_each_pair_has_complementary_labels_on_every_assignment(paired3):
    pairs = _by_pair(paired3)
    assert len(pairs) == 3273 == evaluate_pair_count(3, 2)
    for pid, rs in pairs.items():
        assert len(rs) == 2 * 8
        pos = {_assignment_mask(r, ATOMS3): r["target"] for r in rs if r["meta"]["pair_role"] == "pos"}
        neg = {_assignment_mask(r, ATOMS3): r["target"] for r in rs if r["meta"]["pair_role"] == "neg"}
        assert set(pos) == set(neg) == set(range(8))
        assert all(pos[m] != neg[m] for m in range(8)), pid
        # semantic, not templated: the negative member really is the negation of the positive one
        (fp,) = {r["meta"]["formula"] for r in rs if r["meta"]["pair_role"] == "pos"}
        (fn,) = {r["meta"]["formula"] for r in rs if r["meta"]["pair_role"] == "neg"}
        assert parse(fn) == Not(parse(fp))
        assert len({r["meta"]["pair_depth"] for r in rs}) == 1


def test_canonical_rule_every_formula_in_exactly_one_pair_and_closure_under_one_negation(paired3):
    pairs = _by_pair(paired3)
    owner = {}
    for pid, rs in pairs.items():
        for f in {r["meta"]["formula"] for r in rs}:
            assert f not in owner, f  # no formula twice, so none in two pairs
            owner[f] = pid
        (p,) = {r["meta"]["formula"] for r in rs if r["meta"]["pair_role"] == "pos"}
        (n,) = {r["meta"]["formula"] for r in rs if r["meta"]["pair_role"] == "neg"}
        assert _leading_not(p) % 2 == 0 and _leading_not(n) % 2 == 1  # parity rule
        assert parse(n) == Not(parse(p))
    base = {render(f) for f in enumerate_formulas(ATOMS3, 2)}
    assert base <= set(owner)  # every enumerated formula is in the corpus ...
    assert set(owner) - base  # ... and the closure adds the negations that exceed depth 2
    assert "¬ ¬ ¬ p" in owner and "¬ ¬ p" in owner and "¬ p" in owner and "p" in owner
    assert owner["p"] == owner["¬ p"] != owner["¬ ¬ p"] == owner["¬ ¬ ¬ p"]
    meta_of = {r["meta"]["formula"]: r["meta"] for rs in pairs.values() for r in rs}
    assert meta_of["¬ ¬ ¬ p"]["depth"] == 3 and meta_of["¬ ¬ ¬ p"]["pair_depth"] == 2
    assert meta_of["¬ ¬ p"]["depth"] == meta_of["¬ ¬ p"]["pair_depth"] == 2
    assert meta_of["¬ p"]["depth"] == 1 and meta_of["¬ p"]["pair_depth"] == 0
    # a binary at the top level is bracketed under the added negation
    assert "¬ ( p ∧ q )" in owner and owner["p ∧ q"] == owner["¬ ( p ∧ q )"]


def test_pair_count_matches_the_enumerator():
    full = ("not", "and", "or", "imp")
    for n, d, ops in [(3, 2, full), (3, 3, ("not", "and")), (2, 4, ("not",)), (5, 0, full), (5, 1, full),
                      (2, 3, full)]:
        expected = sum(1 for f in enumerate_formulas(ATOMS5[:n], d, ops) if _leading_not(render(f)) % 2 == 0)
        assert evaluate_pair_count(n, d, ops) == expected, (n, d, ops)
    assert evaluate_pair_count(5, 2) == 21_685 and evaluate_record_count(5, 2) == 1_387_840
    with pytest.raises(ValueError, match="unpaired"):
        evaluate_pair_count(3, 2, ("and", "or"))
    assert evaluate_record_count(3, 2, ("and", "or", "imp")) == evaluate_formula_count(3, 2, ("and", "or", "imp")) * 8


def test_no_duplicate_inputs_in_the_paired_corpus(paired3, mixed_records):
    from latent_logic.data.dedup import Seen

    for recs in (paired3, mixed_records):
        seen = Seen()
        assert all(seen.admit([r["input"]]) for r in recs)
        assert len({r["id"] for r in recs}) == len(recs)


def _base_features():
    """Formula-level features of the pair's positive member, recomputed from the record's own input."""
    def base_formula(r):  # the negative member is Not(base): strip that one negation
        f = parse(r["meta"]["formula"])
        return f.arg if r["meta"]["pair_role"] == "neg" else f

    def formula_tokens(r):
        return render(base_formula(r)).split()  # the base member as rendered on its own (no added brackets)

    return {
        "length excluding the leading negation": lambda r: len(formula_tokens(r)),
        "atom set": lambda r: frozenset(t for t in formula_tokens(r) if t in ATOMS5),
        "top connective of the base member": lambda r: top_connective(base_formula(r)),
        "depth of the base member": lambda r: formula_depth(base_formula(r)),
        "pair_depth": lambda r: r["meta"]["pair_depth"],
    }


def test_formula_level_features_carry_no_information_about_the_label(paired3, mixed_records):
    """f and not-f share every one of these features and have opposite labels at every assignment, so the label is
    independent of them by construction: the plug-in MI is exactly 0, the shuffle-corrected MI is the (negative)
    estimator bias."""
    for recs in (paired3, mixed_records):
        for name, feature in _base_features().items():
            plug_in = mutual_information(recs, feature)
            corrected = mutual_information(recs, feature, correction="shuffle")
            assert plug_in < 1e-9, (name, plug_in)
            assert corrected < 0.005, (name, corrected)


def test_the_mi_test_can_fail_unpaired_evaluate_pos_leaks_the_top_connective():
    pos = list(evaluate_records(max_depth=2, atoms=ATOMS3, ops=("and", "or", "imp")))
    assert "pair_id" not in pos[0]["meta"] and "pair_role" not in pos[0]["meta"]
    assert sum(r["target"] == "1" for r in pos) / len(pos) > 0.6  # unpaired: still not balanced
    assert mutual_information(pos, lambda r: r["meta"]["top"], correction="shuffle") > 0.01


def test_walsh_meta_of_the_negation_is_the_negated_spectrum(paired3, mixed_records):
    for recs in (paired3, mixed_records):
        atoms = ATOMS5 if len(recs[0]["meta"]["walsh_spectrum"]) == 32 else ATOMS3
        pairs = _by_pair(recs)
        for rs in list(pairs.values())[:: max(1, len(pairs) // 400)]:
            pos = next(r for r in rs if r["meta"]["pair_role"] == "pos")["meta"]
            neg = next(r for r in rs if r["meta"]["pair_role"] == "neg")["meta"]
            assert neg["walsh_spectrum"] == [-c for c in pos["walsh_spectrum"]]
            assert not any(c == 0 and math.copysign(1.0, c) < 0 for c in neg["walsh_spectrum"])  # no -0.0
            assert neg["fourier_degree"] == pos["fourier_degree"]
            assert neg["spectral_entropy"] == pytest.approx(pos["spectral_entropy"])
            assert neg["n_atoms_used"] == pos["n_atoms_used"]
            spec = formula_spectrum(parse(neg["formula"]), atoms)
            dense = [spec[S] for S in sorted(spec, key=lambda S: character_index(S, atoms))]
            assert neg["walsh_spectrum"] == pytest.approx(dense)
            assert neg["function_key"] == _complement(pos["function_key"])
            assert neg["function_pair_key"] == pos["function_pair_key"]
            assert pos["function_pair_key"] == min(pos["function_key"], _complement(pos["function_key"]))


def test_pair_meta_on_sampled_depths(mixed_records):
    pairs = _by_pair(mixed_records)
    sampled = [rs for rs in pairs.values() if rs[0]["meta"]["pair_depth"] >= 3]
    assert Counter(rs[0]["meta"]["pair_depth"] for rs in sampled) == {3: 60, 4: 60}
    for rs in sampled:
        pos = next(r for r in rs if r["meta"]["pair_role"] == "pos")["meta"]
        neg = next(r for r in rs if r["meta"]["pair_role"] == "neg")["meta"]
        assert pos["depth"] == pos["pair_depth"] and neg["depth"] == pos["depth"] + 1  # depth stays the record's own
        assert _leading_not(pos["formula"]) % 2 == 0


def test_max_tokens_applies_to_the_negated_member_and_drops_the_whole_pair():
    # 2 atoms: 7 fixed tokens. "p ∧ q" is 3 tokens (10 in all) but its negation "¬ ( p ∧ q )" is 6 (13 in all).
    atoms = ("p", "q")
    loose = list(evaluate_records(max_depth=1, atoms=atoms, max_tokens=64))
    assert {r["meta"]["top"] for r in loose} >= {"and"}
    for limit in (11, 12):  # positive member fits at 10, its negation (13) does not
        tight = list(evaluate_records(max_depth=1, atoms=atoms, max_tokens=limit))
        assert all(len(r["input"].split()) <= limit for r in tight)
        assert not any(r["meta"]["top"] in ("and", "or", "imp") or "(" in r["input"] for r in tight)
        pairs = _by_pair(tight)
        assert pairs and all({r["meta"]["pair_role"] for r in rs} == {"pos", "neg"} for rs in pairs.values())
    # at 13 the negation fits and the pairs come back whole
    ok = list(evaluate_records(max_depth=1, atoms=atoms, max_tokens=13))
    assert len(ok) == len(loose)


def test_shuffled_labels_keep_the_pairing_and_the_balance():
    kw = dict(max_depth=1, atoms=ATOMS3, sample_depths=(3,), n_per_sampled_depth=10, seed=4)
    recs = list(evaluate_records(shuffle_labels=True, **kw))
    assert sum(r["target"] == "1" for r in recs) * 2 == len(recs)
    for rs in _by_pair(recs).values():
        pos = {_assignment_mask(r, ATOMS3): r["target"] for r in rs if r["meta"]["pair_role"] == "pos"}
        neg = {_assignment_mask(r, ATOMS3): r["target"] for r in rs if r["meta"]["pair_role"] == "neg"}
        assert all(pos[m] != neg[m] for m in range(8))
        assert len({r["meta"]["function_pair_key"] for r in rs}) == 1


def test_splits_never_separate_a_pair(paired3, mixed_records):
    for recs in (paired3, mixed_records):
        n_assign = len(recs[0]["meta"]["walsh_spectrum"])
        for seed in (0, 1, 2):
            plain = dict(constants_in_train=False, rebalance_train_cells=False)  # the plain group holdout
            for split, kw in ((formula_split, {}), (function_split, plain)):
                train, test = split(recs, 0.2, seed=seed, **kw)
                assert train and test and len(train) + len(test) == len(recs)
                assert not ({r["meta"]["pair_id"] for r in train} & {r["meta"]["pair_id"] for r in test})
                assert not ({r["meta"]["formula"] for r in train} & {r["meta"]["formula"] for r in test})
                assert set(Counter(r["meta"]["pair_id"] for r in test).values()) == {2 * n_assign}  # whole pairs
            # function-disjoint up to complement: a held-out function and its negation are both held out
            train, test = function_split(recs, 0.2, seed=seed, **plain)
            k_train = {r["meta"]["function_key"] for r in train}
            k_test = {r["meta"]["function_key"] for r in test}
            assert not (k_test & k_train)
            assert not ({_complement(k) for k in k_test} & k_train)
            assert not ({r["meta"]["function_pair_key"] for r in train} & {r["meta"]["function_pair_key"] for r in test})
            assert abs(len(test) / len(recs) - 0.2) < 0.05


def test_depth_extrapolation_on_pair_depth_keeps_pairs_together(mixed_records):
    train, test = threshold_split(mixed_records, "pair_depth", 2)
    assert {r["meta"]["pair_depth"] for r in train} == {0, 1}
    assert {r["meta"]["pair_depth"] for r in test} == {3, 4}
    assert not ({r["meta"]["pair_id"] for r in train} & {r["meta"]["pair_id"] for r in test})
    # the record's own depth would split pairs: a depth-3 formula's negation has depth 4
    own_train, own_test = threshold_split(mixed_records, "depth", 3)
    assert {r["meta"]["pair_id"] for r in own_train} & {r["meta"]["pair_id"] for r in own_test}


def test_pairing_is_seeded_and_ids_carry_the_seed():
    kw = dict(max_depth=1, atoms=("p", "q"), sample_depths=(2,), n_per_sampled_depth=5)
    a, b, c = (list(evaluate_records(seed=s, **kw)) for s in (3, 3, 4))
    assert a == b and a != c
    assert all(r["meta"]["pair_id"].startswith("evaluate-s3-") for r in a)
