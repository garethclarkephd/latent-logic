import itertools
import random

import pytest

from latent_logic.logic.fixedpoint import BooleanSystem, random_system
from latent_logic.logic.formula import And, Atom, Implies, Not, Or, parse
from latent_logic.logic.kripke import (
    KripkeResult,
    kleene_eval,
    kripke_class,
    least_fixed_point,
)

T, F, U = True, False, None
VALUES = (T, F, U)


def system(text: str) -> BooleanSystem:
    eqs = {}
    for part in text.split(";"):
        name, rhs = part.split("=", 1)
        eqs[name.strip()] = parse(rhs)
    return BooleanSystem.from_mapping(eqs)


def leq(a, b) -> bool:
    """Information order: undefined is below everything, T and F are incomparable."""
    return a is None or a == b


# ----------------------------------------------------------- strong Kleene tables


def test_strong_kleene_truth_tables():
    a, b = Atom("a"), Atom("b")
    v = lambda x, y: {"a": x, "b": y}
    assert kleene_eval(Not(a), v(U, U)) is U
    assert kleene_eval(Not(a), v(T, U)) is F
    for x, y in itertools.product(VALUES, VALUES):
        # conjunction: F dominates, then U, then T
        want_and = F if (x is F or y is F) else U if (x is U or y is U) else T
        want_or = T if (x is T or y is T) else U if (x is U or y is U) else F
        assert kleene_eval(And(a, b), v(x, y)) is want_and
        assert kleene_eval(Or(a, b), v(x, y)) is want_or
        assert kleene_eval(Implies(a, b), v(x, y)) is kleene_eval(Or(Not(a), b), v(x, y))
    # a few decisive cases
    assert kleene_eval(And(a, b), v(F, U)) is F
    assert kleene_eval(Or(a, b), v(T, U)) is T
    assert kleene_eval(Implies(a, b), v(F, U)) is T
    assert kleene_eval(Implies(a, b), v(U, T)) is T
    assert kleene_eval(Implies(a, b), v(U, U)) is U


def test_kleene_agrees_with_classical_on_total_valuations():
    rng = random.Random(3)
    for _ in range(300):
        from latent_logic.logic.formula import random_formula

        f = random_formula(rng, ("p", "q", "r"), rng.randint(0, 3))
        a = {n: rng.random() < 0.5 for n in "pqr"}
        assert kleene_eval(f, a) is f.evaluate(a)


def test_kleene_is_monotone_in_information_order():
    from latent_logic.logic.formula import random_formula

    rng = random.Random(4)
    for _ in range(500):
        f = random_formula(rng, ("p", "q", "r"), rng.randint(0, 3))
        w = {n: rng.choice(VALUES) for n in "pqr"}
        # v refines w: replace some undefined values by definite ones
        v = {n: (rng.choice((T, F)) if w[n] is None and rng.random() < 0.7 else w[n]) for n in "pqr"}
        assert all(leq(w[n], v[n]) for n in "pqr")
        assert leq(kleene_eval(f, w), kleene_eval(f, v))


# ------------------------------------------------------------------- iteration


def test_converges_within_n_stages():
    rng = random.Random(20261024)
    for _ in range(10_000):
        n = rng.randint(1, 3)
        s = random_system(rng, n_vars=n, max_depth=rng.randint(0, 2))
        r = least_fixed_point(s)
        assert isinstance(r, KripkeResult)
        assert 0 <= r.stages <= n
        # it really is a fixed point of the three-valued operator
        a = dict(zip(s.variables, r.values))
        assert tuple(kleene_eval(eq, a) for eq in s.equations) == r.values
        # and grounded values hold in every classical fixed point
        for fp in s.fixed_points():
            assert all(g is None or g == c for g, c in zip(r.values, fp))
        # all grounded <=> a unique classical fixed point equal to it
        if all(g is not None for g in r.values):
            assert s.fixed_points() == [r.values]


def test_least_fixed_point_from_all_undefined_is_all_undefined_without_constants():
    """Finding: the grammar has no constants, so nothing is ever grounded.

    Every connective maps all-undefined to undefined, so the least fixed point
    of a constant-free system is all-undefined with zero stages. Kripke stages
    and the `determined` class are therefore degenerate on `random_system`.
    """
    rng = random.Random(99)
    for _ in range(2000):
        s = random_system(rng, n_vars=rng.randint(1, 3), max_depth=rng.randint(0, 2))
        r = least_fixed_point(s)
        assert r.values == (U,) * len(s.variables)
        assert r.stages == 0


def test_seeded_start_gives_nonzero_stages():
    # x is taken as given (True); y and z inherit it one stage at a time
    s = system("x = x ; y = x ; z = ¬ y")
    r = least_fixed_point(s, start={"x": T})
    assert r.values == (T, T, F)  # variables are sorted: x, y, z
    assert r.stages == 2
    with pytest.raises(ValueError):  # a start that is not below its image does not ascend
        least_fixed_point(s, start={"x": T, "y": F})


# --------------------------------------------------------------- canonical cases

CANONICAL = [
    # system, classical fixed points, grounded values, stages, class
    ("x = ¬ x", 0, (U,), 0, "paradoxical"),
    ("x = ¬ y ; y = ¬ x", 2, (U, U), 0, "underdetermined"),
    ("x = ¬ y ; y = x", 0, (U, U), 0, "paradoxical"),
    ("x = x", 2, (U,), 0, "underdetermined"),
]


@pytest.mark.parametrize("text,n_fp,grounded,stages,cls", CANONICAL)
def test_canonical_systems(text, n_fp, grounded, stages, cls):
    s = system(text)
    assert len(s.fixed_points()) == n_fp
    r = least_fixed_point(s)
    assert r.values == grounded
    assert r.stages == stages
    assert kripke_class(s) == cls


def test_fourth_label_for_unique_ungrounded():
    # x = x and not x: the only classical fixed point is x = False, yet in
    # strong Kleene it stays undefined at the least fixed point.
    s = system("x = (x ∧ ¬ x)")
    assert s.fixed_points() == [(False,)]
    assert least_fixed_point(s).values == (U,)
    assert kripke_class(s) == "unique_ungrounded"


# ------------------------------------------------------------------- constants


def test_constants_evaluate_in_strong_kleene():
    from latent_logic.logic.formula import Const

    assert kleene_eval(Const(True), {}) is T
    assert kleene_eval(Const(False), {}) is F
    a = Atom("a")
    assert kleene_eval(And(Const(False), a), {"a": U}) is F
    assert kleene_eval(Or(Const(True), a), {"a": U}) is T
    assert kleene_eval(And(Const(True), a), {"a": U}) is U
    assert kleene_eval(Implies(Const(False), a), {"a": U}) is T


def test_constants_ground_a_system():
    s = system("x = 1 ; y = ¬ x")
    r = least_fixed_point(s)
    assert r.values == (T, F) and r.stages == 2
    assert kripke_class(s) == "determined"


def test_chain_of_copies_takes_one_stage_per_link():
    s = system("x = y ; y = z ; z = 1")
    r = least_fixed_point(s)
    assert r.values == (T, T, T) and r.stages == 3
    assert kripke_class(s) == "determined"


def test_partial_grounding_leaves_a_paradox():
    s = system("x = 0 ; y = ¬ y")
    r = least_fixed_point(s)
    assert r.values == (F, U) and r.stages == 1
    assert kripke_class(s) == "paradoxical"


def test_converges_within_n_stages_with_constants():
    """Each stage that changes the valuation grounds at least one more variable
    (the climb is monotone: ⊥ → True/False, never back), so there are at most n
    changing stages for n variables, and ``stages`` counts exactly those."""
    rng = random.Random(20261025)
    for _ in range(10_000):
        n = rng.randint(1, 3)
        s = random_system(rng, n_vars=n, max_depth=rng.randint(0, 2), const_prob=0.2)
        r = least_fixed_point(s)
        assert 0 <= r.stages <= n
        a = dict(zip(s.variables, r.values))
        assert tuple(kleene_eval(eq, a) for eq in s.equations) == r.values
        for fp in s.fixed_points():
            assert all(g is None or g == c for g, c in zip(r.values, fp))
        if all(g is not None for g in r.values):
            assert s.fixed_points() == [r.values]
            assert kripke_class(s) == "determined"


def test_all_classes_and_several_stage_counts_occur_with_constants():
    from collections import Counter

    rng = random.Random(20261026)
    classes: Counter = Counter()
    stages: Counter = Counter()
    for _ in range(5_000):
        s = random_system(rng, n_vars=rng.randint(1, 3), max_depth=rng.randint(0, 2), const_prob=0.2)
        classes[kripke_class(s)] += 1
        stages[least_fixed_point(s).stages] += 1
    assert set(classes) == {"determined", "underdetermined", "paradoxical", "unique_ungrounded"}
    assert min(classes.values()) >= 50, classes
    assert len(stages) >= 3, stages


# ------------------------------------------------------------ fixedpoint records

CLASSES = ("determined", "underdetermined", "paradoxical", "unique_ungrounded")
SYMBOL = {True: "T", False: "F", None: "⊥"}


@pytest.fixture(scope="module")
def fp_corpus():
    from latent_logic.data.tasks import fixedpoint_records

    return list(fixedpoint_records(n=1200, seed=1))


@pytest.fixture(scope="module")
def fp_default():
    """The default 6K corpus (decorrelated sampler); generated once, ~15 s."""
    from latent_logic.data.tasks import fixedpoint_records

    return list(fixedpoint_records())


def test_fixedpoint_default_corpus_is_6k_and_exactly_balanced(fp_default):
    from collections import Counter

    assert len(fp_default) == 6000
    assert Counter(r["target"] for r in fp_default) == {c: 1500 for c in CLASSES}
    # one-variable systems live in the probe set; two- and three-variable systems are balanced across classes
    by_n = Counter((r["target"], r["meta"]["n_vars"]) for r in fp_default)
    assert {n for _, n in by_n} == {2, 3}
    for n in (2, 3):
        assert len({by_n[(c, n)] for c in CLASSES}) == 1, by_n


def test_fixedpoint_classes_balanced_within_two_percent(fp_corpus):
    from collections import Counter

    counts = Counter(r["target"] for r in fp_corpus)
    assert set(counts) == set(CLASSES)
    n = len(fp_corpus)
    # the four canonical systems ride along in addition to the n sampled ones
    assert all(abs(c / n - 0.25) <= 0.02 for c in counts.values()), counts


def test_fixedpoint_label_recomputed_from_parsed_input(fp_corpus):
    from latent_logic.data.tasks import parse_system

    for r in fp_corpus:
        s = parse_system(r["input"])
        assert kripke_class(s) == r["target"], r["input"]
        res = least_fixed_point(s)
        m = r["meta"]
        assert m["grounded"] == [SYMBOL[v] for v in res.values]
        assert m["min_steps"] == m["depth_parallel"] == m["kripke_stages"] == res.stages
        assert m["steps_sequential"] is None
        assert m["n_classical_fixed_points"] == len(s.fixed_points()) == m["n_fixed_points"]
        assert m["n_vars"] == len(s.variables)


def test_fixedpoint_stages_bounded_by_n_vars_and_class_consistent(fp_corpus):
    from collections import Counter

    for r in fp_corpus:
        m = r["meta"]
        assert 0 <= m["depth_parallel"] <= m["n_vars"]
        if r["target"] == "determined":
            assert "⊥" not in m["grounded"] and m["n_classical_fixed_points"] == 1 and m["depth_parallel"] >= 1
        else:
            assert "⊥" in m["grounded"]
        if r["target"] == "paradoxical":
            assert m["n_classical_fixed_points"] == 0
        if r["target"] == "unique_ungrounded":
            assert m["n_classical_fixed_points"] == 1
        if r["target"] == "underdetermined":
            assert m["n_classical_fixed_points"] >= 2
    stages = Counter(r["meta"]["depth_parallel"] for r in fp_corpus)
    assert set(stages) == {0, 1, 2, 3}, stages  # min_steps is informative, not constant
    # the synchronous trajectory is kept as descriptive meta only
    assert all({"trajectory", "oscillating_starts", "fixed_points"} <= set(r["meta"]) for r in fp_corpus)


def test_fixedpoint_probes_contain_canonical_and_every_one_variable_table():
    from latent_logic.data.tasks import CANONICAL_SYSTEMS, fixedpoint_records, parse_system

    probes = list(fixedpoint_records(probes=True))
    assert {r["task"] for r in probes} == {"fixedpoint_probe"}
    assert len({r["input"] for r in probes}) == len(probes) and len({r["id"] for r in probes}) == len(probes)
    want = {"liar": "paradoxical", "truth_teller": "underdetermined",
            "liar_pair": "paradoxical", "mutual_denial": "underdetermined"}
    got = {r["meta"]["canonical"]: r for r in probes if r["meta"]["canonical"]}
    assert set(got) == set(want) == set(CANONICAL_SYSTEMS)
    for name, cls in want.items():
        assert got[name]["target"] == cls
        assert got[name]["meta"]["depth_parallel"] == 0
        assert got[name]["meta"]["grounded"] == ["⊥"] * got[name]["meta"]["n_vars"]
    # the one-variable systems add one probe per remaining transition table: 6 tables in all (x, not x, 0, 1,
    # x -> x, not (x -> x)), however many of the 3,300 formulas of depth <= 2 write them down
    one = [r for r in probes if r["meta"]["n_vars"] == 1]
    assert len(probes) == 8 and len(one) == 6 and len({r["meta"]["equiv_key"] for r in one}) == 6
    assert {"x = 1", "x = 0", "x = x", "x = ¬ x"} <= {r["input"] for r in one}
    assert {r["target"] for r in one} == set(CLASSES)
    for r in probes:  # labels recomputed from the text
        s = parse_system(r["input"])
        assert kripke_class(s) == r["target"] and r["meta"]["equiv_key"]
        assert r["meta"]["steps_sequential"] is None and r["meta"]["min_steps"] == r["meta"]["depth_parallel"]
    assert [r["input"] for r in fixedpoint_records(probes=True)] == [r["input"] for r in probes]  # deterministic


def test_fixedpoint_corpus_excludes_canonical_and_one_variable_systems(fp_corpus):
    assert all(r["meta"]["canonical"] is None and r["meta"]["n_vars"] >= 2 for r in fp_corpus)
    assert all(r["task"] == "fixedpoint" for r in fp_corpus)


def test_fixedpoint_include_canonical_prepends_them_for_old_callers():
    from latent_logic.data.tasks import fixedpoint_records

    recs = list(fixedpoint_records(n=40, include_canonical=True, seed=2))
    assert [r["meta"]["canonical"] for r in recs[:4]] == ["liar", "truth_teller", "liar_pair", "mutual_denial"]
    assert len(recs) == 44 and len({r["input"] for r in recs}) == 44


def test_fixedpoint_systems_are_distinct_deterministic_and_use_constants(fp_corpus):
    from latent_logic.data.tasks import fixedpoint_records

    inputs = [r["input"] for r in fp_corpus]
    assert len(set(inputs)) == len(inputs)
    assert any({"0", "1"} & set(i.split()) for i in inputs)  # truth constants really are drawn
    again = list(fixedpoint_records(n=1200, seed=1))
    assert [(r["input"], r["target"]) for r in again] == [(r["input"], r["target"]) for r in fp_corpus]
    assert [r["input"] for r in fixedpoint_records(n=40, seed=2)] != [r["input"] for r in fixedpoint_records(n=40, seed=3)]


def test_fixedpoint_const_prob_zero_has_no_determined_class():
    """Without constants the strong-Kleene climb never leaves all-undefined (spec issue 1)."""
    from latent_logic.data.tasks import fixedpoint_records

    recs = list(fixedpoint_records(n=300, const_prob=0.0, balance=False, include_canonical=False, seed=4))
    assert {r["target"] for r in recs} <= {"paradoxical", "underdetermined", "unique_ungrounded"}
    assert all(r["meta"]["depth_parallel"] == 0 for r in recs)
    with pytest.raises(ValueError, match="const_prob"):  # the decorrelated sampler requires a constant in every system
        list(fixedpoint_records(n=40, const_prob=0.0))


# ------------------------------------------------------------ fixedpoint decorrelation

def _fp_features(r):
    """Surface features recomputed from the text: (n_vars, negations, max equation depth, tokens, constants)."""
    from latent_logic.data.tasks import parse_system
    from latent_logic.logic.formula import depth

    toks = r["input"].split()
    sys_ = parse_system(r["input"])
    return {"n_vars": len(sys_.variables), "neg": toks.count("¬"), "depth": max(depth(e) for e in sys_.equations),
            "tokens": len(toks), "consts": sum(t in ("0", "1") for t in toks)}


def test_fixedpoint_every_system_has_a_constant_and_labels_are_recomputed(fp_default):
    from latent_logic.data.tasks import parse_system

    assert all(_fp_features(r)["consts"] >= 1 for r in fp_default)
    for r in fp_default[::7]:  # every 7th: the full recomputation is covered by the 1200-record fixture
        assert kripke_class(parse_system(r["input"])) == r["target"]
    assert len({r["input"] for r in fp_default}) == len(fp_default)


@pytest.mark.parametrize("feature", ["n_vars", "neg", "depth", "tokens", "consts"])
def test_fixedpoint_class_is_independent_of_each_surface_feature(fp_default, feature):
    """Bias-corrected MI below 0.01 bits per feature (the entail standard); it was 0.01 to 0.14 before."""
    from latent_logic.data.shortcut import mutual_information

    mi = mutual_information(fp_default, lambda r: _fp_features(r)[feature], correction="shuffle")
    assert mi < 0.01, (feature, mi)


def test_fixedpoint_joint_of_n_vars_negations_constants_is_independent(fp_default):
    """The sampler equalises the classes in every cell, so the joint is zero before correction too."""
    from latent_logic.data.shortcut import mutual_information

    def joint(r):
        f = _fp_features(r)
        return (f["n_vars"], f["neg"], f["consts"])

    assert mutual_information(fp_default, joint) < 1e-9
    assert mutual_information(fp_default, joint, correction="shuffle") < 0.01
    allfive = lambda r: tuple(_fp_features(r).values())  # noqa: E731
    assert mutual_information(fp_default, allfive) < 1e-9


def test_fixedpoint_group_split_baselines_have_no_gain_over_majority(fp_default):
    """Bag-of-tokens, window and bigram models (fitted on a split by equivalence key) gain at most 0.10 of the
    way from the test majority rate to 100% (they gained 0.2 to 0.3 before the sampler matched the classes)."""
    from collections import Counter

    from latent_logic.data.shortcut import build_split, run_baselines

    gains = {}
    for seed in range(3):
        train, test = build_split(fp_default, "group:equiv_key", seed)
        majority = Counter(r["target"] for r in test).most_common(1)[0][1] / len(test)
        for row in run_baselines(train, test, seed=seed):
            gains.setdefault(row["baseline"], []).append((row["acc"] - majority) / (1 - majority))
    assert len(gains) == 5
    for name, g in gains.items():
        assert sum(g) / len(g) <= 0.10, (name, g)


def test_fixedpoint_remainder_classes_get_one_extra_and_n_is_exact():
    from collections import Counter

    from latent_logic.data.tasks import fixedpoint_records

    recs = list(fixedpoint_records(n=102, seed=3))
    assert len(recs) == 102 and len({r["input"] for r in recs}) == 102
    assert sorted(Counter(r["target"] for r in recs).values()) == [25, 25, 26, 26]


def test_fixedpoint_ascii_style_is_decorrelated_and_constant_bearing():
    from latent_logic.data.tasks import fixedpoint_records

    recs = list(fixedpoint_records(n=80, style="ascii", seed=1))
    assert len(recs) == 80 and not any("¬" in r["input"] for r in recs)
    assert all({"0", "1"} & set(r["input"].split()) for r in recs)
    assert {r["target"] for r in recs} == set(CLASSES)


def test_fixedpoint_legacy_sampler_is_still_available():
    from collections import Counter

    from latent_logic.data.tasks import fixedpoint_records

    recs = list(fixedpoint_records(n=80, decorrelate=False, n_vars=(1, 2, 3), include_canonical=False, seed=1))
    assert Counter(r["target"] for r in recs) == {c: 20 for c in CLASSES}
    assert 1 in {r["meta"]["n_vars"] for r in recs}


# ------------------------------------------------------------ fixedpoint equiv_key

def test_equiv_key_identifies_semantic_duplicates_up_to_renaming():
    from latent_logic.data.tasks import system_equiv_key as key

    assert key(system("x = x")) == key(system("x = ( x ∧ x )")) == key(system("x = ( x ∨ x )"))
    assert key(system("x = ¬ ¬ x")) == key(system("x = x"))
    # renaming variables: the liar pair and its mirror image, and two-variable relabelings
    assert key(system("x = ¬ y ; y = x")) == key(system("x = y ; y = ¬ x"))
    assert key(system("x = y ; y = 1")) == key(system("x = 1 ; y = x"))
    assert key(system("x = ¬ y ; y = ¬ x")) == key(system("x = ¬ y ; y = ¬ x"))
    # semantically different systems keep different keys
    distinct = ["x = x", "x = ¬ x", "x = 1", "x = 0", "x = ( x ∧ ¬ x )", "x = ( x ∨ ¬ x )",
                "x = ¬ y ; y = x", "x = ¬ y ; y = ¬ x", "x = y ; y = x", "x = 1 ; y = x", "x = x ; y = x"]
    keys = [key(system(t)) for t in distinct]
    assert len(set(keys)) == len(keys), dict(zip(distinct, keys))
    # the number of variables is part of the key: an unused variable is not the same system
    assert key(system("x = 1")) != key(system("x = 1 ; y = 1"))
    assert key(system("x = ¬ y ; y = x")).startswith("n2:") and len(key(system("x = ¬ y ; y = x"))) == 3 + 9 * 2


def test_equiv_key_is_invariant_under_every_variable_permutation():
    from latent_logic.data.tasks import system_equiv_key as key

    rng = random.Random(3)
    for _ in range(60):
        sys_ = random_system(rng, rng.choice((2, 3)), 2, const_prob=0.35)
        base = key(sys_)
        names = sys_.variables
        for perm in itertools.permutations(names):
            ren = dict(zip(names, perm))
            renamed = {ren[v]: parse(_rename(eq, ren)) for v, eq in zip(names, sys_.equations)}
            assert key(BooleanSystem.from_mapping(renamed)) == base


def _rename(f, ren):
    """Render ``f`` with its variables renamed simultaneously (a single dict lookup per token, so swaps are safe)."""
    from latent_logic.logic.formula import render

    toks = render(f).split()
    return " ".join(ren.get(t, t) for t in toks)


def test_fixedpoint_equiv_key_is_on_every_record_and_labels_agree():
    from latent_logic.data.tasks import fixedpoint_records, system_equiv_key

    recs = list(fixedpoint_records(n=1500, seed=5))
    by_key = {}
    for r in recs:
        by_key.setdefault(r["meta"]["equiv_key"], set()).add(r["target"])
        assert r["meta"]["equiv_key"] == system_equiv_key(system(r["input"]))
    assert all(len(labels) == 1 for labels in by_key.values())  # same table, same label
    assert len(by_key) < len(recs), "semantic duplicates exist among syntactically distinct systems"
    # the group split keeps duplicates together
    from latent_logic.data.splits import group_split

    tr, te = group_split(recs, "equiv_key", 0.2, seed=0)
    assert not {r["meta"]["equiv_key"] for r in tr} & {r["meta"]["equiv_key"] for r in te}
    assert abs(len(te) / len(recs) - 0.2) < 0.02
    # a canonical one-variable system collides with its syntactic variants: same table, same key
    from latent_logic.data.tasks import CANONICAL_SYSTEMS

    probes = {r["meta"]["canonical"]: r for r in fixedpoint_records(probes=True) if r["meta"]["canonical"]}
    assert set(probes) == set(CANONICAL_SYSTEMS)
    assert probes["truth_teller"]["meta"]["equiv_key"] == system_equiv_key(system("x = ( x ∧ x )"))