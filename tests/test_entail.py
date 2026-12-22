"""Tests for the decorrelated ``entail`` generator (tier-0 task 6)."""

import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

import pytest

from latent_logic.data.entail import entail_records
from latent_logic.data.shortcut import SURFACE_FEATURES, mutual_information
from latent_logic.logic import entails, parse
from latent_logic.logic.formula import (
    Binary,
    Not,
    atoms_of,
    depth,
    equivalent,
    models,
    negations,
    top_connective,
)
from latent_logic.logic.proof import prove

TURNSTILE = "⊢"
MI_BITS = 0.01
ACC_MAX = 0.53  # held-out cell-majority accuracy ceiling
ACC_MIN = 0.45  # ... and floor: exact balance makes members anti-predict each other
PQR = ("p", "q", "r")


@lru_cache(maxsize=None)
def _split_cached(inp: str):
    left, right = re.split(r" (?:⊢|\|-) ", inp)  # ascii style writes the turnstile as |-
    return tuple(parse(part) for part in left.split(" , ")), parse(right)


def split_input(inp: str):
    """Parse an input string back to (premises, conclusion); independent of meta."""
    premises, concl = _split_cached(inp)
    return list(premises), concl


# Features re-derived from the input string alone (spec: design review 4.2).
def f_concl_len(r):
    return len(r["input"].split(TURNSTILE)[1].split())


def f_premise_len(r):
    return len(r["input"].split(TURNSTILE)[0].split())


def f_neg(r):
    return r["input"].count("¬")


def f_overlap(r):
    prem, concl = split_input(r["input"])
    return len(atoms_of(concl) & frozenset().union(*(atoms_of(p) for p in prem)))


def f_top(r):
    return top_connective(split_input(r["input"])[1])


SPEC_FEATURES = {
    "conclusion_length": f_concl_len,
    "premise_set_length": f_premise_len,
    "neg_count": f_neg,
    "atom_overlap": f_overlap,
    "conclusion_top": f_top,
}


def proper_subformulas(f):
    if isinstance(f, Not):
        return {f.arg} | proper_subformulas(f.arg)
    if isinstance(f, Binary):
        return {f.left, f.right} | proper_subformulas(f.left) | proper_subformulas(f.right)
    return set()


def connectives(f):
    """Set of connective names used anywhere in ``f``."""
    if isinstance(f, Not):
        return {"not"} | connectives(f.arg)
    if isinstance(f, Binary):
        return {f.op} | connectives(f.left) | connectives(f.right)
    return set()


@lru_cache(maxsize=None)
def derive(inp: str) -> dict:
    """Entailment-structure features of a problem, re-derived from the input string alone
    with the generic ``models`` / ``equivalent`` / ``entails`` (not the generator's tables)."""
    prem, concl = split_input(inp)
    names = sorted(set(atoms_of(concl)).union(*(atoms_of(p) for p in prem)))
    pm3, cm3 = len(models(prem, PQR)), len(models([concl], PQR))
    ctop = top_connective(concl)
    cs = proper_subformulas(concl)
    return {
        "pm": pm3, "cm": cm3,                                   # model counts over p, q, r
        "pmA": len(models(prem, names)), "cmA": len(models([concl], names)),  # over the problem's atoms
        "natoms": len(names), "k": len(prem), "top": ctop,
        "csub": any(p in cs for p in prem),
        "psub": any(concl in proper_subformulas(p) for p in prem),
        "ctop_p": ctop in {top_connective(p) for p in prem},
        "ctop_any": ctop in set().union(*(connectives(p) for p in prem)),
        "restates": any(equivalent(p, concl) for p in prem),
        "equiv_conj": models(prem, PQR) == models([concl], PQR),
    }


def strength_features():
    return {
        "cm": lambda d: d["cm"],
        "(pm,cm)": lambda d: (d["pm"], d["cm"]),
        "(pmA,cmA)": lambda d: (d["pmA"], d["cmA"]),
        "(pmA,cmA,natoms)": lambda d: (d["pmA"], d["cmA"], d["natoms"]),
        "(pm,cm,n_premises)": lambda d: (d["pm"], d["cm"], d["k"]),
        "(pm,cm,top)": lambda d: (d["pm"], d["cm"], d["top"]),
        "cm<pm": lambda d: d["cm"] < d["pm"],
    }


def structure_features():
    return {
        "csub": lambda d: d["csub"],
        "psub": lambda d: d["psub"],
        "(csub,psub,ctop_in_prem)": lambda d: (d["csub"], d["psub"], d["ctop_p"]),
        "(csub,psub,ctop_any)": lambda d: (d["csub"], d["psub"], d["ctop_any"]),
        "(csub,psub,ctop_in_prem,ctop_any,n_premises)":
            lambda d: (d["csub"], d["psub"], d["ctop_p"], d["ctop_any"], d["k"]),
    }


def corrected_mi(xs, labels, shuffles=5, seed=0):
    """Bias-corrected I(label; x) in bits: plug-in MI minus the mean plug-in MI of
    ``shuffles`` label permutations (the plug-in estimator is biased up by about
    (cells - 1) / (2 N ln 2), which for a 150-cell feature at N = 20K is 0.003)."""
    def plug_in(ys):
        return mutual_information([{"x": x, "target": y} for x, y in zip(xs, ys)], lambda r: r["x"])

    rng = random.Random(seed)
    null = []
    for _ in range(shuffles):
        ys = list(labels)
        rng.shuffle(ys)
        null.append(plug_in(ys))
    return plug_in(labels) - sum(null) / len(null)


def cell_majority_accuracy(xs, labels, splits=5, test_fraction=0.2):
    """Mean held-out accuracy of "predict the train-side majority label of the item's cell"
    (tie or unseen cell: invalid) over ``splits`` random 80/20 splits."""
    n = len(xs)
    accs = []
    for seed in range(splits):
        order = list(range(n))
        random.Random(seed).shuffle(order)
        n_test = int(n * test_fraction)
        test, train = order[:n_test], order[n_test:]
        counts = defaultdict(Counter)
        for i in train:
            counts[xs[i]][labels[i]] += 1
        hits = 0
        for i in test:
            c = counts.get(xs[i])
            pred = "valid" if c and c["valid"] > c["invalid"] else "invalid"
            hits += pred == labels[i]
        accs.append(hits / n_test)
    return sum(accs) / len(accs)


def check_family(recs, features):
    """Corrected MI < MI_BITS and held-out cell-majority accuracy in [ACC_MIN, ACC_MAX] for each."""
    ds = [derive(r["input"]) for r in recs]
    labels = [r["target"] for r in recs]
    for name, fn in features.items():
        xs = [fn(d) for d in ds]
        mi = corrected_mi(xs, labels)
        acc = cell_majority_accuracy(xs, labels)
        assert mi < MI_BITS, (name, "corrected MI", mi)
        assert ACC_MIN <= acc <= ACC_MAX, (name, "cell-majority accuracy", acc)


@pytest.fixture(scope="module")
def corpus():
    return list(entail_records(n=20000, seed=1, compute_proofs=False))


@pytest.fixture(scope="module")
def pos_corpus():
    return list(entail_records(n=10000, ops=("and", "or", "imp"), seed=2, compute_proofs=False))


@pytest.fixture(scope="module")
def proof_corpus():
    return list(entail_records(n=600, seed=3))


def test_schema_and_ids(proof_corpus):
    assert len(proof_corpus) == 600
    for i, r in enumerate(proof_corpus):
        assert set(r) == {"id", "task", "input", "target", "meta"}
        assert r["id"] == f"entail-s3-{i:07d}"
        assert r["task"] == "entail"
        assert r["target"] in ("valid", "invalid")
        m = r["meta"]
        for key in ("depth_parallel", "steps_sequential", "min_steps", "proved", "n_premises",
                    "conclusion_top", "negations", "atom_overlap"):
            assert key in m
        assert m["min_steps"] == m["depth_parallel"]


def test_labels_semantic(corpus):
    for r in corpus[:1500]:
        prem, concl = split_input(r["input"])
        valid, _ = entails(prem, concl)
        assert (r["target"] == "valid") == valid


def test_spec_ranges(corpus):
    seen_n = set()
    sigs = set()
    for r in corpus[:3000]:
        prem, concl = split_input(r["input"])
        seen_n.add(len(prem))
        assert 1 <= len(prem) <= 3
        assert all(depth(p) <= 2 for p in prem) and depth(concl) <= 2
        names = set(atoms_of(concl)).union(*(atoms_of(p) for p in prem))
        assert names <= {"p", "q", "r"}
        assert len(set(prem)) == len(prem)
        assert concl not in prem
        assert r["meta"]["n_premises"] == len(prem)
        assert r["meta"]["negations"] == sum(negations(p) for p in prem) + negations(concl)
        sigs.add((frozenset(prem), concl))
    assert seen_n == {1, 2, 3}  # guard against a vacuous loop above
    assert len(sigs) == 3000  # no duplicate problems (permuted premises count as duplicates)


def test_all_corpus_problems_unique(corpus):
    keys = set()
    for r in corpus:
        left, right = r["input"].split(TURNSTILE)
        keys.add((frozenset(left.split(" , ")), right))
    assert len(keys) == len(corpus)


def test_balance_within_one_percent(corpus, pos_corpus):
    for recs in (corpus, pos_corpus):
        share = sum(r["target"] == "valid" for r in recs) / len(recs)
        assert abs(share - 0.5) <= 0.01


@pytest.mark.parametrize("name", list(SPEC_FEATURES))
def test_entail_decorrelated(corpus, name):
    assert len({SPEC_FEATURES[name](r) for r in corpus}) > 1  # the feature varies
    assert mutual_information(corpus, SPEC_FEATURES[name]) < MI_BITS


@pytest.mark.parametrize("name", list(SURFACE_FEATURES))
def test_entail_decorrelated_surface_features(corpus, name):
    assert len({SURFACE_FEATURES[name](r) for r in corpus}) > 1
    assert mutual_information(corpus, SURFACE_FEATURES[name]) < MI_BITS


def test_undecorrelated_sampling_fails_the_mi_check():
    """Proves the MI check can fire: without stratified acceptance some feature leaks."""
    raw = list(entail_records(n=4000, seed=1, decorrelate=False, compute_proofs=False))
    worst = max(mutual_information(raw, f) for f in {**SPEC_FEATURES, **SURFACE_FEATURES}.values())
    assert worst >= MI_BITS


def test_undecorrelated_sampling_fails_the_strength_and_structure_checks():
    """The (pm, cm) family of checks is not vacuous: raw sampling leaks the conclusion's
    strength (cm < pm forces invalid; weak conclusions are valid more often) and the
    sub-formula cues, by the bias-corrected measure and the held-out accuracy."""
    raw = list(entail_records(n=10000, seed=1, decorrelate=False, allow_restatement=True,
                              compute_proofs=False))
    ds = [derive(r["input"]) for r in raw]
    labels = [r["target"] for r in raw]
    for name, fn in (("(pm,cm)", lambda d: (d["pm"], d["cm"])), ("cm<pm", lambda d: d["cm"] < d["pm"])):
        xs = [fn(d) for d in ds]
        assert corrected_mi(xs, labels) >= 0.03, name
        assert cell_majority_accuracy(xs, labels) > ACC_MAX, name
    assert sum(d["cm"] < d["pm"] for d in ds) > 0.03 * len(ds)
    assert sum(d["restates"] for d, y in zip(ds, labels) if y == "valid") > 0.2 * labels.count("valid")


def test_corrected_mi_estimator():
    """Plug-in MI is biased up by ~ (cells - 1) / (2 N ln 2); the shuffle correction removes it."""
    rng = random.Random(0)
    n, cells = 4000, 150
    xs = [rng.randrange(cells) for _ in range(n)]
    ys = [rng.choice(("valid", "invalid")) for _ in range(n)]
    plug_in = mutual_information([{"x": x, "target": y} for x, y in zip(xs, ys)], lambda r: r["x"])
    assert plug_in > MI_BITS  # the uncorrected number would fail a 0.01 bar on pure noise
    assert abs(corrected_mi(xs, ys)) < 0.004
    informative = ["valid" if x % 2 else "invalid" for x in xs]  # one full bit
    assert corrected_mi(xs, informative) > 0.9
    assert cell_majority_accuracy(xs, ys) < 0.6 and cell_majority_accuracy(xs, informative) > 0.99


def test_pos_fragment_has_no_negation(pos_corpus):
    assert pos_corpus
    for r in pos_corpus:
        assert r["task"] == "entail_pos"
        assert r["id"].startswith("entail_pos-")
        assert "¬" not in r["input"]
        assert r["meta"]["negations"] == 0
    # both labels exist and labels are semantic
    assert {r["target"] for r in pos_corpus} == {"valid", "invalid"}
    for r in pos_corpus[:800]:
        prem, concl = split_input(r["input"])
        assert (r["target"] == "valid") == entails(prem, concl)[0]


def test_pos_fragment_decorrelated(pos_corpus):
    for name, f in {**SPEC_FEATURES, **SURFACE_FEATURES}.items():
        assert mutual_information(pos_corpus, f) < MI_BITS, name


def test_conclusion_strength_decorrelated(corpus):
    """Model counts of the premise set (pm) and conclusion (cm), over p,q,r and over the
    problem's own atoms, carry no label information alone or with n_premises / conclusion top."""
    check_family(corpus, strength_features())


def test_conclusion_strength_decorrelated_pos(pos_corpus):
    check_family(pos_corpus, strength_features())


def test_structural_cues_decorrelated(corpus):
    """'A premise is a sub-formula of the conclusion' and the reverse, alone and jointly with
    'the conclusion's top connective appears in the premises'."""
    feats = structure_features()
    ds = [derive(r["input"]) for r in corpus]
    for name, fn in feats.items():  # the cues vary (a constant feature would pass vacuously)
        assert len({fn(d) for d in ds}) > 1, name
    check_family(corpus, feats)


def test_structural_cues_decorrelated_pos(pos_corpus):
    check_family(pos_corpus, structure_features())


def test_no_conclusion_weaker_than_premises_is_missing(corpus):
    """cm < pm forces 'invalid' and cannot be balanced, so such items are never generated;
    conversely both labels occur at every strength level present."""
    ds = [derive(r["input"]) for r in corpus]
    assert not any(d["cm"] < d["pm"] for d in ds)
    by_cm = defaultdict(set)
    for d, r in zip(ds, corpus):
        by_cm[d["cm"]].add(r["target"])
    assert len(by_cm) >= 5 and all(v == {"valid", "invalid"} for v in by_cm.values())


def test_restatements_rejected_by_default(corpus):
    """No conclusion is equivalent to a single premise; the conjunction case is kept, recorded and rare."""
    assert not any(derive(r["input"])["restates"] for r in corpus)
    assert not any(r["meta"]["restates_premise"] for r in corpus)
    valid = [r for r in corpus if r["target"] == "valid"]
    conj = [derive(r["input"])["equiv_conj"] for r in valid]
    assert any(conj)  # the conjunction case is present ...
    assert sum(conj) / len(valid) < 0.10  # ... and bounded (raw sampling: 21%; here ~2-3%)
    for r in corpus[:1500]:
        d = derive(r["input"])
        assert r["meta"]["equiv_conjunction"] == d["equiv_conj"]
        assert r["meta"]["premise_models"] == d["pm"] and r["meta"]["conclusion_models"] == d["cm"]
        if d["equiv_conj"]:
            assert r["target"] == "valid"


def test_allow_restatement_flag():
    """The flag is live: allowing restatements brings them back (and the check above can fail)."""
    recs = list(entail_records(n=3000, seed=1, allow_restatement=True, compute_proofs=False))
    valid = [r for r in recs if r["target"] == "valid"]
    share = sum(derive(r["input"])["restates"] for r in valid) / len(valid)
    assert share > 0.05
    assert all(r["meta"]["restates_premise"] == derive(r["input"])["restates"] for r in recs[:500])


def test_proof_fields(proof_corpus):
    proved = [r for r in proof_corpus if r["meta"]["proved"]]
    unproved_valid = [r for r in proof_corpus if r["target"] == "valid" and not r["meta"]["proved"]]
    assert proved and unproved_valid  # both branches exercised
    for r in proof_corpus:
        m = r["meta"]
        if m["proved"]:
            assert r["target"] == "valid"
            assert 0 <= m["depth_parallel"] <= m["steps_sequential"] <= 6
        else:
            assert m["depth_parallel"] is None and m["steps_sequential"] is None
        if r["target"] == "invalid":
            assert not m["proved"]
    for r in proof_corpus[:150]:  # recompute from the input alone
        prem, concl = split_input(r["input"])
        res = prove(prem, concl)
        if res is None:
            assert not r["meta"]["proved"]
        else:
            assert (res.steps_sequential, res.depth_parallel) == (r["meta"]["steps_sequential"],
                                                                  r["meta"]["depth_parallel"])


def test_deterministic_given_seed():
    a = list(entail_records(n=300, seed=7, compute_proofs=False))
    b = list(entail_records(n=300, seed=7, compute_proofs=False))
    c = list(entail_records(n=300, seed=8, compute_proofs=False))
    assert a == b
    assert [r["input"] for r in a] != [r["input"] for r in c]


def test_ascii_style_roundtrips():
    recs = list(entail_records(n=200, seed=4, style="ascii", compute_proofs=False))
    assert any("~" in r["input"] for r in recs)
    for r in recs:
        prem, concl = split_input(r["input"])
        assert (r["target"] == "valid") == entails(prem, concl)[0]


def test_default_arguments_resolve():
    """The production defaults (no keyword overrides) must produce records."""
    recs = list(entail_records(n=50, compute_proofs=False))
    assert len(recs) == 50


def test_shortcut_baselines_at_chance(pos_corpus):
    """Smoke version of the tier-0 gate (the formal gate is scripts/tier0_gate.py)."""
    from latent_logic.data import shortcut as sc

    for recs in (pos_corpus[:4000],):  # the 20K entail corpus is covered by the stricter test below
        train, test = sc.random_split(recs, seed=0)
        for fn in (sc.bag_of_tokens_lr, sc.local_window_baseline, sc.position_blind_bigram, sc.knn_lookup):
            acc = fn(train, test, seed=0)
            assert 0.45 <= acc <= 0.55, (fn.__name__, acc)


def test_baselines_neither_above_nor_below_chance(corpus):
    """Every baseline on a pair-safe random split of the 20K corpus, overall and per number of
    premises. Overall must sit in [0.47, 0.53]: over-balancing pushes lookup baselines below
    chance (local window was 0.45 on n_premises=2). Per-group test sets are ~1,100-1,600 items
    (binomial sd 0.013-0.015), so a group is held to the gate's [0.45, 0.55] rather than +-0.03."""
    from latent_logic.data import shortcut as sc

    train, test = sc.random_split(corpus, seed=0)
    rows = sc.run_baselines(train, test, seed=0) + sc.run_baselines(train, test, seed=0, by=("n_premises",))
    assert {r["baseline"] for r in rows} >= {"bag_of_tokens_lr", "local_window_baseline",
                                               "position_blind_bigram", "knn_lookup", "exact_match_baseline"}
    assert any(r["group"] == "n_premises=2" for r in rows)
    for r in rows:
        assert r["verdict"] == "PASS", (r["baseline"], r["group"], r["acc"])
        lo, hi = (0.47, 0.53) if not r["group"] else (0.45, 0.55)
        assert lo <= r["acc"] <= hi, (r["baseline"], r["group"] or "all", r["acc"])
