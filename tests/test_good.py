"""Task ``good``: which options benefit without harm (docs/plans/2026-11-14-good-task.md)."""

from collections import Counter

import pytest

from latent_logic.data import GENERATORS
from latent_logic.data.good import KINDS, LEVELS, OPTIONS, PARTIES, good_records, parse_good
from latent_logic.data.shortcut import mutual_information
from latent_logic.logic.pareto import CLASSES, classify, counts


def test_classify_cases():
    a_over_b = {"a": 2, "b": 1}
    b_over_a = {"a": 0, "b": 3}
    same = {"a": 1, "b": 1}
    assert classify([a_over_b, same], "a", "b") == "good"
    assert classify([a_over_b, same], "b", "a") == "bad"
    assert classify([a_over_b, b_over_a, same], "a", "b") == "mixed"
    assert classify([same, same], "a", "b") == "neutral"
    assert classify([], "a", "b") == "neutral"  # nobody to benefit or harm
    assert counts([a_over_b, a_over_b, b_over_a, same], "a", "b") == (2, 1)
    assert set(CLASSES) == {"good", "bad", "mixed", "neutral"}
    with pytest.raises(ValueError):
        classify([a_over_b], "a", "a")
    with pytest.raises(ValueError):
        classify([a_over_b], "a", "c")


def test_parse_good_round_trip():
    text = "p4 : a 2 b 0 c 1 ; p1 : a 1 b 1 c 3 ; p7 : a 0 b 0 c 0 ; ? c | a"
    parties, outcomes, option, default = parse_good(text)
    assert parties == ["p4", "p1", "p7"]
    assert outcomes == [{"a": 2, "b": 0, "c": 1}, {"a": 1, "b": 1, "c": 3}, {"a": 0, "b": 0, "c": 0}]
    assert (option, default) == ("c", "a")
    assert classify(outcomes, option, default) == "mixed"  # the README example
    assert classify(outcomes, "b", "a") == "bad"
    for bad in ("p4 : a 2 b 0 ; c | a", "p4 : a 2 b 0 ; ? c a", "p4 a 2 b 0 ; ? b | a", "p4 : a 2 b ; ? b | a"):
        with pytest.raises(ValueError):
            parse_good(bad)


@pytest.fixture(scope="module")
def corpus():
    return list(good_records(n=8000, seed=3))


def _pairs(records):
    by: dict = {}
    for r in records:
        by.setdefault(r["meta"]["pair_id"], []).append(r)
    return by


def test_registered_and_sized(corpus):
    assert GENERATORS["good"] is good_records
    assert len(corpus) == 8000
    assert {r["task"] for r in corpus} == {"good"}
    assert len({r["id"] for r in corpus}) == len(corpus)
    assert len({r["input"] for r in corpus}) == len(corpus)


def test_labels_are_semantic(corpus):
    for r in corpus:
        parties, outcomes, option, default = parse_good(r["input"])
        m = r["meta"]
        assert r["target"] == classify(outcomes, option, default), r["id"]
        better, worse = counts(outcomes, option, default)
        assert (m["n_better"], m["n_worse"], m["n_affected"]) == (better, worse, better + worse)
        assert (m["n_parties"], m["n_options"]) == (len(parties), len(outcomes[0]))
        assert (m["query"], m["default"]) == (option, default)
        assert m["n_tokens"] == len(r["input"].split())
        assert m["depth_parallel"] == m["min_steps"] == 2 and m["steps_sequential"] == len(parties)


def test_twins_share_tokens_and_differ_in_answer(corpus):
    for pid, (a, b) in _pairs(corpus).items():
        assert sorted(a["input"].split()) == sorted(b["input"].split()), pid
        assert a["target"] != b["target"], pid
        pa, oa, xa, da = parse_good(a["input"])
        pb, ob, xb, db = parse_good(b["input"])
        assert (pa, xa, da) == (pb, xb, db), pid
        changed = sum(ra != rb for ra, rb in zip(oa, ob))
        kind = a["meta"]["kind"]
        assert kind == b["meta"]["kind"] and kind in KINDS
        assert changed == a["meta"]["n_swapped"] == b["meta"]["n_swapped"], pid
        assert {a["target"], b["target"]} == {"GM": {"good", "mixed"}, "BM": {"bad", "mixed"},
                                              "GN": {"good", "neutral"}, "BN": {"bad", "neutral"}}[kind]
        if kind in ("GN", "BN"):
            assert changed == 1 and {a["meta"]["n_affected"], b["meta"]["n_affected"]} == {0, 1}
        else:
            assert a["meta"]["n_affected"] == b["meta"]["n_affected"] >= 2
            assert 1 <= changed < a["meta"]["n_affected"]
    assert all(len(v) == 2 for v in _pairs(corpus).values())


def test_classes_and_sizes_are_balanced(corpus):
    classes = Counter(r["target"] for r in corpus)
    assert set(classes) == set(CLASSES)
    assert all(abs(c / len(corpus) - 0.25) <= 0.01 for c in classes.values()), classes
    kinds = Counter(r["meta"]["kind"] for r in corpus)
    assert len(set(kinds.values())) == 1 and set(kinds) == set(KINDS)
    for kind in KINDS:  # the party count is uniform within every kind (decision 4)
        by_n = Counter(r["meta"]["n_parties"] for r in corpus if r["meta"]["kind"] == kind)
        assert sorted(by_n) == list(range(2, 9))
        assert max(by_n.values()) - min(by_n.values()) <= 2, (kind, by_n)
    assert {r["meta"]["n_options"] for r in corpus} == {3, 4, 5}
    assert {r["meta"]["n_affected"] for r in corpus} == set(range(0, 9))


def test_deterministic_by_seed():
    a = list(good_records(n=400, seed=5))
    assert a == list(good_records(n=400, seed=5))
    b = list(good_records(n=400, seed=6))
    assert {r["input"] for r in a} != {r["input"] for r in b}
    assert not {r["id"] for r in a} & {r["id"] for r in b}
    assert not {r["meta"]["pair_id"] for r in a} & {r["meta"]["pair_id"] for r in b}


def test_names_carry_nothing(corpus):
    for n in range(2, 9):  # every party name occurs at every party count, so no name marks a large table
        seen = {p for r in corpus if r["meta"]["n_parties"] == n for p in parse_good(r["input"])[0]}
        assert seen == set(PARTIES), n
    assert {o for r in corpus for o in parse_good(r["input"])[1][0]} == set(OPTIONS)
    levels = Counter(v for r in corpus for row in parse_good(r["input"])[1] for v in row.values())
    assert sorted(levels) == list(range(LEVELS))
    assert max(levels.values()) / min(levels.values()) < 1.05, levels


def test_argument_errors():
    for kw in (dict(n_options=(2,)), dict(n_options=(6,)), dict(n_parties=(9,)), dict(n_parties=(1,)),
               dict(n=0), dict(n_parties=()), dict(n_options=())):
        with pytest.raises(ValueError):
            next(iter(good_records(**{"n": 80, **kw})))


def test_good_ex_split_covers_tokens_and_lengths():
    """The gate's EX builder: train on <= 3 affected parties, test on 4-8, with no token or length that
    training never shows (T1-D13), twins on one side, and no neutral item in the test side."""
    from latent_logic.data.splits import ex_coverage
    from latent_logic.train.data import gate

    g = gate()
    recs = list(good_records(n=16000, seed=g.SEED))
    (_, train, test), = g.BUILDERS["good_ex"](recs, 0, g.QUICK_MIN_TEST)
    assert len(train) + len(test) == len(recs)
    assert {r["meta"]["n_affected"] for r in train} == {0, 1, 2, 3}
    assert {r["meta"]["n_affected"] for r in test} == {4, 5, 6, 7, 8}
    assert ex_coverage(train, test)["ok"], ex_coverage(train, test)
    assert not {r["meta"]["pair_id"] for r in train} & {r["meta"]["pair_id"] for r in test}
    assert {r["target"] for r in test} == {"good", "bad", "mixed"}
    by_k = Counter(r["meta"]["n_affected"] for r in test)
    assert min(by_k.values()) >= g.QUICK_MIN_TEST, by_k  # the quick corpus fills the smallest gate group
    split = next(s for s in g.CORPORA["good"].splits if s.build == "good_ex")
    assert split.by == ("n_affected",) and not split.seeded
    assert g.CORPORA["good"].quick == ("--n", "16000")


def _features():
    def level_count(v):
        return lambda r: r["input"].split().count(str(v))

    f = {
        "length": lambda r: r["meta"]["n_tokens"],
        "n_parties": lambda r: r["meta"]["n_parties"],
        "n_options": lambda r: r["meta"]["n_options"],
        "last_level": lambda r: r["input"].split()[-6],
        "query": lambda r: r["meta"]["query"],
        "default": lambda r: r["meta"]["default"],
        "query_default": lambda r: (r["meta"]["query"], r["meta"]["default"]),
        "first_party": lambda r: r["input"].split()[0],
    }
    f.update({f"count_{v}": level_count(v) for v in range(LEVELS)})
    return f


def test_good_surface_features_carry_no_class():
    recs = list(good_records(n=40000, seed=1))
    for name, f in _features().items():
        mi = mutual_information(recs, f, correction="shuffle")
        assert mi < 0.01, (name, mi)
    # teeth: the computed quantity does carry the class
    assert mutual_information(recs, lambda r: r["meta"]["n_affected"], correction="shuffle") > 0.5
