import random
from collections import Counter

import pytest

from latent_logic.data import shortcut as sc
from latent_logic.data.io import write_jsonl


def _toy(n, seed, neg="¬", shuffle=False, labels=("neg", "pos")):
    """Random formulas; label is 'contains negation' (a bag-of-tokens fact)."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        has_neg = rng.random() < 0.5
        toks = []
        for _ in range(rng.randint(3, 8)):
            toks.append(rng.choice("pqrs"))
            toks.append(rng.choice(["∧", "∨", "→"]))
        toks.pop()
        if has_neg:
            toks.insert(rng.randrange(len(toks) + 1), neg)
        out.append({"id": f"t{i}", "task": "toy", "input": " ".join(toks) + " ⊢ q",
                    "target": labels[has_neg], "meta": {"depth": 1 + i % 6}})
    if shuffle:
        ys = [r["target"] for r in out]
        random.Random(seed + 1).shuffle(ys)
        for r, y in zip(out, ys):
            r["target"] = y
    return out


def _bag_learnable(n, seed, task="toy", **meta):
    recs = _toy(n, seed)
    for r in recs:
        r["task"] = task
        r["meta"].update(meta)
    return recs


def _recs(inputs_labels):
    return [{"id": str(i), "task": "t", "input": x, "target": y, "meta": {}}
            for i, (x, y) in enumerate(inputs_labels)]


@pytest.mark.parametrize("neg", ["¬", "~"])
def test_lr_solves_a_bag_of_tokens_task(neg):
    train, test = _toy(600, 0, neg), _toy(300, 1, neg)
    assert sc.bag_of_tokens_lr(train, test) >= 0.95


def test_lr_at_chance_on_shuffled_labels():
    train, test = _toy(600, 0, shuffle=True), _toy(300, 1, shuffle=True)
    assert sc.bag_of_tokens_lr(train, test) <= 0.6


def test_lr_stops_early_once_the_loss_is_flat():
    train = _toy(600, 0)
    X = [sc.features_bag(r) for r in train]
    y = [r["target"] for r in train]
    stopped = sc.fit_lr(X, y)
    assert stopped.epochs < 300
    full = sc.fit_lr(X, y, tol=0.0)
    assert full.epochs == 300
    assert sum(stopped(x) == full(x) for x in X) / len(X) >= 0.98


def test_other_baselines_run_and_are_deterministic():
    train, test = _toy(300, 0), _toy(100, 1)
    for fn in (sc.knn_lookup, sc.local_window_baseline, sc.position_blind_bigram, sc.exact_match_baseline):
        a = fn(train, test, seed=3)
        assert 0.0 <= a <= 1.0
        assert a == fn(train, test, seed=3)


def test_knn_memorises_exact_duplicates():
    train = _toy(200, 0)
    assert sc.knn_lookup(train, train) == 1.0


def test_mutual_information_known_values():
    rng = random.Random(0)
    recs = [{"target": "a" if i % 2 else "b", "input": "", "meta": {"x": rng.random() < 0.5}}
            for i in range(4000)]
    # identical balanced binary feature -> 1 bit
    assert sc.mutual_information(recs, lambda r: r["target"]) == pytest.approx(1.0)
    # independent feature, exact: 2x2 table with equal cells -> 0 bits
    grid = [{"target": y, "input": "", "meta": {"x": x}} for y in "ab" for x in (0, 1) for _ in range(50)]
    assert sc.mutual_information(grid, lambda r: r["meta"]["x"]) == pytest.approx(0.0, abs=1e-12)
    # a sampled independent feature is near 0
    assert sc.mutual_information(recs, lambda r: r["meta"]["x"]) < 0.01


def test_shuffle_corrected_mi_removes_the_estimator_bias():
    # a 40-bin feature independent of a balanced label at N = 600: the plug-in estimate is
    # biased up by about 39 / (2 * 600 * ln 2) = 0.047 bits, the shuffle correction is ~0
    rng = random.Random(3)
    recs = [{"target": "ab"[rng.randrange(2)], "input": "", "meta": {"x": rng.randrange(40)}} for _ in range(600)]
    plug = sc.mutual_information(recs, lambda r: r["meta"]["x"])
    fixed = sc.mutual_information(recs, lambda r: r["meta"]["x"], correction="shuffle")
    assert plug > 0.03
    assert abs(fixed) < 0.02 < plug
    # deterministic, and the seed changes only the null draw
    assert fixed == sc.mutual_information(recs, lambda r: r["meta"]["x"], correction="shuffle")
    # a real dependence survives the correction almost unchanged
    dep = [{"target": "ab"[i % 2], "input": "", "meta": {"x": i % 2}} for i in range(4000)]
    assert sc.mutual_information(dep, lambda r: r["meta"]["x"], correction="shuffle") == pytest.approx(1.0, abs=0.01)
    with pytest.raises(ValueError, match="correction"):
        sc.mutual_information(dep, lambda r: 0, correction="miller")


def test_surface_features_handle_both_negation_styles():
    r1 = {"input": "¬ p ∧ ¬q → r ⊢ r", "target": "x", "meta": {}}
    r2 = {"input": "~ p ∧ ~q → r ⊢ r", "target": "x", "meta": {}}
    for r in (r1, r2):
        assert sc.neg_count(r) == 2
        assert sc.distinct_atoms(r) == 3
    assert sc.SURFACE_FEATURES["neg_parity"](r1) == 0


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------

def test_gate_verdict_binary_and_multiclass():
    two = [{"target": t} for t in "aabb"]
    assert sc.gate_verdict(0.55, two)["passed"]
    assert not sc.gate_verdict(0.56, two)["passed"]
    # 4 classes, majority 0.25: the same g <= 0.10 rule as binary (D4). Raw 0.7 is g = 0.6 -> fail;
    # 0.55 is g = 0.4, which passed the old 0.55 multi-class bar and now fails; 0.325 is g = 0.1, on the line
    four = [{"target": t} for t in "abcd"]
    assert not sc.gate_verdict(0.7, four)["passed"]
    v = sc.gate_verdict(0.55, four)
    assert not v["passed"] and not v["under_010"] and v["normalised"] == pytest.approx(0.4)
    assert sc.gate_verdict(0.3, four)["under_010"]
    assert sc.gate_verdict(0.325, four)["passed"] and not sc.gate_verdict(0.35, four)["passed"]
    # binary is unchanged: chance 0.5, the old raw 0.55 line
    assert sc.gate_verdict(0.55, two)["passed"] and not sc.gate_verdict(0.56, two)["passed"]


def test_gate_is_two_sided():
    two = [{"target": t} for t in "ab" * 500]
    assert sc.gate_verdict(0.55, two)["passed"] and sc.gate_verdict(0.45, two)["passed"]
    assert not sc.gate_verdict(0.56, two)["passed"] and not sc.gate_verdict(0.56, two)["inverted"]
    low = sc.gate_verdict(0.44, two)
    assert not low["passed"] and low["inverted"]
    # multiclass: majority 0.5 (one class is half the test side), acc 0 -> g = -1. Only the upper side
    # can fire: a reliably wrong multi-class predictor is reported (negative g) but not failed, and is
    # never "inverted" (no folding exists for more than two classes)
    three = [{"target": "a"}] * 50 + [{"target": "b"}] * 25 + [{"target": "c"}] * 25
    v = sc.gate_verdict(0.0, three)
    assert v["normalised"] == pytest.approx(-1.0) and v["passed"] and not v["inverted"]
    assert sc.gate_verdict(0.3, three)["passed"]  # g = -0.4
    assert sc.gate_verdict(0.55, three)["passed"]  # g = 0.1, on the line
    v = sc.gate_verdict(0.6, three)  # g = 0.2
    assert not v["passed"] and not v["inverted"] and v["normalised"] == pytest.approx(0.2)


def test_wilson_interval_known_values():
    lo, hi = sc.wilson_interval(0.5, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    lo, hi = sc.wilson_interval(1.0, 10)
    assert hi == pytest.approx(1.0) and lo == pytest.approx(0.7225, abs=1e-3)
    assert all(x != x for x in sc.wilson_interval(0.5, 0))
    v = sc.gate_verdict(0.5, [{"target": t} for t in "ab" * 50])
    assert (v["ci_lo"], v["ci_hi"]) == pytest.approx((0.4038, 0.5962), abs=1e-3)


def test_inverted_labels_fail_the_gate_and_say_so():
    # train on the true rule, test on the flipped rule: the baseline is confidently wrong
    train, test = _toy(600, 0), _toy(600, 1)
    flip = {"neg": "pos", "pos": "neg"}
    for r in test:
        r["target"] = flip[r["target"]]
    rows = sc.run_baselines(train, test, baselines=["bag_of_tokens_lr"], min_test=1)
    assert rows[0]["acc"] < 0.1 and rows[0]["verdict"] == "FAIL (inverted)" and rows[0]["failed"]
    assert "FAIL (inverted)" in sc.format_table(rows, "x")


def test_small_and_empty_test_sides_fail_the_run(tmp_path, capsys):
    train, test = _toy(300, 0, shuffle=True), _toy(100, 1, shuffle=True)
    rows = sc.run_baselines(train, test)
    assert {r["verdict"] for r in rows} == {"too small"} and all(r["failed"] for r in rows)
    rows = sc.run_baselines(train, [])
    assert {r["verdict"] for r in rows} == {"n/a"} and all(r["failed"] for r in rows)
    table = sc.format_table(rows, "x")
    assert "n/a" in table and "nan" not in table
    # a threshold that leaves nothing on the test side exits nonzero
    path = tmp_path / "x.jsonl"
    write_jsonl(_toy(200, 0), path)
    assert sc.main([str(path), "--split", "threshold:depth:99"]) == 1
    assert "n/a" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------

def _paired(n_pairs, seed=0):
    """Minimal pairs: the same bag of tokens in two orders, with opposite labels."""
    rng = random.Random(seed)
    out = []
    for i in range(n_pairs):
        base = [rng.choice("pqrstuvw") for _ in range(8)]
        while base[0] == base[1]:
            base[0] = rng.choice("pqrstuvw")
        swapped = [base[1], base[0]] + base[2:]
        for j, (toks, y) in enumerate(((base, "valid"), (swapped, "invalid"))):
            out.append({"id": f"p{i}-{j}", "task": "t", "input": " ".join(toks),
                        "target": y, "meta": {"pair_id": f"pair-{i:04d}", "k": 1 + i % 4}})
    return out


def test_threshold_and_random_splits():
    recs = _toy(100, 0)
    tr, te = sc.build_split(recs, "random", 0)
    assert len(te) == 20 and len(tr) == 80 and not {r["id"] for r in tr} & {r["id"] for r in te}
    assert sc.build_split(recs, "random", 0) == (tr, te)
    tr, te = sc.build_split(recs, "threshold:depth:3", 0)
    assert max(r["meta"]["depth"] for r in tr) == 3 and min(r["meta"]["depth"] for r in te) == 4
    with pytest.raises(ValueError):
        sc.build_split(recs, "bogus")


def test_random_split_keeps_minimal_pairs_together():
    recs = _paired(300) + [{"id": f"s{i}", "task": "t", "input": f"p {i}", "target": "valid",
                            "meta": {}} for i in range(40)]
    tr, te = sc.build_split(recs, "random", 1)
    assert tr and te and len(tr) + len(te) == len(recs)
    assert not {r["id"] for r in tr} & {r["id"] for r in te}
    tr_pairs = {r["meta"]["pair_id"] for r in tr if "pair_id" in r["meta"]}
    te_pairs = {r["meta"]["pair_id"] for r in te if "pair_id" in r["meta"]}
    assert te_pairs and not tr_pairs & te_pairs
    # both members of every pair are on the same side
    assert sum("pair_id" in r["meta"] for r in tr) == 2 * len(tr_pairs)
    assert sum("pair_id" in r["meta"] for r in te) == 2 * len(te_pairs)
    # records with no pair id are split individually, and the size is about 20%
    assert any(not r["meta"] for r in te) and any(not r["meta"] for r in tr)
    assert abs(len(te) / len(recs) - 0.2) < 0.02
    assert sc.build_split(recs, "random", 1) == (tr, te)


def test_pair_safe_split_stops_the_partner_leak():
    # a pair's two members share a bag and have opposite labels, so a nearest-neighbour
    # lookup that finds the partner in train scores far below chance
    recs = _paired(600)
    leaky = recs[:]
    random.Random(0).shuffle(leaky)
    cut = int(0.8 * len(leaky))
    assert sc.knn_lookup(leaky[:cut], leaky[cut:]) < 0.3
    tr, te = sc.build_split(recs, "random", 0)
    assert 0.35 < sc.knn_lookup(tr, te) < 0.65


def test_threshold_split_drops_none_fields_and_reports_them():
    recs = _toy(60, 0)
    for r in recs[:10]:
        r["meta"]["depth_parallel"] = None
    for r in recs[10:]:
        r["meta"]["depth_parallel"] = 1 + r["meta"]["depth"]
    tr, te, info = sc.build_split_info(recs, "threshold:depth_parallel:4", 0)
    assert info["dropped"] == 10 and len(tr) + len(te) == 50
    assert max(r["meta"]["depth_parallel"] for r in tr) <= 4 < min(r["meta"]["depth_parallel"] for r in te)
    assert sc.build_split(recs, "threshold:depth_parallel:4", 0) == (tr, te)
    with pytest.raises(ValueError):
        sc.build_split(recs, "threshold:depth_parallel")


def test_cli_reports_dropped_records(tmp_path, capsys):
    recs = _toy(400, 0)
    for i, r in enumerate(recs):
        r["meta"]["dp"] = None if i % 5 == 0 else r["meta"]["depth"]
    path = tmp_path / "x.jsonl"
    write_jsonl(recs, path)
    sc.main([str(path), "--split", "threshold:dp:3", "--min-test", "1"])
    assert "dropped 80 of 400" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# per-group rows and exemptions
# ---------------------------------------------------------------------------

def test_by_gives_one_row_per_baseline_and_group_with_models_fitted_once():
    # group A: the label is the bag-of-tokens fact; group B: the labels are noise
    def noisy(n, seed):
        recs = _toy(n, seed, shuffle=True)
        for r in recs:
            r["meta"]["grp"] = "B"
        return recs

    train = _bag_learnable(500, 0, grp="A") + noisy(500, 1)
    test = _bag_learnable(300, 2, grp="A") + noisy(300, 3)
    rows = sc.run_baselines(train, test, by=["grp"], min_test=1, baselines=["bag_of_tokens_lr"])
    assert [(r["group"], r["n_test"]) for r in rows] == [("grp=A", 300), ("grp=B", 300)]
    assert rows[0]["acc"] >= 0.9 and rows[1]["acc"] <= 0.7
    rows = sc.run_baselines(train, test, by=["grp"], min_test=1)
    assert len(rows) == 2 * len(sc.FITTERS)
    assert "| group |" in sc.format_table(rows, "random")


def test_by_missing_field_is_its_own_group_and_plain_tables_have_no_group_column():
    recs = _toy(200, 0)
    rows = sc.run_baselines(recs[:150], recs[150:], by=["nope"], min_test=1, baselines=["exact_match_baseline"])
    assert [r["group"] for r in rows] == ["nope=None"]
    rows = sc.run_baselines(recs[:150], recs[150:], min_test=1, baselines=["exact_match_baseline"])
    assert "| group |" not in sc.format_table(rows, "x")


def test_exempt_rules_cover_bind_light_and_compose_r0_only():
    def corpus(task, **meta):
        return _bag_learnable(400, 0, task=task, **meta), _bag_learnable(400, 1, task=task, **meta)

    # bind_light: every baseline is report-only and none fails the run
    rows = sc.run_baselines(*corpus("bind_light"), min_test=1)
    assert {r["verdict"] for r in rows} == {"report-only"} and not any(r["failed"] for r in rows)
    assert max(r["acc"] for r in rows) >= 0.95
    # compose R0: the two local baselines are report-only, the bag baseline is still gated
    rows = {r["baseline"]: r for r in sc.run_baselines(*corpus("compose", rung="R0"), min_test=1)}
    assert rows["local_window_baseline"]["verdict"] == "report-only"
    assert rows["position_blind_bigram"]["verdict"] == "report-only" and rows["position_blind_bigram"]["acc"] >= 0.9
    assert rows["bag_of_tokens_lr"]["verdict"] == "FAIL"
    assert "R0" in rows["local_window_baseline"]["exempt_reason"]
    # the same data on another rung, or under another task, is gated
    for task, meta in (("compose", {"rung": "Z2"}), ("chain", {"rung": "R0"})):
        rows = {r["baseline"]: r for r in sc.run_baselines(*corpus(task, **meta), min_test=1)}
        assert rows["position_blind_bigram"]["verdict"] == "FAIL"
    # a group mixing R0 with another rung is not exempt; the R0 group alone is, via --by
    tr = _bag_learnable(400, 0, task="compose", rung="R0") + _bag_learnable(400, 2, task="compose", rung="Z2")
    te = _bag_learnable(400, 1, task="compose", rung="R0") + _bag_learnable(400, 3, task="compose", rung="Z2")
    mixed = {r["baseline"]: r for r in sc.run_baselines(tr, te, min_test=1)}
    assert mixed["position_blind_bigram"]["verdict"] == "FAIL"
    by = {(r["baseline"], r["group"]): r for r in sc.run_baselines(tr, te, by=["rung"], min_test=1)}
    assert by[("position_blind_bigram", "rung=R0")]["verdict"] == "report-only"
    assert by[("position_blind_bigram", "rung=Z2")]["verdict"] == "FAIL"


# ---------------------------------------------------------------------------
# lookup baselines
# ---------------------------------------------------------------------------

def _bag_l1(a, b):
    ca, cb = Counter(a.split()), Counter(b.split())
    return sum(abs(ca[t] - cb[t]) for t in set(ca) | set(cb))


def test_knn_matches_brute_force_nearest_neighbour():
    rng = random.Random(5)
    vocab = list("abcdefgh")

    def rec(i):
        toks = [rng.choice(vocab) for _ in range(rng.randint(1, 14))]
        return {"id": str(i), "task": "t", "input": " ".join(toks), "target": rng.choice("xy"), "meta": {}}

    train = [rec(i) for i in range(400)]
    # test mixes seen bags, an unseen token, a count above the train maximum and a re-spaced duplicate
    test = [rec(i) for i in range(200)] + [
        {"id": "u", "task": "t", "input": "a b zz zz c", "target": "x", "meta": {}},
        {"id": "big", "task": "t", "input": " ".join(["a"] * 40), "target": "x", "meta": {}},
        {"id": "e", "task": "t", "input": train[0]["input"].replace(" ", "  "), "target": "x", "meta": {}},
    ]
    predict = sc.fit_knn(train, seed=0)
    for q in test:
        dists = [_bag_l1(q["input"], t["input"]) for t in train]
        m = min(dists)
        votes = Counter(t["target"] for t, d in zip(train, dists) if d == m)
        top = max(votes.values())
        winners = [lab for lab, c in votes.items() if c == top]
        assert predict(q) in winners, q["input"]
        if len(winners) == 1:
            assert predict(q) == winners[0]


def test_knn_uses_the_whole_train_side_not_a_subsample():
    # 6,000 distinct bags with random labels: a 2,000-record subsample cannot memorise them,
    # a full-train lookup recalls every one, whatever order the tokens come in
    rng = random.Random(11)
    vocab = [f"w{i}" for i in range(40)]
    seen, train, test = set(), [], []
    while len(train) < 6000:
        toks = [rng.choice(vocab) for _ in range(rng.randint(6, 12))]
        key = tuple(sorted(toks))
        if key in seen:
            continue
        seen.add(key)
        y = rng.choice(["0", "1"])
        train.append({"id": f"a{len(train)}", "task": "t", "input": " ".join(toks), "target": y, "meta": {}})
        rng.shuffle(toks)
        test.append({"id": f"b{len(test)}", "task": "t", "input": " ".join(toks), "target": y, "meta": {}})
    assert sc.knn_lookup(train, test) >= 0.95
    assert sc.knn_lookup(train, test, max_test=500) >= 0.95
    assert sc.exact_match_baseline(train, test) < 0.7  # shuffled inputs rarely coincide


def test_exact_match_baseline_and_overlap():
    rng = random.Random(2)
    train = _recs([(f"w{i} → q", rng.choice("ab")) for i in range(400)])
    fresh = [dict(r, input=r["input"] + " fresh") for r in train]
    assert sc.exact_match_baseline(train, train) == 1.0
    assert 0.4 <= sc.exact_match_baseline(train, fresh) <= 0.6  # the train majority class
    assert sc.input_overlap(train, train) == 1.0 and sc.input_overlap(train, fresh) == 0.0
    assert sc.input_overlap(train, train[:100] + fresh[:100]) == 0.5
    rows = sc.run_baselines(train, train[:200] + fresh[:200], min_test=1)
    assert {round(r["overlap"], 3) for r in rows} == {0.5}
    assert "ex_overlap" in sc.format_table(rows, "x") and "0.500" in sc.format_table(rows, "x")


# ---------------------------------------------------------------------------
# every baseline can fire (a gate that cannot fail proves nothing)
# ---------------------------------------------------------------------------

def test_local_window_baseline_fires_on_a_last_three_token_label():
    rng = random.Random(0)
    label = {(a, b, c): rng.choice("01") for a in "wxyz" for b in "wxyz" for c in "wxyz"}

    def make(n, seed):
        r = random.Random(seed)
        out = []
        for _ in range(n):
            head = [r.choice(["f1", "f2", "f3", "f4", "f5"]) for _ in range(r.randint(4, 10))]
            tri = tuple(r.choice("wxyz") for _ in range(3))
            out.append((" ".join(head + list(tri)), label[tri]))
        return _recs(out)

    train, test = make(4000, 1), make(1000, 2)
    assert sc.local_window_baseline(train, test) >= 0.95


def test_position_blind_bigram_fires_on_an_adjacent_bigram_label():
    def make(n, seed):
        r = random.Random(seed)
        out = []
        for _ in range(n):
            toks = [r.choice("abcd") for _ in range(r.randint(6, 14))]
            has = any(x == "a" and y == "b" for x, y in zip(toks, toks[1:]))
            out.append((" ".join(toks), "1" if has else "0"))
        return _recs(out)

    train, test = make(3000, 1), make(1000, 2)
    assert sc.position_blind_bigram(train, test) >= 0.95
    assert sc.bag_of_tokens_lr(train, test) < 0.95  # unigram counts cannot see adjacency


def test_knn_fires_on_a_bag_hash_label():
    rng = random.Random(3)
    vocab = [f"v{i}" for i in range(12)]
    bags = {}
    while len(bags) < 300:
        bags.setdefault(tuple(sorted(rng.choice(vocab) for _ in range(rng.randint(5, 9)))), rng.choice("01"))

    def shuffled(toks):
        toks = list(toks)
        rng.shuffle(toks)
        return " ".join(toks)

    train = _recs([(shuffled(t), y) for t, y in bags.items() for _ in range(3)])
    test = _recs([(shuffled(t), y) for t, y in bags.items()])
    assert sc.knn_lookup(train, test) >= 0.95


def test_exact_match_baseline_fires_on_duplicate_inputs():
    rng = random.Random(4)
    pool = _recs([(" ".join(rng.choice("pqrs") for _ in range(12)) + f" #{i}", rng.choice("01"))
                  for i in range(500)])
    assert sc.exact_match_baseline(pool, pool) >= 0.95
    assert sc.exact_match_baseline(pool[:250], pool[250:]) <= 0.65


def test_bag_lr_fires_on_negation_count_parity():
    def make(n, seed):
        r = random.Random(seed)
        out = []
        for _ in range(n):
            toks = [r.choice("pqrs") for _ in range(r.randint(4, 8))]
            k = r.randint(0, 4)
            for pos in r.sample(range(len(toks)), k):
                toks[pos] = "¬" + toks[pos]
            out.append((" ∧ ".join(toks), str(k % 2)))
        return _recs(out)

    assert sc.bag_of_tokens_lr(make(1500, 1), make(500, 2)) >= 0.95


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_smoke(tmp_path, capsys):
    path = tmp_path / "toy.jsonl"
    write_jsonl(_toy(300, 0), path)
    # the toy task is bag-of-tokens, so the gate must FAIL (exit 1) and the table must print
    assert sc.main([str(path), "--split", "random", "--seed", "0", "--min-test", "1"]) == 1
    out = capsys.readouterr().out
    assert "| baseline | split | n_train | n_test | ex_overlap | acc | ci95 | normalised |" in out
    for name in sc.BASELINES:
        assert name in out
    assert "FAIL" in out
    assert sc.main([str(path), "--split", "threshold:depth:3", "--min-test", "1"]) == 1

    # an unlearnable corpus is too small to pass at 60 test items, and passes with enough
    write_jsonl(_toy(300, 0, shuffle=True), path)
    assert sc.main([str(path), "--split", "random"]) == 1
    assert "too small" in capsys.readouterr().out
    write_jsonl(_toy(3000, 0, shuffle=True), path)
    assert sc.main([str(path), "--split", "random"]) == 0
    assert "bag_of_tokens_lr" in capsys.readouterr().out


def test_cli_by_prints_a_row_per_group(tmp_path, capsys):
    recs = _toy(600, 0)
    path = tmp_path / "x.jsonl"
    write_jsonl(recs, path)
    sc.main([str(path), "--split", "random", "--by", "depth", "--min-test", "1"])
    out = capsys.readouterr().out
    assert "| group |" in out and "depth=1" in out and "depth=6" in out
    assert out.count("bag_of_tokens_lr") == 6


# ---------------------------------------------------------------------------
# gate relative to the majority rate; stable LR; new splits
# ---------------------------------------------------------------------------

def test_binary_gate_is_relative_to_the_majority_rate():
    skew = [{"target": "a"}] * 650 + [{"target": "b"}] * 350  # chance 0.65
    v = sc.gate_verdict(0.65, skew)  # always guess the majority class
    assert v["passed"] and v["normalised"] == pytest.approx(0.0) and v["under_010"]
    v = sc.gate_verdict(0.35, skew)  # always guess the minority class: no information either
    assert v["passed"] and not v["inverted"] and v["normalised"] == pytest.approx(0.0)
    assert sc.gate_verdict(0.68, skew)["passed"]  # (0.68 - 0.65) / 0.35 = 0.086
    v = sc.gate_verdict(0.70, skew)  # 0.143 of the way from chance to perfect
    assert not v["passed"] and not v["inverted"] and v["normalised"] == pytest.approx(0.05 / 0.35)
    v = sc.gate_verdict(0.20, skew)  # confidently backwards
    assert not v["passed"] and v["inverted"] and v["normalised"] == pytest.approx(-0.15 / 0.35)
    assert sc.gate_verdict(0.40, skew)["passed"]  # 1 - acc = 0.60 is below the majority rate
    # at chance 0.5 the rule is the old raw 0.55 bar, on both sides
    even = [{"target": t} for t in "ab" * 500]
    for acc in (0.40, 0.44, 0.45, 0.5, 0.55, 0.56, 0.6, 0.9):
        assert sc.gate_verdict(acc, even)["passed"] == (max(acc, 1 - acc) <= 0.55 + 1e-9), acc
    # a one-class test side has nothing to gate on: not a pass, and it must not divide by zero
    one = sc.gate_verdict(1.0, [{"target": "a"}] * 10)
    assert not one["passed"] and one["single_class"] and one["normalised"] != one["normalised"]


def test_majority_guess_on_a_skewed_corpus_passes_the_run():
    rng = random.Random(0)
    mk = lambda n: [{"id": str(i), "task": "t", "input": " ".join(rng.choice("abcd") for _ in range(4)),  # noqa: E731
                     "target": "1" if rng.random() < 0.65 else "0", "meta": {}} for i in range(n)]
    rows = sc.run_baselines(mk(1500), mk(1000), baselines=["bag_of_tokens_lr", "exact_match_baseline"])
    assert [r["verdict"] for r in rows] == ["PASS", "PASS"], [(r["acc"], r["chance"]) for r in rows]


def _prior_corpus(n, seed, p=0.65, fixed=40):
    """Uninformative inputs, label 1 with probability ``p``. ``fixed`` tokens appear in every
    record: they make the loss steep, which is what blew the old heavy-ball step up."""
    rng = random.Random(seed)
    base = " ".join(f"f{i}" for i in range(fixed))
    return [{"id": str(i), "task": "t", "input": base + " " + rng.choice("abcdefgh"),
             "target": "1" if rng.random() < p else "0", "meta": {}} for i in range(n)]


@pytest.mark.parametrize("featurise", [sc.features_bag, sc.features_window, sc.features_bigram])
def test_fit_lr_is_stable_on_a_skewed_prior(featurise):
    """Regression: heavy-ball momentum at lr 0.5 predicted the MINORITY class for every
    record here (train accuracy 0.345 = the minority rate)."""
    train, test = _prior_corpus(600, 0), _prior_corpus(1000, 1)
    X, y = [featurise(r) for r in train], [r["target"] for r in train]
    fit = sc.fit_lr(X, y)
    losses = fit.losses
    assert len(losses) == fit.epochs + 1 and losses[0] == pytest.approx(0.6931, abs=1e-3)
    assert all(b <= a for a, b in zip(losses, losses[1:])), "loss must be non-increasing"
    majority = Counter(y).most_common(1)[0][1] / len(y)
    train_acc = sum(fit(x) == t for x, t in zip(X, y)) / len(y)
    assert train_acc >= majority - 1e-9
    if featurise is sc.features_bag:  # few features, so no room to memorise noise
        test_acc = sum(fit(featurise(r)) == r["target"] for r in test) / len(test)
        assert test_acc == pytest.approx(0.65, abs=0.04)


def test_fit_lr_loss_is_non_increasing_and_reaches_the_prior_with_a_bias():
    for p in (0.5, 0.65, 0.9):
        recs = _prior_corpus(400, 7, p=p, fixed=5)
        X, y = [sc.features_bag(r) for r in recs], [r["target"] for r in recs]
        fit = sc.fit_lr(X, y)
        assert all(b <= a for a, b in zip(fit.losses, fit.losses[1:]))
        majority = Counter(y).most_common(1)[0][1] / len(y)
        assert sum(fit(x) == t for x, t in zip(X, y)) / len(y) >= majority - 1e-9


def _fn_corpus(atoms=("p", "q", "r"), max_depth=2):
    from latent_logic.data.tasks import evaluate_records
    return list(evaluate_records(max_depth=max_depth, atoms=atoms))


def test_build_split_formula_function_and_group(tmp_path, capsys):
    recs = _fn_corpus()
    for spec, key in (("formula", "formula"), ("function", "function_key"), ("group:top", "top")):
        tr, te, info = sc.build_split_info(recs, spec, seed=1)
        assert tr and te and info["dropped"] == 0
        assert not {r["meta"][key] for r in tr} & {r["meta"][key] for r in te}, spec
        # the function split re-balances the train side per token-multiset cell (D5 addendum) and reports the cost
        assert len(tr) + len(te) + info.get("rebalanced_out", 0) == len(recs)
        assert (info.get("rebalanced_out", 0) > 0) == (spec == "function")
        assert sc.build_split(recs, spec, 1) == (tr, te)  # deterministic
    # the function split holds out functions, not just syntax: p and ( p ∧ p ) are on one side
    tr, te = sc.build_split(recs, "function", 0)
    funcs_te = {r["meta"]["function_key"] for r in te}
    assert {r["meta"]["formula"] for r in recs if r["meta"]["function_key"] in funcs_te} == \
        {r["meta"]["formula"] for r in te}
    with pytest.raises(ValueError):
        sc.build_split(recs, "group:")
    with pytest.raises(ValueError):
        sc.build_split(recs, "group:no_such_field")
    with pytest.raises(ValueError):
        sc.build_split(_toy(50, 0), "formula")  # not evaluate records
    with pytest.raises(ValueError):
        sc.build_split(_toy(50, 0), "function")
    # and through the CLI
    path = tmp_path / "ev.jsonl"
    write_jsonl(recs, path)
    for spec in ("formula", "function", "group:function_key"):
        sc.main([str(path), "--split", spec, "--min-test", "1"])
        out = capsys.readouterr().out
        assert f"| {spec} |" in out and "bag_of_tokens_lr" in out


# ------------------------------------------------- single-class sides and several split seeds


def _agg_row(acc, test, baseline="b", group="", **over):
    v = sc.gate_verdict(acc, test)
    v.update(baseline=baseline, group=group, partition="", n_train=100, n_test=len(test), overlap=0.0,
             exempt=False, exempt_reason="")
    v.update(over)
    v["verdict"], v["failed"] = sc._verdict(v, 400)
    return v


def test_single_class_test_side_is_n_a_and_fails_the_run():
    train = [{"input": "a b", "target": "x", "meta": {}}, {"input": "c d", "target": "y", "meta": {}}] * 5
    test = [{"input": "a b", "target": "x", "meta": {}}] * 500
    rows = sc.run_baselines(train, test, min_test=1, baselines=["exact_match_baseline"])
    assert rows[0]["verdict"] == "n/a" and rows[0]["failed"] and not rows[0]["passed"]
    # a group of a --by run with one class is n/a too, next to a healthy group
    mixed = [{"input": f"g{i % 2} {i}", "target": "x" if i % 2 else "y" if i % 4 == 0 else "x",
              "meta": {"g": i % 2}} for i in range(2000)]
    test2 = [{**r, "target": "x"} for r in mixed if r["meta"]["g"] == 1] + [r for r in mixed if r["meta"]["g"] == 0]
    rows = sc.run_baselines(train, test2, min_test=1, by=["g"], baselines=["exact_match_baseline"])
    assert {r["group"]: r["verdict"] for r in rows}["g=1"] == "n/a"


def test_aggregate_gates_the_mean_over_seeds():
    test = [{"target": t} for t in "ab" * 300]  # chance 0.5
    # one lucky seed no longer decides the row: signed statistics +0.24, 0, 0 -> mean 0.08 passes
    agg = sc.aggregate_seed_rows([_agg_row(a, test) for a in (0.62, 0.5, 0.5)])
    assert agg["verdict"] == "PASS" and agg["n_seeds"] == 3
    assert agg["normalised"] == pytest.approx(0.08) and agg["norm_min"] == 0.0 and agg["norm_max"] == pytest.approx(0.24)
    assert agg["acc"] == pytest.approx((0.62 + 1.0) / 3) and agg["n_test"] == 600
    # a consistent shortcut fails: mean 0.16
    agg = sc.aggregate_seed_rows([_agg_row(a, test) for a in (0.62, 0.62, 0.5)])
    assert agg["verdict"] == "FAIL" and agg["failed"] and agg["normalised"] == pytest.approx(0.16)
    # direction is kept: a consistent anti-predictor is inverted, and a +/- pair cancels to ~0
    agg = sc.aggregate_seed_rows([_agg_row(a, test) for a in (0.38, 0.38, 0.5)])
    assert agg["verdict"] == "FAIL (inverted)" and agg["normalised"] == pytest.approx(-0.16)
    agg = sc.aggregate_seed_rows([_agg_row(a, test) for a in (0.62, 0.38)])
    assert agg["verdict"] == "PASS" and agg["normalised"] == pytest.approx(0.0)
    # the interval is the union of the per-seed Wilson intervals
    rows = [_agg_row(a, test) for a in (0.40, 0.60)]
    agg = sc.aggregate_seed_rows(rows)
    assert agg["ci_lo"] == min(r["ci_lo"] for r in rows) and agg["ci_hi"] == max(r["ci_hi"] for r in rows)


def test_aggregate_size_floor_exemption_and_n_a():
    big = [{"target": t} for t in "ab" * 300]
    small = [{"target": t} for t in "ab" * 100]
    assert sc.aggregate_seed_rows([_agg_row(0.5, small)] * 2)["verdict"] == "too small"
    assert sc.aggregate_seed_rows([_agg_row(0.5, small)] * 2, min_test=100)["verdict"] == "PASS"
    ex = sc.aggregate_seed_rows([_agg_row(0.9, big, exempt=True, exempt_reason="r")] * 2)
    assert ex["verdict"] == "report-only" and not ex["failed"] and ex["exempt_reason"] == "r"
    one = [_agg_row(0.9, [{"target": "a"}] * 500)]
    assert sc.aggregate_seed_rows(one + [_agg_row(0.5, big)])["verdict"] == "n/a"
    # one seed: the aggregate is that seed's row
    solo = sc.aggregate_seed_rows([_agg_row(0.62, big)])
    assert solo["n_seeds"] == 1 and solo["norm_min"] == solo["norm_max"] == solo["normalised"] == pytest.approx(0.24)


def test_aggregate_multiclass_rule():
    three = [{"target": t} for t in "abc" * 300]  # majority 1/3
    agg = sc.aggregate_seed_rows([_agg_row(0.70, three, n_classes=3)] * 2)  # (0.70 - 1/3) / (2/3) = 0.55
    assert agg["normalised"] == pytest.approx(0.55) and agg["verdict"] == "FAIL" and not agg["inverted"]
    agg = sc.aggregate_seed_rows([_agg_row(0.80, three, n_classes=3)] * 2)
    assert agg["verdict"] == "FAIL" and agg["normalised"] == pytest.approx(0.70)
    agg = sc.aggregate_seed_rows([_agg_row(0.39, three, n_classes=3)] * 2)  # g = 0.085
    assert agg["verdict"] == "PASS" and agg["normalised"] == pytest.approx(0.085, abs=1e-3)
    # the mean over seeds is gated: g = 0.4, 0, 0 -> 0.133 fails; 0.2, 0, 0 -> 0.067 passes
    assert sc.aggregate_seed_rows([_agg_row(a, three, n_classes=3) for a in (0.6, 1 / 3, 1 / 3)])["verdict"] == "FAIL"
    assert sc.aggregate_seed_rows([_agg_row(a, three, n_classes=3) for a in (0.4667, 1 / 3, 1 / 3)])["verdict"] == "PASS"
    # a multi-class predictor reliably below the majority rate is reported, not failed
    agg = sc.aggregate_seed_rows([_agg_row(0.05, three, n_classes=3)] * 2)
    assert agg["verdict"] == "PASS" and agg["normalised"] < -0.4 and not agg["inverted"]
    # binary keeps its two-sided fold
    two = [{"target": t} for t in "ab" * 300]
    assert sc.aggregate_seed_rows([_agg_row(0.38, two)] * 2)["verdict"] == "FAIL (inverted)"


def test_bind_view_depth_one_is_report_only_with_its_reason():
    d1 = [{"task": sc.BIND_VIEW_TASK, "meta": {"binding_depth": 1}}] * 3
    d2 = [{"task": sc.BIND_VIEW_TASK, "meta": {"binding_depth": 2}}] * 3
    assert sc.exemption("bag_of_tokens_lr", d1) == sc.BIND_DEPTH1_REASON == "depth 1 is a lookup by design (spec issue 15)"
    assert sc.exemption("bag_of_tokens_lr", d2) is None
    assert sc.exemption("bag_of_tokens_lr", [{"task": "bind", "meta": {"binding_depth": 1}}]) is None


# ---------------------------------------------------------------------------
# evaluate: order-free baselines gated, windowed baselines stratified by depth (D1)
# ---------------------------------------------------------------------------

def _ev(n, seed, depth, task="evaluate", **extra):
    recs = _bag_learnable(n, seed, task=task, depth=depth, **extra)
    for i, r in enumerate(recs):
        r["id"] = f"{seed}-{depth}-{i}"
    return recs


def test_eval_depth_prefers_pair_depth_and_falls_back_to_depth():
    assert sc.eval_depth({"meta": {"depth": 2}}) == 2
    assert sc.eval_depth({"meta": {"depth": 2, "pair_depth": 3}}) == 3
    assert sc.eval_depth({"meta": {"depth": 2, "pair_depth": None}}) == 2
    assert sc.eval_depth({"meta": {}}) is None and sc.eval_depth({}) is None


def test_evaluate_windowed_baselines_are_report_only_at_depth_le_2_and_gated_from_3():
    train = _ev(600, 0, 1) + _ev(600, 1, 3)
    test = _ev(400, 2, 1) + _ev(400, 3, 2) + _ev(400, 4, 3) + _ev(400, 5, 4)
    rows = {(r["baseline"], r["group"]): r
            for r in sc.run_baselines(train, test, by=["eval_depth"], min_test=1)}
    for b in sc.WINDOWED:
        for d in (1, 2):
            r = rows[(b, f"eval_depth={d}")]
            assert r["verdict"] == "report-only" and not r["failed"]
            assert r["exempt_reason"] == "partial computation of depth-1 sub-formulas is legitimate (D1)"
        for d in (3, 4):  # not exempt: judged against g <= 0.10
            assert not rows[(b, f"eval_depth={d}")]["exempt"]
    # a windowed baseline that sees the label's evidence is gated at depth >= 3
    assert rows[("position_blind_bigram", "eval_depth=3")]["acc"] >= 0.9
    assert rows[("position_blind_bigram", "eval_depth=3")]["verdict"] == "FAIL"
    # order-free baselines are never exempt, at any depth
    for b in sc.ORDER_FREE:
        for d in (1, 2, 3, 4):
            assert not rows[(b, f"eval_depth={d}")]["exempt"], (b, d)
    assert rows[("bag_of_tokens_lr", "eval_depth=1")]["verdict"] == "FAIL"


def test_evaluate_exemption_uses_pair_depth_and_requires_every_item_shallow():
    shallow = [{"task": "evaluate", "meta": {"depth": 1}}] * 3
    deep_pair = [{"task": "evaluate", "meta": {"depth": 1, "pair_depth": 3}}] * 3  # pair_depth wins
    mixed = shallow + [{"task": "evaluate", "meta": {"depth": 3}}]
    nodepth = [{"task": "evaluate", "meta": {}}] * 3
    for task in ("evaluate", "evaluate_pos"):
        for b in sc.WINDOWED:
            assert sc.exemption(b, [{**r, "task": task} for r in shallow]) == sc.EVAL_WINDOWED_REASON
            assert sc.exemption(b, [{**r, "task": task} for r in deep_pair]) is None
    for b in sc.WINDOWED:
        assert sc.exemption(b, mixed) is None and sc.exemption(b, nodepth) is None
    for b in sc.ORDER_FREE:
        assert sc.exemption(b, shallow) is None
    # another task at depth 1 is not covered
    assert sc.exemption("local_window_baseline", [{"task": "chain", "meta": {"depth": 1}}] * 3) is None


def test_evaluate_without_by_gates_windowed_on_a_split_that_reaches_depth_3():
    train = _ev(600, 0, 1) + _ev(600, 1, 3)
    shallow_only = {r["baseline"]: r for r in sc.run_baselines(train, _ev(400, 2, 1) + _ev(400, 3, 2), min_test=1)}
    assert shallow_only["local_window_baseline"]["verdict"] == "report-only"
    with_deep = {r["baseline"]: r for r in sc.run_baselines(train, _ev(400, 2, 1) + _ev(400, 4, 3), min_test=1)}
    assert with_deep["local_window_baseline"]["verdict"] != "report-only"


def test_cli_by_eval_depth(tmp_path, capsys):
    path = tmp_path / "ev.jsonl"
    write_jsonl(_ev(300, 0, 1) + _ev(300, 1, 2) + _ev(300, 2, 3), path)
    sc.main([str(path), "--split", "random", "--by", "eval_depth", "--min-test", "1"])
    out = capsys.readouterr().out
    assert "eval_depth=1" in out and "eval_depth=3" in out
    assert "report-only: partial computation of depth-1 sub-formulas is legitimate (D1)" in out
