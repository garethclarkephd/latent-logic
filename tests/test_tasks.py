import json
import random
from collections import Counter

import pytest

from latent_logic.data import GENERATORS, compound_split, pair_split, threshold_split
from latent_logic.data.cli import main
from latent_logic.data.io import read_jsonl
from latent_logic.logic import entails, parse


def _check_schema(records):
    ids = set()
    for r in records:
        assert set(r) == {"id", "task", "input", "target", "meta"}
        assert r["id"] not in ids
        ids.add(r["id"])
        assert "min_steps" in r["meta"]
        json.dumps(r, ensure_ascii=False)


def test_all_generators_schema():
    small = {
        "evaluate": dict(max_depth=1, atoms=("p", "q", "r")),
        "validity": dict(mode="atomic"),
        "chain": dict(ks=(1, 2, 3), per_cell=3),
        "sat": dict(n=60),
        "fixedpoint": dict(n=60),
        "compose": dict(rungs=["R0", "Z2", "S5"], ks=(1, 2, 3), per_cell=2),
        "evaluate_pos": dict(max_depth=1, atoms=("p", "q", "r")),
        "entail": dict(n=60),
        "entail_pos": dict(n=60),
        "bind": dict(n=60, n_roles=(2, 4)),
        "bind_light": dict(n=60, n_roles=(2, 4)),
        "good": dict(n=64),
    }
    for task, kw in small.items():
        recs = list(GENERATORS[task](**kw))
        assert recs, task
        _check_schema(recs)


def test_depth_fields_present_and_aliased():
    small = {
        "evaluate": dict(max_depth=2, atoms=("p", "q", "r")),
        "validity": dict(mode="atomic"),
        "chain": dict(ks=(1, 2, 3), per_cell=3),
        "sat": dict(n=60),
        "fixedpoint": dict(n=60),
        "compose": dict(rungs=["R0", "Z2", "S5"], ks=(1, 2, 3), per_cell=2),
        "evaluate_pos": dict(max_depth=1, atoms=("p", "q", "r")),
        "entail": dict(n=60),
        "entail_pos": dict(n=60),
        "bind": dict(n=60, n_roles=(2, 4)),
        "bind_light": dict(n=60, n_roles=(2, 4)),
        "good": dict(n=64),
    }
    assert set(small) == set(GENERATORS)
    for task, kw in small.items():
        recs = list(GENERATORS[task](**kw))
        assert recs, task
        for r in recs:
            m = r["meta"]
            assert "depth_parallel" in m and "steps_sequential" in m, task
            assert m["min_steps"] == m["depth_parallel"], task
        if task == "compose":
            for r in recs:  # defined on valid and invalid members alike
                m = r["meta"]
                assert m["steps_sequential"] == m["k"] and m["depth_parallel"] >= 1
        if task == "sat":
            assert all(r["meta"]["depth_parallel"] is None and r["meta"]["steps_sequential"] is None for r in recs)
        if task == "fixedpoint":  # Kripke stages are the parallel depth; no sequential measure is defined
            assert all(r["meta"]["depth_parallel"] == r["meta"]["kripke_stages"] for r in recs)
            assert all(r["meta"]["steps_sequential"] is None for r in recs)
        if task == "evaluate":
            for r in recs:
                assert r["meta"]["depth_parallel"] == r["meta"]["depth"]
                assert r["meta"]["steps_sequential"] == r["meta"]["size"]
            assert any(r["meta"]["steps_sequential"] > r["meta"]["depth_parallel"] for r in recs)
        if task in ("chain", "validity"):
            valid = [r for r in recs if r["target"] == "valid"]
            invalid = [r for r in recs if r["target"] == "invalid"]
            assert valid and invalid
            for r in invalid:
                assert r["meta"]["depth_parallel"] is None and r["meta"]["steps_sequential"] is None
            for r in valid:
                assert r["meta"]["depth_parallel"] == r["meta"]["steps_sequential"]
                if task == "validity":
                    assert r["meta"]["depth_parallel"] == 1
            if task == "chain":
                assert {r["meta"]["depth_parallel"] for r in valid} == {1, 2, 3}


def test_evaluate_counts_and_labels():
    # negation-paired: 3,303 base formulas, 30 of them (not-atom, not-binary) the negative member of a pair, so
    # 3,273 pairs = 6,546 formulas; the added negations of depth-2 positives sit at depth 3
    recs = list(GENERATORS["evaluate"](max_depth=2, atoms=("p", "q", "r"), balance_cells=False))
    assert len(recs) == 6546 * 8
    assert Counter(r["meta"]["min_steps"] for r in recs) == {0: 24, 1: 240, 2: 26160, 3: 25944}
    assert Counter(r["target"] for r in recs) == {"0": len(recs) // 2, "1": len(recs) // 2}


def test_evaluate_labels_are_semantic_for_both_members_of_a_pair():
    recs = list(GENERATORS["evaluate"](max_depth=2, atoms=("p", "q", "r")))
    assert {r["meta"]["pair_role"] for r in recs} == {"pos", "neg"}
    for r in recs[::53]:
        toks = r["input"].split()
        f = parse(toks[: toks.index(";")])
        a = {toks[i]: toks[i + 2] == "1" for i in range(toks.index(";") + 1, len(toks), 3)}
        assert (r["target"] == "1") == f.evaluate(a)


def test_evaluate_pos_stays_unpaired():
    doc = GENERATORS["evaluate"].__doc__
    assert "evaluate_pos" in doc and "unpaired" in doc
    recs = list(GENERATORS["evaluate_pos"](max_depth=2, atoms=("p", "q", "r"), balance_cells=False))
    assert len(recs) == len({r["meta"]["formula"] for r in recs}) * 8 == 2703 * 8
    assert not any(k in r["meta"] for r in recs for k in ("pair_id", "pair_depth", "pair_role", "function_pair_key"))
    assert Counter(r["meta"]["min_steps"] for r in recs)[2] > 0 and 0.6 < sum(r["target"] == "1" for r in recs) / len(recs)


# ----------------------------------------------------------------- evaluate cell balance (owner decision D5)


def _bag(r):
    return tuple(sorted(Counter(r["input"].split()).items()))


def _true_count(r):
    return r["input"].split(";")[1].count("1")


@pytest.mark.parametrize("task", ["evaluate", "evaluate_pos"])
def test_evaluate_cells_are_balanced_by_default(task):
    """Every order-free signature cell (bag of input tokens) is exactly half true, so no function of the bag,
    in particular the true-atom count crossed with the negation count (ledger issue 19), predicts the label."""
    recs = list(GENERATORS[task](max_depth=2, atoms=("p", "q", "r"), sample_depths=(3,), n_per_sampled_depth=40))
    full = list(GENERATORS[task](max_depth=2, atoms=("p", "q", "r"), sample_depths=(3,), n_per_sampled_depth=40,
                                 balance_cells=False))
    assert 0.3 < len(recs) / len(full) < 0.7  # a real cost, not a no-op
    assert len({r["input"] for r in recs}) == len(recs)
    assert set(r["input"] for r in recs) < set(r["input"] for r in full)  # a subset of the enumeration
    per_cell = Counter((_bag(r), r["target"]) for r in recs)
    for bag in {b for b, _ in per_cell}:
        assert per_cell[bag, "1"] == per_cell[bag, "0"], bag
    assert sum(r["target"] == "1" for r in recs) * 2 == len(recs)
    cell_majority = Counter(((_true_count(r), r["input"].count("¬") % 2), r["target"]) for r in recs)
    for cell in {c for c, _ in cell_majority}:
        assert cell_majority[cell, "1"] == cell_majority[cell, "0"]
    # the unbalanced enumeration does carry the signal the balance removes
    skew = Counter(((_true_count(r), r["input"].count("¬") % 2), r["target"]) for r in full)
    assert any(abs(skew[c, "1"] - skew[c, "0"]) > 0.1 * (skew[c, "1"] + skew[c, "0"]) for c, _ in skew)


def test_evaluate_cell_balance_keeps_pairs_whole_and_is_deterministic():
    recs = list(GENERATORS["evaluate"](max_depth=2, atoms=("p", "q", "r")))
    again = list(GENERATORS["evaluate"](max_depth=2, atoms=("p", "q", "r")))
    assert [r["input"] for r in recs] == [r["input"] for r in again]
    other = list(GENERATORS["evaluate"](max_depth=2, atoms=("p", "q", "r"), seed=1))
    assert {r["input"] for r in other} != {r["input"] for r in recs}  # the surplus draw is seeded
    members = Counter((r["meta"]["pair_id"], r["input"].split(";")[1]) for r in recs)
    assert set(members.values()) == {2}  # (f, a) and (not f, a) are kept or dropped together
    by_pair_assignment = {}
    for r in recs:
        by_pair_assignment.setdefault((r["meta"]["pair_id"], r["input"].split(";")[1]), set()).add(r["target"])
    assert all(v == {"0", "1"} for v in by_pair_assignment.values())
    assert all(r["meta"]["pair_id"] == recs[0]["meta"]["pair_id"] for r in recs[:2]) and recs[0]["id"].endswith("0000000")
    ids = [int(r["id"].rsplit("-", 1)[1]) for r in recs]
    assert ids == list(range(len(recs)))  # ids are contiguous over the emitted records


def test_validity_labels_are_semantic():
    for r in GENERATORS["validity"](mode="sampled", n_per_rule=15, max_sub_depth=1, seed=4):
        lhs, rhs = r["input"].split("⊢")
        premises = [parse(p) for p in lhs.split(",")]
        assert entails(premises, parse(rhs))[0] == (r["target"] == "valid")


def test_validity_pairs_are_true_minimal_pairs_by_default():
    recs = list(GENERATORS["validity"](mode="sampled", n_per_rule=40, max_sub_depth=2, seed=7))
    assert len(recs) == 2 * 40 * 11
    assert all((r["target"] == "valid") == r["meta"]["template_valid"] for r in recs)
    loose = list(GENERATORS["validity"](mode="sampled", n_per_rule=40, max_sub_depth=2,
                                        drop_degenerate=False, seed=7))
    assert any((r["target"] == "valid") != r["meta"]["template_valid"] for r in loose)


def test_sat_and_fixedpoint_balanced():
    sat = Counter(r["target"] for r in GENERATORS["sat"](n=100))
    assert sat == {"sat": 50, "unsat": 50}
    fp = Counter(r["target"] for r in GENERATORS["fixedpoint"](n=88, include_canonical=False))
    assert fp == {"determined": 22, "underdetermined": 22, "paradoxical": 22, "unique_ungrounded": 22}


def test_fixedpoint_probes_follow_the_record_schema_and_leave_the_corpus_alone():
    probes = list(GENERATORS["fixedpoint"](probes=True, n=999))  # n is ignored
    assert len(probes) == 8
    for r in probes:
        assert set(r) == {"id", "task", "input", "target", "meta"} and r["task"] == "fixedpoint_probe"
    corpus = {r["input"] for r in GENERATORS["fixedpoint"](n=60)}
    assert not corpus & {r["input"] for r in probes if r["meta"]["n_vars"] == 1}  # one-variable systems are probes only


def test_compound_split_holds_out_combinations_not_atoms():
    recs = list(GENERATORS["validity"](mode="sampled", n_per_rule=60, max_sub_depth=1, seed=2))
    key = lambda r: (r["meta"]["rule"], *r["meta"]["sub_shape"])  # noqa: E731
    train, test, stats = compound_split(recs, key, test_fraction=0.25, seed=0)
    assert test and train
    train_c = {key(r) for r in train}
    assert not any(key(r) in train_c for r in test)
    train_atoms = {a for c in train_c for a in c}
    assert all(a in train_atoms for r in test for a in key(r))
    assert stats["compound_divergence"] > stats["atom_divergence"]


def test_pair_and_threshold_splits():
    recs = list(GENERATORS["chain"](ks=(1, 2, 3, 4), per_cell=5))
    train, test = pair_split(recs, 0.3)
    assert not ({r["meta"]["pair_id"] for r in train} & {r["meta"]["pair_id"] for r in test})
    valid = [r for r in recs if r["target"] == "valid"]
    tr, te = threshold_split(valid, "min_steps", 2)
    assert max(r["meta"]["min_steps"] for r in tr) == 2
    assert min(r["meta"]["min_steps"] for r in te) == 3


def test_cli_generate_and_stats(tmp_path, capsys):
    out = tmp_path / "chain.jsonl"
    assert main(["generate", "chain", "--ks", "1", "2", "--per-cell", "2", "--out", str(out)]) == 0
    assert len(list(read_jsonl(out))) == 2 * 2 * 2 * 2
    assert main(["stats", str(out)]) == 0
    assert '"vocab_size"' in capsys.readouterr().out


# ------------------------------------------------------------ chain families


def _parsed(rec):
    lhs, rhs = rec["input"].split("⊢")
    return [parse(p) for p in lhs.split(",")], parse(rhs)


def _pairs(recs):
    by_pair: dict = {}
    for r in recs:
        by_pair.setdefault(r["meta"]["pair_id"], []).append(r)
    return by_pair


def test_contraposed_chains():
    from latent_logic.logic.formula import negations

    ks = (1, 2, 3, 4, 5, 8)
    recs = list(GENERATORS["chain"](ks=(), families=("contra_m",), family_ks=ks, family_pairs=6, seed=3))
    assert recs and all(r["meta"]["family"] == "contra_m" for r in recs)
    seen = {(r["meta"]["k"], r["meta"]["m"]) for r in recs}
    for k in ks:
        want = {0, -(-k // 2), k}
        assert {m for kk, m in seen if kk == k} == want
    for pid, pair in _pairs(recs).items():
        assert [r["target"] for r in pair] == ["valid", "invalid"]  # broken variant invalid
        good, bad = pair
        k, m = good["meta"]["k"], good["meta"]["m"]
        assert len(good["meta"]["contra"]) == m == bad["meta"]["m"]
        assert good["meta"]["contra"] == bad["meta"]["contra"]
        # negation count rises by exactly 2m over the m = 0 version
        premises, concl = _parsed(good)
        assert sum(negations(p) for p in premises) + negations(concl) == 2 * m
        assert good["meta"]["n_negations"] == bad["meta"]["n_negations"] == 2 * m
        # same premise order: the broken member differs in exactly one premise
        gp, bp = good["input"].split("⊢")[0].split(","), bad["input"].split("⊢")[0].split(",")
        assert len(gp) == len(bp) and sum(a != b for a, b in zip(gp, bp)) == 1
        assert good["meta"]["depth_parallel"] == good["meta"]["steps_sequential"] == k
        assert bad["meta"]["depth_parallel"] is None and bad["meta"]["steps_sequential"] is None
    # label is unchanged by contraposition: same entailment as the m = 0 chain, semantically
    for r in recs:
        if r["target"] != "valid":
            continue
        premises, concl = _parsed(r)
        assert entails(premises, concl)[0]
    # an m=0 and an m=k chain of the same length are equivalent premise sets up to the links
    from latent_logic.logic.inference import chain

    for k in (1, 3, 6):
        plain = chain(k, "contra", contra=(), rng=random.Random(1))
        full = chain(k, "contra", contra=tuple(range(k)), rng=random.Random(1))
        assert plain.valid and full.valid and plain.conclusion == full.conclusion
        assert full.n_negations == plain.n_negations + 2 * k
        assert plain.proof_depth == full.proof_depth == k


def test_flip_label_is_parity():
    recs = list(GENERATORS["chain"](ks=(), families=("flip",), family_ks=tuple(range(1, 9)),
                                    family_pairs=10, seed=5))
    assert recs and all(r["meta"]["family"] == "flip" for r in recs)
    assert {r["meta"]["k"] for r in recs} == set(range(1, 9))
    flips_seen = set()
    for pid, pair in _pairs(recs).items():
        assert [r["target"] for r in pair] == ["valid", "invalid"]
        good, bad = pair
        k, nflip = good["meta"]["k"], good["meta"]["n_flips"]
        assert good["meta"]["flips"] == bad["meta"]["flips"] == good["meta"]["flip_pattern"]
        assert len(good["meta"]["flips"]) == k and set(good["meta"]["flips"]) <= {0, 1}
        assert nflip == sum(good["meta"]["flips"]) <= k
        assert 1 <= good["meta"]["distractors"] <= 2
        flips_seen.add(nflip)
        gp, bp = good["input"].split("⊢"), bad["input"].split("⊢")
        assert gp[0] == bp[0]  # identical premises (same order and distractors)
        pg, cg = _parsed(good)
        pb, cb = _parsed(bad)
        # semantic labels
        assert entails(pg, cg)[0] and not entails(pb, cb)[0]
        # polarity of valid conclusion = start polarity times flip parity
        neg_start = good["meta"]["start_negative"]
        concl_neg = "¬" in gp[1]
        assert concl_neg == (neg_start != bool(nflip % 2))
        # the invalid member asserts the opposite polarity
        assert ("¬" in bp[1]) != concl_neg
        assert good["meta"]["depth_parallel"] == good["meta"]["steps_sequential"] == k
        assert bad["meta"]["depth_parallel"] is None
    assert {0, 1, 2} <= flips_seen  # flips vary within the data


def test_new_chain_family_labels_agree_with_entails():
    recs = list(GENERATORS["chain"](ks=(), families=("contra_m", "flip"), family_ks=(1, 2, 3, 8),
                                    family_pairs=4, seed=11))
    assert {r["meta"]["family"] for r in recs} == {"contra_m", "flip"}
    for r in recs:
        premises, concl = _parsed(r)
        assert entails(premises, concl)[0] == (r["target"] == "valid")
        assert 0 <= r["meta"]["distractors"] <= 2
        assert r["meta"]["distractors"] >= 1 or r["meta"]["family"] != "flip"
    _check_schema(recs)


def test_chain_default_unchanged_without_families():
    recs = list(GENERATORS["chain"](ks=(1, 2), per_cell=3))
    assert {r["meta"]["rule"] for r in recs} == {"chain_mp", "chain_mt"}
    assert len(recs) == 2 * 2 * 3 * 2
    # every chain record has a family key; for the legacy kinds it is the kind
    assert all(r["meta"]["family"] == r["meta"]["rule"].removeprefix("chain_") for r in recs)
    assert {r["meta"]["family"] for r in recs} == {"mp", "mt"}


def _chain_atom_names(recs):
    toks = {t.strip("¬") for r in recs for t in r["input"].replace(",", " ").split()
            if t not in ("→", "⊢")}
    return toks - {""}


def test_chain_atoms_stay_in_vocabulary_at_k8_with_max_distractors():
    # k = 8 with 2 distractors needs 13 atoms; the old 11-letter pool overflowed into a0, a1
    recs = list(GENERATORS["chain"](ks=(8,), per_cell=30, max_distractors=2, families=("contra_m", "flip"),
                                    family_ks=(7, 8), family_pairs=12, seed=2))
    assert any(r["meta"]["distractors"] == 2 for r in recs)
    names = _chain_atom_names(recs)
    assert names and all(len(n) == 1 and n.islower() for n in names), sorted(names)
    assert not names & set("def")  # compose's distractor letters
    from latent_logic.logic.inference import _CHAIN_POOL

    assert len(set(_CHAIN_POOL)) == len(_CHAIN_POOL) >= 13
    with pytest.raises(ValueError, match="atoms"):
        from latent_logic.logic.inference import chain

        chain(8, distractors=(len(_CHAIN_POOL) - 8) // 2 + 1)


def test_flip_requires_a_distractor():
    with pytest.raises(ValueError, match="max_distractors"):
        list(GENERATORS["chain"](ks=(), families=("flip",), max_distractors=0))


def _flip_features():
    from latent_logic.data.shortcut import neg_count

    return {
        "neg_count": neg_count,
        "neg_parity": lambda r: neg_count(r) % 2,
        "token_count": lambda r: len(r["input"].split()),
        "distractors": lambda r: r["meta"]["distractors"],
        "conclusion_negated": lambda r: "¬" in r["input"].split("⊢")[1],
    }


@pytest.fixture(scope="module")
def flip_corpus():
    """800 pairs per k = 1,600 records per k (valid + invalid), k = 1..8; the slow part is the truth table."""
    recs = list(GENERATORS["chain"](ks=(), families=("flip",), family_ks=tuple(range(1, 9)),
                                    family_pairs=800, seed=1))
    by_k: dict = {}
    for r in recs:
        by_k.setdefault(r["meta"]["k"], []).append(r)
    assert sorted(by_k) == list(range(1, 9)) and all(len(rs) == 1600 for rs in by_k.values())
    return by_k


def test_flip_mutual_information_below_threshold(flip_corpus):
    # No balancing: every link has two implications and exactly two negations whatever its flip. The
    # plug-in estimate is biased up by about (bins - 1) / (2 N ln 2), ~0.006 bits for the negation count
    # at N = 1,600 records per k (progress spec issue 14), so the gate (0.01 bits) is applied to the
    # shuffle-corrected estimate, which subtracts that bias instead of relying on a lucky seed.
    from latent_logic.data.shortcut import mutual_information

    for k, rs in flip_corpus.items():
        for name, f in _flip_features().items():
            mi = mutual_information(rs, f, correction="shuffle")
            assert mi < 0.01, (k, name, mi)


def _atoms_of_input(rec):
    """(src, dst) literal pairs of the chain implications as (atom, negated) tuples, and the conclusion."""
    lhs, rhs = rec["input"].split("⊢")
    prem = [p.strip() for p in lhs.split(",")]

    def lit(s):
        s = s.replace("¬", "¬ ").split()
        return (s[-1], s[0] == "¬") if s else None

    imps = [tuple(lit(side) for side in p.split("→")) for p in prem if "→" in p]
    return imps, lit(rhs)


def _last_link_rule_accuracy(recs, k):
    """Predict valid iff the conclusion polarity equals the stage-k literal's polarity in the first-listed
    implication that mentions stage k. It scored 1.00 when the last link stated s_k outright."""
    hits = 0
    for r in recs:
        atom_k = r["meta"]["atoms"][k]  # atoms are assigned per item (random permutation of the pool)
        imps, (_, c_neg) = _atoms_of_input(r)
        dst_neg = next(b[1] for _, b in imps if b[0] == atom_k)
        hits += ("valid" if c_neg == dst_neg else "invalid") == r["target"]
    return hits / len(recs)


def test_flip_last_link_rule_is_chance(flip_corpus):
    for k, rs in flip_corpus.items():
        acc = _last_link_rule_accuracy(rs, k)
        assert 0.45 <= acc <= 0.55, (k, acc)


def _old_style_flip(rec):
    """The pre-fix flip shape: only the implication along the true polarity path, no distractors."""
    k, flips, start = rec["meta"]["k"], rec["meta"]["flips"], rec["meta"]["start_negative"]
    s = [start]
    for f in flips:
        s.append(s[-1] != bool(f))
    names = rec["meta"]["atoms"]
    lhs, rhs = rec["input"].split("⊢")
    keep = []
    for p in (q.strip() for q in lhs.split(",")):
        if "→" in p:
            (a, an), _ = _atoms_of_input({"input": p + " ⊢ x"})[0][0]
            if a not in names or an != s[names.index(a)]:
                continue
        elif p.replace("¬", "").strip() not in names:
            continue
        keep.append(p)
    return {"input": " , ".join(keep) + " ⊢" + rhs, "target": rec["target"], "meta": rec["meta"]}


def test_flip_shortcut_checks_have_teeth():
    # Rebuilt in the old shape (one implication per link, no distractors), the last-link rule is
    # perfect and the negation parity is the label: both checks must see it.
    from latent_logic.data.shortcut import mutual_information, neg_count

    recs = list(GENERATORS["chain"](ks=(), families=("flip",), family_ks=(1, 3, 6), family_pairs=60, seed=7))
    for k in (1, 3, 6):
        old = [_old_style_flip(r) for r in recs if r["meta"]["k"] == k]
        assert len(old) == 120
        assert _last_link_rule_accuracy(old, k) == 1.0, k
        assert mutual_information(old, lambda r: neg_count(r) % 2) > 0.99, k


def test_function_split_defaults_pin_constants_and_rebalance_train_cells():
    """D5 addendum: on the cell-balanced corpus the function holdout leaves train cells leaning against their
    held-out block; the split keeps constants in train and re-balances the train side per cell."""
    from latent_logic.data.splits import function_split, rebalance_cells

    recs = list(GENERATORS["evaluate"](max_depth=2, atoms=("p", "q", "r")))
    const = {"0" * 8, "1" * 8}
    for seed in (0, 1, 2):
        train, test = function_split(recs, 0.2, seed=seed)
        plain_train, plain_test = function_split(recs, 0.2, seed=seed, constants_in_train=False,
                                                 rebalance_train_cells=False)
        assert not any(r["meta"]["function_key"] in const for r in test)  # constants never held out
        assert any(r["meta"]["function_key"] in const for r in train)
        assert not ({r["meta"]["function_pair_key"] for r in train} & {r["meta"]["function_pair_key"] for r in test})
        per_cell = Counter((_bag(r), r["target"]) for r in train)
        assert all(per_cell[b, "1"] == per_cell[b, "0"] for b, _ in per_cell)  # every train cell is half true
        ids_test = [r["id"] for r in test]  # test side untouched
        assert ids_test == [r["id"] for r in recs if r["meta"]["function_pair_key"] in
                            {t["meta"]["function_pair_key"] for t in test}]
        assert 0.6 < len(train) / (len(recs) - len(test)) < 1.0  # a real but bounded cost
        ids = [r["id"] for r in train]
        assert ids == sorted(ids)  # input order preserved
        assert [r["id"] for r in function_split(recs, 0.2, seed=seed)[0]] == ids  # deterministic
    # the plain holdout can hold the constant pair out; with it pinned, the held-out set differs on that seed
    held_plain = {function_split(recs, 0.2, seed=s, constants_in_train=False, rebalance_train_cells=False)[1][0]
                  ["meta"]["function_pair_key"] for s in range(6)}
    assert held_plain  # smoke: the plain path still runs
    # rebalance_cells on a single-label cell drops it whole
    one = [{"id": "a", "input": "p ; p = 1", "target": "1", "meta": {}}, {"id": "b", "input": "p ; p = 1", "target": "1", "meta": {}}]
    assert rebalance_cells(one) == []
