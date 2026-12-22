"""Acceptance tests for the compose task substrate (EXP-2): groups and 2-SAT."""

import json
import math
import random
from collections import Counter, defaultdict

import pytest

from latent_logic.data import GENERATORS, TASKS
from latent_logic.data.shortcut import (
    FITTERS,
    features_bag,
    features_bigram,
    mutual_information,
    neg_count,
    random_split,
)
from latent_logic.data.splits import extrapolation_split, order_transfer_split
from latent_logic.data.tasks import composition_records
from latent_logic.logic.composition import (
    GROUP_RUNGS,
    StageAtom,
    composition_chain,
    fill_target,
    max_distractors_for,
    render_instance,
    render_tokens,
)
from latent_logic.logic.formula import And, Atom, Formula, Implies, Not, Or, atoms_of, entails
from latent_logic.logic.groups import (
    GROUPS,
    closure,
    compose,
    identity,
    inverse,
    is_solvable,
    sample,
)
from latent_logic.logic.twosat import entails_2cnf, satisfiable_2cnf


def test_group_orders_and_solvability():
    expected = {"Z5": (5, True), "F20": (20, True), "A5": (60, False), "S5": (120, False)}
    e = identity()
    for name, (order, solvable) in expected.items():
        els = closure(GROUPS[name])
        assert len(els) == order, name
        assert is_solvable(els) is solvable, name
        assert e in els
        for p in els:
            assert compose(p, e) == p and compose(e, p) == p
            assert compose(p, inverse(p)) == e and compose(inverse(p), p) == e
            assert inverse(inverse(p)) == p
        rng = random.Random(0)
        for _ in range(20):
            p, q, r = (sample(name, rng) for _ in range(3))
            assert p in els
            assert compose(compose(p, q), r) == compose(p, compose(q, r))
            assert compose(p, q) in els
    # convention: compose(p, q) applies q first, then p
    p, q = (1, 2, 0, 3, 4), (1, 0, 2, 3, 4)
    assert all(compose(p, q)[x] == p[q[x]] for x in range(5))
    # the generated groups are the intended ones, not just of the right order
    affine = {tuple((a * x + b) % 5 for x in range(5)) for a in range(1, 5) for b in range(5)}
    assert set(closure(GROUPS["F20"])) == affine
    even = {p for p in closure(GROUPS["S5"]) if _parity(p) == 0}
    assert set(closure(GROUPS["A5"])) == even
    # sampling reaches every element
    rng = random.Random(1)
    for name, n in (("Z5", 200), ("F20", 1000)):
        assert {sample(name, rng) for _ in range(n)} == set(closure(GROUPS[name])), name


def _parity(p: tuple[int, ...]) -> int:
    return sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p))) % 2


def _lit(rng: random.Random, atoms: list[str]) -> Formula:
    a = Atom(rng.choice(atoms))
    return Not(a) if rng.random() < 0.5 else a


def test_twosat_matches_truth_table():
    rng = random.Random(20261024)
    n_genuine = n_unsat = n_not = 0
    for _ in range(5000):
        atoms = [f"a{i}" for i in range(rng.randint(1, 8))]
        premises = [
            _lit(rng, atoms) if rng.random() < 0.3 else Implies(_lit(rng, atoms), _lit(rng, atoms))
            for _ in range(rng.randint(0, 8))
        ]
        conclusion = _lit(rng, atoms)
        expected, _ = entails(premises, conclusion)
        assert entails_2cnf(premises, conclusion) is expected, (premises, conclusion)
        if not expected:
            n_not += 1
        elif entails(premises, And(Atom("a0"), Not(Atom("a0"))))[0]:
            n_unsat += 1  # unsatisfiable premises entail everything
        else:
            n_genuine += 1
    # all three cases exercised: genuine entailment, vacuous entailment, non-entailment
    assert n_genuine > 300 and n_unsat > 300 and n_not > 500, (n_genuine, n_unsat, n_not)


def test_twosat_long_chain_is_iterative():
    n = 5000
    premises = [Atom("x0")] + [Implies(Atom(f"x{i}"), Atom(f"x{i + 1}")) for i in range(n)]
    assert entails_2cnf(premises, Atom(f"x{n}"))
    assert not entails_2cnf(premises[1:], Atom(f"x{n}"))
    assert satisfiable_2cnf([(1, 2), (-1, 2), (1, -2)])
    assert not satisfiable_2cnf([(1, 2), (-1, 2), (1, -2), (-1, -2)])


def test_twosat_rejects_non_2cnf():
    p, q, r = Atom("p"), Atom("q"), Atom("r")
    bad_premises = [
        And(p, q),
        Or(p, q),
        Not(Not(p)),
        Not(Implies(p, q)),
        Implies(And(p, q), r),
        Implies(p, Implies(q, r)),
    ]
    for bad in bad_premises:
        with pytest.raises(ValueError):
            entails_2cnf([bad], p)
    for bad in [And(p, q), Not(Not(p)), Implies(p, q)]:
        with pytest.raises(ValueError):
            entails_2cnf([p], bad)


# ===========================================================================
# Task `compose`: the EXP-2 group-composition ladder (acceptance tests 1, 3, 5, 6)
# ===========================================================================

LETTERS5 = "vwxyz"
ALL_RUNGS = ["R0", "Z2", "Z5", "F20", "S5"]


def _parse_literal(ts: list[str]) -> Formula:
    neg = ts[0] == "¬"
    ts = ts[int(neg):]
    assert len(ts) == 2 and ts[0].isalpha() and ts[1].isdigit(), ts
    a = Atom(ts[0] + ts[1])  # one propositional atom per (letter, stage)
    return Not(a) if neg else a


def _parse_input(text: str) -> tuple[list[Formula], Formula]:
    """Independent parser for a record's input (does not use the composition module)."""
    toks = text.split()
    i = toks.index("⊢")
    premises, chunk = [], []
    for t in toks[:i] + [","]:
        if t != ",":
            chunk.append(t)
            continue
        if "→" in chunk:
            j = chunk.index("→")
            premises.append(Implies(_parse_literal(chunk[:j]), _parse_literal(chunk[j + 1:])))
        else:
            premises.append(_parse_literal(chunk))
        chunk = []
    return premises, _parse_literal(toks[i + 1:])


def _gen(rungs, per_cell, ks=range(1, 9), seed=0, **kw):
    return list(composition_records(rungs, ks=ks, per_cell=per_cell, seed=seed, **kw))


def _n_atoms(premises, conclusion) -> int:
    names = set(atoms_of(conclusion))
    for p in premises:
        names |= atoms_of(p)
    return len(names)


def _lit_atom(f: Formula) -> Atom:
    return f.arg if isinstance(f, Not) else f


def _is_spare(f: Formula) -> bool:
    """A premise that mentions only the distractor letters d e f."""
    return all(a[0] in "def" for a in atoms_of(f))


def test_compose_registered_and_schema():
    assert "compose" in TASKS and GENERATORS["compose"] is composition_records
    recs = _gen(ALL_RUNGS, 2)
    ids = set()
    for r in recs:
        assert set(r) == {"id", "task", "input", "target", "meta"} and r["task"] == "compose"
        assert r["id"] not in ids
        ids.add(r["id"])
        assert r["target"] in ("valid", "invalid")
        m = r["meta"]
        for f in ("rung", "group", "order", "k", "n_distractors", "elements", "partial_products", "start",
                  "end", "flips", "n_negations", "pair_id", "depth_parallel", "steps_sequential",
                  "depth_theory", "min_steps"):
            assert f in m, f
        k = m["k"]
        assert m["steps_sequential"] == k and len(m["elements"]) == k and len(m["partial_products"]) == k
        assert m["min_steps"] == m["depth_parallel"]
        assert m["depth_parallel"] == (1 if m["rung"] == "R0" else math.ceil(math.log2(k)) + 1)
        assert m["depth_theory"] == (math.ceil(math.log2(k)) + 1 if m["rung"] == "S5" else 1)
        assert m["n_negations"] == neg_count(r)
        json.dumps(r, ensure_ascii=False)
    # every pair has exactly one valid and one invalid member
    pairs = defaultdict(list)
    for r in recs:
        pairs[r["meta"]["pair_id"]].append(r["target"])
    assert all(sorted(v) == ["invalid", "valid"] for v in pairs.values())


def test_compose_deterministic_given_seed():
    a, b = _gen(["Z2", "S5"], 3, seed=5), _gen(["Z2", "S5"], 3, seed=5)
    assert a == b
    assert a != _gen(["Z2", "S5"], 3, seed=6)
    with pytest.raises(ValueError):
        list(composition_records(["Z7"], per_cell=1))
    with pytest.raises(ValueError):
        list(composition_records(["Z2"], per_cell=1, max_distractors=0))


# ------------------------------------------------------- acceptance test 1: labeller


def test_compose_twosat_labeller_matches_truth_table():
    recs = _gen(ALL_RUNGS, 12, ks=range(1, 6), seed=11)
    seen = Counter()
    for r in recs:
        premises, concl = _parse_input(r["input"])
        if _n_atoms(premises, concl) > 12:
            continue
        key = (r["meta"]["rung"], r["meta"]["k"])
        if seen[key] >= 14:
            continue
        seen[key] += 1
        expected, _ = entails(premises, concl)
        assert expected is (r["target"] == "valid"), r["input"]
        assert entails_2cnf(premises, concl) is expected, r["input"]
    # Z2 and R0 are covered for every k <= 5; group rungs at k = 1 (k = 2 has its own test below)
    for rung in ("R0", "Z2"):
        assert all(seen[rung, k] >= 8 for k in range(1, 6)), (rung, seen)
    for rung in ("Z5", "F20", "S5"):
        assert seen[rung, 1] >= 8, (rung, seen)
    assert {k for (g, k) in seen if g == "S5"} == {1}


def test_compose_twosat_labeller_matches_truth_table_group_k2():
    # k = 2 group records have 15 chain atoms + distractor atoms (> 12), so the spec's claim that a
    # <= 12 atom filter covers every k <= 2 group record does not hold; check one pair at 17 atoms.
    pair = [r for r in _gen(["S5"], 12, ks=[2], orders=["sorted"], seed=3)
            if r["meta"]["n_distractors"] == 1][:2]
    assert len(pair) == 2 and {r["target"] for r in pair} == {"valid", "invalid"}
    for r in pair:
        premises, concl = _parse_input(r["input"])
        assert _n_atoms(premises, concl) <= 17
        assert entails(premises, concl)[0] is (r["target"] == "valid")


# ----------------------------------------------- acceptance test 3: label-feature MI


def test_compose_mutual_information_below_threshold():
    # pairs per (rung, order, k); records per (rung, k) are 4x that (2 members x 2 orders, pooled).
    # The plug-in estimator's bias is about (bins - 1) / (2 N ln 2): 0.005 or less at these sizes (Z2 has
    # more token-count bins and no rejection balancing now, hence 4,000 records per k). The gate is applied
    # to the shuffle-corrected estimate, which subtracts that bias (progress spec issue 14).
    per_cell = {"R0": 300, "Z2": 1000, "Z5": 300, "F20": 300, "S5": 300}
    feats = {
        "neg_count": neg_count,
        "neg_parity": lambda r: neg_count(r) % 2,
        "token_count": lambda r: len(r["input"].split()),
        "distractors": lambda r: r["meta"]["n_distractors"],
        "conclusion_letter": lambda r: r["input"].split()[-2],
    }
    for rung, n in per_cell.items():
        by_k = defaultdict(list)
        for r in _gen([rung], n, seed=1):
            by_k[r["meta"]["k"]].append(r)
        assert sorted(by_k) == list(range(1, 9))
        for k, rs in by_k.items():
            assert len(rs) == 4 * n
            for name, f in feats.items():
                mi = mutual_information(rs, f, correction="shuffle")
                assert mi < 0.01, (rung, k, name, mi)


def _forward(p: Implies) -> tuple[int, bool, int, bool]:
    """(src stage, src negated, dst stage, dst negated) of an implication in forward (stage i -> i+1) form."""
    a, b = _lit_atom(p.left), _lit_atom(p.right)
    an, bn = isinstance(p.left, Not), isinstance(p.right, Not)
    sa, sb = int(a.name[1:]), int(b.name[1:])
    if sb == sa + 1:
        return sa, an, sb, bn
    assert sa == sb + 1
    return sb, not bn, sa, not an  # contraposed: not b -> not a


def _old_style_record(r):
    """The pre-fix Z2 shape: only the implication that follows the true polarity path, no distractors.

    Each link then states its destination polarity outright, which is what the last-link rule reads.
    """
    premises, concl = _parse_input(r["input"])
    s = [r["meta"]["start"]] + list(r["meta"]["partial_products"])
    keep = []
    for p in premises:
        if _is_spare(p):
            continue
        if isinstance(p, Implies):
            i, sn, _, _ = _forward(p)
            if sn != bool(s[i]):
                continue
        keep.append(p)
    text = " , ".join(" ".join(render_tokens(p)) for p in keep) + " ⊢ " + " ".join(render_tokens(concl))
    return {"input": text, "target": r["target"], "meta": r["meta"]}


def last_link_rule_accuracy(recs, k, letter="x"):
    """Accuracy of: predict valid iff the conclusion has the polarity that the first-listed link into
    stage k gives its stage-k literal. 1.0 when the last link states the final polarity outright."""
    hits = n = 0
    for r in recs:
        premises, concl = _parse_input(r["input"])
        into_k = [_forward(p) for p in premises
                  if isinstance(p, Implies) and _lit_atom(p.right).name[0] == letter
                  and int(_lit_atom(p.right).name[1:]) == k or isinstance(p, Implies)
                  and _lit_atom(p.left).name[0] == letter and int(_lit_atom(p.left).name[1:]) == k]
        _, _, _, dst_neg = into_k[0]
        hits += (("valid" if isinstance(concl, Not) == dst_neg else "invalid") == r["target"])
        n += 1
    return hits / n


def test_compose_z2_last_link_rule_is_chance():
    # Z2 used to state s_k outright in the last link: "conclusion polarity equals the stage-k literal's
    # polarity in the link that mentions stage k" scored 1.00 at every k. Links are now maps on both
    # states, so the first-listed link into stage k is right about half the time.
    by_k = defaultdict(list)
    for r in _gen(["Z2"], 300, seed=3):
        by_k[r["meta"]["k"]].append(r)
    assert sorted(by_k) == list(range(1, 9))
    for k, rs in by_k.items():
        assert len(rs) == 1200
        acc = last_link_rule_accuracy(rs, k)
        assert acc <= 0.55, (k, acc)
        assert acc >= 0.45, (k, acc)  # chance, not a rule that is anti-correlated with the label


def test_compose_old_style_z2_has_teeth():
    # The same rule and the negation parity on records rebuilt in the old shape: perfect shortcuts.
    old = defaultdict(list)
    for r in _gen(["Z2"], 40, seed=7):
        old[r["meta"]["k"]].append(_old_style_record(r))
    for k, rs in old.items():
        assert last_link_rule_accuracy(rs, k) == 1.0, k
        assert mutual_information(rs, lambda r: neg_count(r) % 2) > 0.99, k


def test_compose_z2_links_have_two_negations_whatever_the_flip():
    for r in _gen(["Z2"], 30, seed=8):
        premises, _ = _parse_input(r["input"])
        links = defaultdict(list)
        for p in premises:
            if isinstance(p, Implies) and not _is_spare(p):
                i, sn, _, dn = _forward(p)
                links[i].append((sn, dn))
        k = r["meta"]["k"]
        assert sorted(links) == list(range(k))
        for i, ls in links.items():
            assert sorted(sn for sn, _ in ls) == [False, True]  # both source states are mapped
            assert len({sn != dn for sn, dn in ls}) == 1  # one flip bit per link
            assert int(ls[0][0] != ls[0][1]) == r["meta"]["flips"][i]
            # written negations per link: exactly 2 in both families (a link is contraposed whole)
            written = sum(isinstance(p.left, Not) + isinstance(p.right, Not) for p in premises
                          if isinstance(p, Implies) and not _is_spare(p) and _forward(p)[0] == i)
            assert written == 2


def test_compose_cells_are_seeded_independently():
    def strip(rs):
        return [(r["input"], r["target"], {k: v for k, v in r["meta"].items() if k != "pair_id"}) for r in rs]

    alone = strip(_gen(["S5"], 4, seed=9))
    within = strip(r for r in _gen(["Z2", "S5", "F20"], 4, seed=9) if r["meta"]["rung"] == "S5")
    assert alone == within
    k3 = strip(r for r in _gen(["Z2"], 4, seed=9) if r["meta"]["k"] == 3)
    only3 = strip(_gen(["Z2"], 4, ks=[3], seed=9))
    assert k3 == only3


# ------------------------------------------- acceptance test 5: independent arithmetic


def _walk_group(r) -> tuple[int, int, int]:
    """Recover the links from the text alone: (start letter idx, composed image idx, conclusion idx)."""
    premises, concl = _parse_input(r["input"])
    links: dict[int, dict[int, int]] = defaultdict(dict)
    start = None
    for p in premises:
        if _is_spare(p):
            continue
        if isinstance(p, Atom):
            assert start is None
            start = (LETTERS5.index(p.name[0]), int(p.name[1:]))
            continue
        a, b = p.left, p.right
        assert a.name[0] in LETTERS5 and b.name[0] in LETTERS5 and int(b.name[1:]) == int(a.name[1:]) + 1
        u = LETTERS5.index(a.name[0])
        assert u not in links[int(a.name[1:])]
        links[int(a.name[1:])][u] = LETTERS5.index(b.name[0])
    assert start is not None and start[1] == 0
    prod = identity()
    for i in range(r["meta"]["k"]):
        perm = tuple(links[i][u] for u in range(5))
        assert sorted(perm) == list(range(5))
        assert perm in closure(GROUPS[r["meta"]["group"]])  # each link is drawn from the named group
        prod = compose(perm, prod)  # link i applied after links 0..i-1
    assert concl.name[0] in LETTERS5 and int(concl.name[1:]) == r["meta"]["k"]
    return start[0], prod[start[0]], LETTERS5.index(concl.name[0])


def test_compose_group_conclusions_match_composed_product():
    recs = _gen(list(GROUP_RUNGS), 8, seed=21)
    n_valid = n_invalid = 0
    for r in recs:
        start, image, concl = _walk_group(r)
        assert start == r["meta"]["start"] and image == r["meta"]["end"]
        premises, c = _parse_input(r["input"])
        if r["target"] == "valid":
            n_valid += 1
            assert concl == image, r["input"]
        else:
            n_invalid += 1
            assert concl != image, r["input"]
            assert not entails_2cnf(premises, c)  # labeller and arithmetic agree on non-entailment
    assert n_valid == n_invalid > 0
    # invalid letters are uniform over the four others
    inv = Counter()
    for r in _gen(["S5"], 150, ks=[3], seed=2):
        if r["target"] == "invalid":
            _, image, concl = _walk_group(r)
            inv[(concl - image) % 5] += 1
    assert set(inv) == {1, 2, 3, 4} and min(inv.values()) > 0.18 * sum(inv.values())


def test_compose_z2_and_r0_conclusions_match_independent_walk():
    for r in _gen(["Z2"], 40, seed=22):
        premises, concl = _parse_input(r["input"])
        chain_premises = [p for p in premises if not _is_spare(p)]
        start = [p for p in chain_premises if not isinstance(p, Implies)]
        assert len(start) == 1
        s = isinstance(start[0], Not)
        links = defaultdict(dict)
        for p in chain_premises:
            if isinstance(p, Implies):
                i, sn, _, dn = _forward(p)
                assert sn not in links[i]
                links[i][sn] = dn  # image of state sn under link i
        flips = 0
        for i in range(r["meta"]["k"]):
            assert set(links[i]) == {False, True}
            flips += links[i][s] != s
            s = links[i][s]
        assert (isinstance(concl, Not) == s) is (r["target"] == "valid"), r["input"]
        assert r["meta"]["end"] == int(s) and r["meta"]["product"] == flips % 2
    for r in _gen(["R0"], 25, seed=23):
        premises, _ = _parse_input(r["input"])
        fwd = {int(p.left.name[1:]) for p in premises if isinstance(p, Implies) and not _is_spare(p)
               and int(p.right.name[1:]) == int(p.left.name[1:]) + 1}
        intact = fwd == set(range(r["meta"]["k"]))
        assert intact is (r["target"] == "valid"), r["input"]
        assert (r["meta"]["broken_at"] is None) is intact


# --------------------------------------------------------- structure of the pairs


def _pairs(recs):
    by_pair = defaultdict(list)
    for r in recs:
        by_pair[r["meta"]["pair_id"]].append(r)
    for a, b in by_pair.values():
        assert a["target"] == "valid" and b["target"] == "invalid"
    return list(by_pair.values())


def test_compose_minimal_pairs_break_one_link_and_share_the_conclusion():
    for rung in ALL_RUNGS:
        pairs = _pairs(_gen([rung], 6, ks=[1, 3, 6], seed=31))
        assert pairs
        for a, b in pairs:
            ta, tb = a["input"].split(), b["input"].split()
            ia, ib = ta.index("⊢"), tb.index("⊢")
            assert ia == ib and ta[ia:] == tb[ib:]  # same length, same conclusion
            assert sorted(ta) == sorted(tb)  # same token multiset
            ma, mb = a["meta"], b["meta"]
            for f in ("order", "k", "n_distractors", "start", "family", "contra"):
                assert ma[f] == mb[f], (rung, f)
            j = mb["broken_at"]
            assert ma["broken_at"] is None and 0 <= j < ma["k"]
            # the chains agree before the broken link and the invalid one ends elsewhere
            assert ma["partial_products"][:j] == mb["partial_products"][:j]
            assert (ma["product"] != mb["product"]) if rung == "R0" else (ma["end"] != mb["end"])
            if rung == "R0":
                diff = [i for i in range(ia) if ta[i] != tb[i]]
                assert diff and diff[-1] - diff[0] <= 4  # one link reversed in place
                continue
            assert ma["elements"][:j] == mb["elements"][:j] and ma["elements"][j + 1:] == mb["elements"][j + 1:]
            assert ma["elements"][j] != mb["elements"][j]
            if rung == "Z2":
                # a toggled flip only moves the consequent ¬ of one link
                assert [x for x in ta if x != "¬"] == [x for x in tb if x != "¬"]
            else:
                diff = [i for i in range(ia) if ta[i] != tb[i]]
                assert 2 <= len(diff) <= 5 and all(ta[i] in LETTERS5 and ta[i - 1] == "→" for i in diff)
    # Z2 plain and contra both occur; a contraposed link keeps the semantics
    fam = Counter(r["meta"]["family"] for r in _gen(["Z2"], 20, ks=[4], seed=32))
    assert fam["plain"] == fam["contra"] > 0
    contra = [r for r in _gen(["Z2"], 30, ks=[5], seed=33) if r["meta"]["family"] == "contra"]
    assert any(r["meta"]["contra"] for r in contra)


def test_compose_pair_members_look_the_same_to_order_free_and_bigram_features():
    """Regression (Tier 1 spec issue 6). The invalid member used to negate (Z2) or replace (group rungs) the
    conclusion, so the conclusion was the one token difference inside every pair. A baseline that weights it
    calls the same conclusion valid in every test pair, and its accuracy is the share of test pairs whose final
    state happens to match: a coin per pair, which put single-split-seed gains of 0.12-0.17 on Z2 (bigram, local
    window, bag) at about 240 test pairs per k group. Now both members share the conclusion and, outside R0
    (whose reversed link is a known bigram signal, Tier 0 spec issue 5), the token and bigram multisets."""
    for rung in ALL_RUNGS:
        for a, b in _pairs(_gen([rung], 8, seed=71)):
            assert features_bag(a) == features_bag(b), (rung, a["input"], b["input"])
            if rung != "R0":
                assert features_bigram(a) == features_bigram(b), (rung, a["input"], b["input"])


def test_compose_conclusion_is_balanced_against_the_label_in_every_cell():
    """The direct statistic on the feature: within every (rung, order, k) cell each conclusion occurs exactly as
    often on valid as on invalid records, so its label information is zero on any pair-safe sample, not only in
    expectation. The old construction (one conclusion per member) failed it on almost every cell."""
    cells = defaultdict(Counter)
    for r in _gen(ALL_RUNGS, 10, seed=72):
        m = r["meta"]
        concl = r["input"].split("⊢")[1].strip()
        cells[m["rung"], m["order"], m["k"]][concl, r["target"]] += 1
    for key, c in cells.items():
        for concl in {x for x, _ in c}:
            assert c[concl, "valid"] == c[concl, "invalid"], (key, concl, c)


def test_compose_fitted_baselines_cannot_split_a_pair():
    """End to end on a pair-safe random split: the bag, bigram and kNN baselines give both members of every test
    pair the same answer, so each pair scores exactly 1/2 whatever the split seed."""
    for rung in ("Z2", "S5"):
        recs = _gen([rung], 12, seed=73)
        train, test = random_split(recs, seed=0)
        for name in ("bag_of_tokens_lr", "position_blind_bigram", "knn_lookup"):
            predict = FITTERS[name](train, 0)
            for a, b in _pairs(test):
                assert predict(a) == predict(b), (rung, name)


def test_compose_orders_and_distractors():
    for r in _gen(ALL_RUNGS, 5, seed=41):
        premises, _ = _parse_input(r["input"])
        assert sum(_is_spare(p) for p in premises) == r["meta"]["n_distractors"]
        assert 1 <= r["meta"]["n_distractors"] <= 3
        if r["meta"]["order"] == "sorted":
            stages = [min(int(_lit_atom(f).name[1:]) for f in ((p.left, p.right) if isinstance(p, Implies) else (p,)))
                      for p in premises]  # min: R0's reversed link sits at its original position
            assert stages == sorted(stages), r["input"]
    # shuffled really is shuffled
    shuffled = [r for r in _gen(["S5"], 10, ks=[4], seed=42) if r["meta"]["order"] == "shuffled"]
    assert any([int(t) for t in r["input"].split() if t.isdigit()] !=
               sorted(int(t) for t in r["input"].split() if t.isdigit()) for r in shuffled)
    # a random-polarity distractor is present in every Z2 record, and polarity really varies
    z2 = _gen(["Z2"], 30, seed=43)
    negated = Counter()
    for r in z2:
        premises, _ = _parse_input(r["input"])
        spare = [p for p in premises if _is_spare(p)]
        assert spare
        for p in spare:
            negated[(isinstance(p.left, Not), isinstance(p.right, Not))] += 1
    assert len(negated) == 4 and min(negated.values()) > 0.1 * sum(negated.values())
    # distractor budget: group rungs at k = 8 fit exactly one, k = 7 up to three
    assert max_distractors_for("S5", 8, 3) == 1 and max_distractors_for("S5", 7, 3) == 3
    assert max_distractors_for("Z2", 8, 3) == 3 and max_distractors_for("R0", 8, 3) == 3


# ----------------------------------------------------- acceptance test 6: lengths


def test_compose_token_lengths():
    longest = defaultdict(int)
    for r in _gen(ALL_RUNGS, 12, seed=51):
        n = len(r["input"].split())
        assert n == r["meta"]["n_tokens"]
        longest[r["meta"]["rung"]] = max(longest[r["meta"]["rung"]], n)
    assert max(longest.values()) <= 256, longest
    # R0 stays under 96; Z2 has two implications per link and is at most 143 (k = 8, three distractors)
    assert longest["R0"] <= 96 and longest["Z2"] <= 143, longest
    assert longest["S5"] >= 240  # the k = 8 group chains really are close to the limit
    # worst case for R0 and Z2: k = 8 with three distractors
    for rung, limit in (("R0", 96), ("Z2", 143)):
        for seed in range(300):
            for inv in (False, True):
                inst = composition_chain(rung, 8, "shuffled", 3, inv, random.Random(seed), "p")
                assert len(render_instance(inst).split()) <= limit
    with pytest.raises(ValueError):
        composition_chain("S5", 8, "sorted", 2, False, random.Random(0))  # would exceed 256 tokens
    with pytest.raises(ValueError):
        composition_chain("Z2", 3, "sorted", 0, False, random.Random(0))  # decision 3


def test_stage_atom_rendering():
    sa = StageAtom("x", 3)
    assert sa.tokens() == ["x", "3"] and sa.name == "x3" and sa.atom() == Atom("x3")
    assert StageAtom.from_atom(Atom("e7")) == StageAtom("e", 7)
    assert render_tokens(Implies(Not(Atom("d3")), Atom("e4"))) == ["¬", "d", "3", "→", "e", "4"]
    with pytest.raises(ValueError):
        render_tokens(And(Atom("x1"), Atom("x2")))


# ------------------------------------------------------------------- the splits


def test_extrapolation_and_order_transfer_splits():
    recs = _gen(["Z2", "S5"], 3, seed=61)
    train, test = extrapolation_split(recs)
    assert len(train) + len(test) == len(recs)
    assert {r["meta"]["k"] for r in train} == {1, 2, 3, 4}
    assert {r["meta"]["k"] for r in test} == {5, 6, 7, 8}
    assert {r["meta"]["pair_id"] for r in train}.isdisjoint({r["meta"]["pair_id"] for r in test})
    t2, e2 = extrapolation_split(recs, key="k", train_max=6)
    assert {r["meta"]["k"] for r in e2} == {7, 8} and len(t2) + len(e2) == len(recs)
    with pytest.raises(ValueError):
        extrapolation_split([{"id": "a", "meta": {}}])
    tr, te = order_transfer_split(recs)
    assert {r["meta"]["order"] for r in tr} == {"sorted"} and {r["meta"]["order"] for r in te} == {"shuffled"}
    assert len(tr) + len(te) == len(recs)
    assert {r["meta"]["pair_id"] for r in tr}.isdisjoint({r["meta"]["pair_id"] for r in te})
    tr, te = order_transfer_split(recs, train_value="shuffled", test_value="sorted")
    assert {r["meta"]["order"] for r in tr} == {"shuffled"}


# ------------------------------------------- stage shift and length fill (T1-D13)

_DEFAULT_SHA = "ce24adc37e05f3514f8e6749738036c59cf403bd28753aeae4258452d90c07d0"  # before the options existed


def test_compose_defaults_unchanged_by_shift_options():
    """The options are opt-in: the default stream is byte-identical to the one before them, so ``compose_x5``
    and every frozen run id stay valid, and default records carry no ``stage_base``."""
    import hashlib

    recs = _gen(["R0", "Z2", "S5"], 4, seed=81)
    assert hashlib.sha256(json.dumps(recs, ensure_ascii=False, sort_keys=True).encode()).hexdigest() == _DEFAULT_SHA
    assert recs == _gen(["R0", "Z2", "S5"], 4, seed=81, stage_base="zero", distractors="uniform")
    assert all("stage_base" not in r["meta"] for r in recs)
    with pytest.raises(ValueError):
        list(composition_records(["Z2"], per_cell=1, stage_base="high"))
    with pytest.raises(ValueError):
        list(composition_records(["Z2"], per_cell=1, distractors="many"))
    with pytest.raises(ValueError):
        composition_chain("Z2", 4, "sorted", 1, False, random.Random(0), base=5)  # stage 9 has no digit


def test_compose_stage_base_shifts_the_whole_chain():
    recs = _gen(["R0", "Z2"], 30, seed=82, stage_base="random")
    bases = defaultdict(set)
    for r in recs:
        m = r["meta"]
        b, k = m["stage_base"], m["k"]
        assert 0 <= b <= 8 - k
        bases[k].add(b)
        premises, concl = _parse_input(r["input"])
        stages = [int(t) for t in r["input"].split() if t.isdigit()]
        assert min(stages) >= b and max(stages) == b + k
        assert int(_lit_atom(concl).name[1:]) == b + k
        start = [p for p in premises if not isinstance(p, Implies)]
        assert len(start) == 1 and int(_lit_atom(start[0]).name[1:]) == b
        if m["rung"] == "R0":  # intact iff every forward link b..b+k-1 is present
            fwd = {int(p.left.name[1:]) for p in premises if isinstance(p, Implies) and not _is_spare(p)
                   and int(p.right.name[1:]) == int(p.left.name[1:]) + 1}
            assert (fwd == set(range(b, b + k))) is (r["target"] == "valid"), r["input"]
    assert bases[1] == set(range(8)) and bases[4] == set(range(5)) and bases[8] == {0}
    # every stage token occurs in chains of at most 4 links (the EX training side)
    assert {t for r in recs if r["meta"]["k"] <= 4 for t in r["input"].split() if t.isdigit()} == set("012345678")
    for a, b in _pairs(recs):
        assert a["meta"]["stage_base"] == b["meta"]["stage_base"]
        if a["meta"]["rung"] == "Z2":
            assert features_bag(a) == features_bag(b) and features_bigram(a) == features_bigram(b)


def test_compose_fill_pads_every_k_to_the_rung_target():
    assert fill_target("Z2") == 143 and fill_target("R0") == 77
    with pytest.raises(ValueError):
        fill_target("S5")
    recs = _gen(["R0", "Z2"], 60, ks=[1, 4, 8], seed=83, distractors="fill", stage_base="random")
    longest = defaultdict(int)
    for r in recs:
        m = r["meta"]
        n = len(r["input"].split())
        assert n == m["n_tokens"] <= fill_target(m["rung"]) and m["n_distractors"] >= 1
        premises, _ = _parse_input(r["input"])
        assert sum(_is_spare(p) for p in premises) == m["n_distractors"]
        longest[m["rung"], m["k"]] = max(longest[m["rung"], m["k"]], n)
    for rung in ("R0", "Z2"):
        for k in (1, 4, 8):  # short chains reach the long chains' lengths
            assert longest[rung, k] >= fill_target(rung) - 12, (rung, k, dict(longest))
    for a, b in _pairs(recs):
        assert a["meta"]["n_distractors"] == b["meta"]["n_distractors"]
        assert len(a["input"].split()) == len(b["input"].split())
        if a["meta"]["rung"] == "Z2":
            assert features_bag(a) == features_bag(b) and features_bigram(a) == features_bigram(b)


def test_compose_fill_keeps_the_distractors_consistent():
    """Regression: k = 1 items padded to the target carry about ten distractors on three spare letters, and
    four of them can contradict each other, which makes every conclusion follow. The fill skips such a link."""
    from latent_logic.logic.composition import _consistent

    assert not _consistent([("f", 3, False, "d", False), ("f", 3, False, "d", True),
                            ("f", 3, True, "e", False), ("f", 3, True, "e", True)])
    assert _consistent([("f", 3, False, "d", False), ("f", 3, False, "d", True), ("f", 3, True, "e", False)])
    for seed in range(400):  # the 2-SAT assertion inside composition_chain checks every label
        for inv in (False, True):
            composition_chain("R0", 1, "sorted", 1, inv, random.Random(seed), "p", base=3, fill_to=77)
            composition_chain("Z2", 1, "shuffled", 1, inv, random.Random(seed), "p", base=0, fill_to=143)


def test_ex_coverage_flags_what_the_old_corpus_hid():
    """The first EX batch failed its control on stage tokens 5-8, which no k <= 4 training item shows, and read
    long items out at untrained positions. ``ex_coverage`` finds both on the old construction and neither under
    T1-D13 (each rung alone, as the runs see it)."""
    from latent_logic.data.splits import ex_coverage

    for rung in ("R0", "Z2"):
        old = ex_coverage(*extrapolation_split(_gen([rung], 20, seed=84)))
        assert not old["ok"] and old["unseen_tokens"] == ["5", "6", "7", "8"]
        assert old["test_max_len"] > old["train_max_len"]
        new = ex_coverage(*extrapolation_split(_gen([rung], 300, seed=84, stage_base="random", distractors="fill")))
        assert new["ok"] and new["unseen_tokens"] == [], (rung, new)
        assert new["train_max_len"] >= new["test_max_len"]


# ------------------------------------------- fixed-width literals (T1-D15)


def test_compose_fixed_width_is_the_same_draws_with_markers():
    natural = _gen(["R0", "Z2"], 6, seed=5)
    fixed = _gen(["R0", "Z2"], 6, seed=5, literal_width="fixed")
    assert len(natural) == len(fixed)
    for a, b in zip(natural, fixed):
        assert " ".join(t for t in b["input"].split() if t != "+") == a["input"]
        assert b["meta"]["n_tokens"] == len(b["input"].split())
        assert (a["id"], a["target"]) == (b["id"], b["target"])
        assert {**b["meta"], "n_tokens": a["meta"]["n_tokens"]} == a["meta"]


def test_compose_fixed_width_moves_nothing():
    """Every literal takes three tokens, and the members of a Z2 pair differ only by a sign swapped in place."""
    recs = _gen(["Z2"], 8, seed=6, literal_width="fixed")
    pairs = {}
    for r in recs:
        pairs.setdefault(r["meta"]["pair_id"], []).append(r["input"].split())
        toks = r["input"].split()
        for i, t in enumerate(toks):
            if t.isalpha() and len(t) == 1:  # a letter: a sign before it, its stage after it
                assert toks[i - 1] in ("+", "¬") and toks[i + 1].isdigit()
    for a, b in pairs.values():
        assert len(a) == len(b)
        differ = [(x, y) for x, y in zip(a, b) if x != y]
        assert differ and all({x, y} == {"+", "¬"} for x, y in differ)


def test_compose_fixed_width_refuses_fill():
    with pytest.raises(ValueError):
        _gen(["Z2"], 1, literal_width="fixed", distractors="fill")
    with pytest.raises(ValueError):
        _gen(["Z2"], 1, literal_width="narrow")
