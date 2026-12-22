"""bind / bind_light generators and the slot_only flags (EXP-3 section 3 and acceptance item 6)."""

import copy
import re
from collections import Counter

import pytest

from latent_logic.data.bind import (
    BOTTOM,
    POOL,
    add_slot_only,
    bind_records,
    slot_only,
    slot_only_by_rule,
)
from latent_logic.data.shortcut import mutual_information
from latent_logic.logic.inference import (
    RULES,
    RULES_BY_NAME,
    atomic_substitutions,
    minimal_pair,
)

GRID = dict(n_roles=(2, 4, 6, 8, 12, 16), binding_depth=(1, 2, 3))


# ------------------------------------------------------------- independent oracle

def parse(rec):
    """premises (list of (ante, cons)), query role, depth, atom, from the input string only."""
    toks = rec["input"].split()
    i = toks.index("<sep>")
    head, query = toks[:i], toks[i + 1:]
    assert len(head) % 4 == 0
    prem = []
    for j in range(0, len(head), 4):
        a, arrow, c, semi = head[j:j + 4]
        assert arrow == "→" and semi == ";"
        prem.append((a, c))
    assert len(query) == 2
    return prem, query[0], query[1]


def lookup(prem, role, depth, x):
    cur = x
    for _ in range(depth):
        if role == "cons":
            nxt = [c for a, c in prem if a == cur]
        else:
            nxt = [a for a, c in prem if c == cur]
        assert len(nxt) <= 1, "not a partial injection"
        if not nxt:
            return BOTTOM
        cur = nxt[0]
    return cur


def split_query(tok):
    for role in ("cons", "ante"):
        if tok.startswith(role):
            rest = tok[len(role):]
            return role, int(rest) if rest else 1
    raise AssertionError(tok)


@pytest.fixture(scope="module")
def bind():
    return list(bind_records(n=6000, seed=1, **GRID))


@pytest.fixture(scope="module")
def bind_big():
    """60,000 records: ~3,500 per cell, ~48,000 answered. Plug-in MI bias is then
    ~0.005 bits for a 20x20 table (361/(2 n ln2)) and ~0.001 for a per-cell
    class-vs-count table."""
    return list(bind_records(n=60000, seed=2, **GRID))


@pytest.fixture(scope="module")
def light():
    return list(bind_records(n=6000, seed=1, control=True, **GRID))


# ------------------------------------------------------------------ slot_only

def test_slot_only_split_is_7_and_4():
    split = slot_only_by_rule()
    assert set(split) == {r.name for r in RULES}
    expected_true = {"modus_ponens", "modus_tollens", "hypothetical_syllogism", "disjunctive_syllogism",
                     "constructive_dilemma", "destructive_dilemma", "reductio"}
    assert {k for k, v in split.items() if v} == expected_true
    assert sum(split.values()) == 7 and len(split) - sum(split.values()) == 4


def test_slot_only_consistent_over_all_substitutions():
    for rule in RULES:
        flags = {slot_only(*minimal_pair(rule, sub, "x")) for sub in atomic_substitutions(rule)}
        assert len(flags) == 1, rule.name


def test_slot_only_pair_function_is_symmetric_and_token_based():
    rule = RULES_BY_NAME["modus_ponens"]
    sub = atomic_substitutions(rule)[0]
    v, s = minimal_pair(rule, sub, "x")
    assert slot_only(v, s) and slot_only(s, v)
    v2, s2 = minimal_pair(RULES_BY_NAME["addition"], atomic_substitutions(RULES_BY_NAME["addition"])[0], "y")
    assert not slot_only(v2, s2)


def _fake(pair_id, target, inp):
    return {"id": f"{pair_id}-{target}", "task": "validity", "input": inp, "target": target,
            "meta": {"pair_id": pair_id}}


def test_add_slot_only_pairs_by_pair_id():
    recs = [
        _fake("a", "valid", "p → q , p ⊢ q"), _fake("a", "invalid", "p → q , q ⊢ p"),
        _fake("b", "valid", "p ⊢ ( p ∨ q )"), _fake("b", "invalid", "p ⊢ ( p ∧ q )"),
    ]
    out = add_slot_only(recs)
    assert [r["meta"]["slot_only"] for r in out] == [True, True, False, False]


def test_add_slot_only_raises_on_colliding_pair_ids():
    # validity_records numbers pairs per call, so concatenated calls collide
    from latent_logic.data.tasks import validity_records
    a = list(validity_records(mode="atomic"))
    recs = a + list(validity_records(mode="atomic"))
    pid = a[0]["meta"]["pair_id"]
    with pytest.raises(ValueError, match=re.escape(pid)):
        add_slot_only(recs)


def test_add_slot_only_raises_on_orphan_and_nonstrict_gives_none():
    recs = [_fake("a", "valid", "p → q , p ⊢ q"), _fake("a", "invalid", "p → q , q ⊢ p"),
            _fake("lonely", "valid", "p ⊢ q")]
    with pytest.raises(ValueError, match="lonely"):
        add_slot_only(recs)
    out = add_slot_only(recs, strict=False)
    assert [r["meta"]["slot_only"] for r in out] == [True, True, None]


def test_add_slot_only_single_call_ok_and_does_not_mutate():
    from latent_logic.data.tasks import validity_records
    # validity_records already sets slot_only; strip it to test the function on unflagged records
    recs = [{**r, "meta": {k: v for k, v in r["meta"].items() if k != "slot_only"}}
            for r in validity_records(mode="atomic")]
    before = copy.deepcopy(recs)
    out = add_slot_only(recs)
    assert recs == before and "slot_only" not in recs[0]["meta"]
    assert len(out) == len(recs) and all(isinstance(r["meta"]["slot_only"], bool) for r in out)
    assert out[0] is not recs[0] and out[0]["meta"] is not recs[0]["meta"]


def test_add_slot_only_agrees_with_instance_function_on_real_records():
    from latent_logic.data.tasks import validity_records
    recs = add_slot_only(list(validity_records(mode="atomic")))
    by_rule = slot_only_by_rule()
    assert recs
    for r in recs:
        assert r["meta"]["slot_only"] == by_rule[r["meta"]["rule"]]


# ------------------------------------------------------------------ bind

def test_schema(bind):
    assert len(bind) == 6000
    ids = set()
    for r in bind:
        assert set(r) == {"id", "task", "input", "target", "meta"}
        assert r["task"] == "bind" and r["id"].startswith("bind-")
        ids.add(r["id"])
        m = r["meta"]
        for key in ("n_roles", "n_fillers", "binding_depth", "query_role", "confusable",
                    "min_steps", "depth_parallel", "steps_sequential", "control"):
            assert key in m
        assert m["control"] is False
        assert m["min_steps"] == m["depth_parallel"] == m["steps_sequential"] == m["binding_depth"]
        assert m["query_role"] in ("ante", "cons")
        assert r["target"] == BOTTOM or r["target"] in POOL
    assert len(ids) == len(bind)


def test_vocabulary_is_small(bind):
    vocab = {t for r in bind for t in r["input"].split()} | {r["target"] for r in bind}
    assert len(POOL) <= 20 and len(vocab) <= 40


def test_injection_property_and_meta_match_input(bind):
    for r in bind:
        prem, qtok, x = parse(r)
        m = r["meta"]
        assert len(prem) == m["n_roles"]
        antes = [a for a, _ in prem]
        conses = [c for _, c in prem]
        assert len(set(antes)) == len(antes), "antecedent repeated"
        assert len(set(conses)) == len(conses), "consequent repeated"
        assert all(a != c for a, c in prem)
        assert set(antes) | set(conses) <= set(POOL)
        assert m["n_fillers"] == len(set(antes) | set(conses))
        role, depth = split_query(qtok)
        assert role == m["query_role"] and depth == m["binding_depth"]
        assert m["confusable"] == (x in antes and x in conses)
        assert x in antes or x in conses, "queried atom must occur in the premises"


def test_target_by_direct_lookup(bind):
    for r in bind:
        prem, qtok, x = parse(r)
        role, depth = split_query(qtok)
        assert r["target"] == lookup(prem, role, depth, x), r["input"]


def test_depth_token_format(bind):
    toks = {r["input"].split()[-2] for r in bind}
    assert toks == {"cons", "ante", "cons2", "ante2", "cons3", "ante3"}


def test_infeasible_cells_skipped(bind):
    cells = {(r["meta"]["n_roles"], r["meta"]["binding_depth"]) for r in bind}
    assert (2, 3) not in cells and (2, 2) in cells and (16, 3) in cells
    assert all(k >= d for k, d in cells)


def test_every_cell_covered_evenly(bind):
    c = Counter((r["meta"]["n_roles"], r["meta"]["binding_depth"]) for r in bind)
    assert max(c.values()) - min(c.values()) <= 1


def test_balance_and_shares(bind):
    n = len(bind)
    bot = sum(r["target"] == BOTTOM for r in bind) / n
    assert abs(bot - 0.20) <= 0.01
    role = sum(r["meta"]["query_role"] == "ante" for r in bind) / n
    assert abs(role - 0.5) <= 0.02
    conf = sum(r["meta"]["confusable"] for r in bind) / n
    assert abs(conf - 0.5) <= 0.06
    atoms = Counter(r["target"] for r in bind if r["target"] != BOTTOM)
    n_atom = sum(atoms.values())
    assert set(atoms) == set(POOL)
    assert max(atoms.values()) / n_atom <= 1 / len(POOL) + 0.02
    # queried roles balance within the answered / unanswered classes too
    for is_bot in (True, False):
        sub = [r for r in bind if (r["target"] == BOTTOM) == is_bot]
        frac = sum(r["meta"]["query_role"] == "ante" for r in sub) / len(sub)
        assert abs(frac - 0.5) <= 0.03


def test_bottom_items_have_queried_atom_present_in_wrong_role(bind):
    # a bottom item must not be decidable from "atom absent"
    for r in bind:
        if r["target"] == BOTTOM:
            prem, _, x = parse(r)
            assert any(x in p for p in prem)


def test_determinism_and_seed_sensitivity():
    a = list(bind_records(n=300, seed=3, **GRID))
    b = list(bind_records(n=300, seed=3, **GRID))
    c = list(bind_records(n=300, seed=4, **GRID))
    assert a == b and a != c


def test_small_n_still_balanced():
    recs = list(bind_records(n_roles=(2, 4), binding_depth=(1,), n=400, seed=0))
    atoms = Counter(r["target"] for r in recs if r["target"] != BOTTOM)
    assert max(atoms.values()) / sum(atoms.values()) <= 1 / len(POOL) + 0.02


def test_n_roles_above_pool_minus_one_raises_up_front():
    # up front: raised by the call itself, before any record is consumed
    for control in (False, True):
        with pytest.raises(ValueError):
            bind_records(n_roles=(len(POOL),), binding_depth=(1,), n=10, control=control)
        with pytest.raises(ValueError):
            bind_records(n_roles=(4, len(POOL) + 3), binding_depth=(1,), n=10, control=control)
    # the largest allowed value works
    recs = list(bind_records(n_roles=(len(POOL) - 1,), binding_depth=(1,), n=20, seed=0))
    assert len(recs) == 20 and all(r["meta"]["n_roles"] == len(POOL) - 1 for r in recs)


def _by_cell(recs):
    out: dict[tuple, list] = {}
    for r in recs:
        out.setdefault((r["meta"]["n_roles"], r["meta"]["binding_depth"]), []).append(r)
    return out


def test_cap_applies_per_cell(bind):
    cells: dict[tuple, Counter] = {}
    for cell, recs in _by_cell(bind).items():
        cells[cell] = Counter(r["target"] for r in recs if r["target"] != BOTTOM)
    assert len(cells) == 17
    for cell, c in cells.items():
        uniform = sum(c.values()) / len(POOL)
        assert max(c.values()) <= 2 * uniform, (cell, c.most_common(3), uniform)


def _roles(r):
    prem, _, _ = parse(r)
    return {a for a, _ in prem}, {c for _, c in prem}


def _class_mi(recs, feature):
    """I(is-bottom ; feature) in bits (plug-in)."""
    labelled = [{"target": r["target"] == BOTTOM, "_r": r} for r in recs]
    return mutual_information(labelled, lambda w: feature(w["_r"]))


def test_bottom_class_independent_of_atom_counts_per_cell(bind_big):
    # per (k, depth) cell, ~3,500 records: plug-in bias is ~0.001 bits
    n_distinct = lambda r: len(set().union(*_roles(r)))
    shared = lambda r: len(set.intersection(*_roles(r)))
    cells = _by_cell(bind_big)
    assert len(cells) == 17 and min(len(v) for v in cells.values()) >= 3000
    for cell, recs in cells.items():
        assert _class_mi(recs, n_distinct) < 0.01, ("n_distinct", cell)
        assert _class_mi(recs, shared) < 0.01, ("shared", cell)
        assert _class_mi(recs, lambda r: r["meta"]["n_fillers"]) < 0.01, ("n_fillers", cell)
    # pooled, with (k, depth) as part of the feature
    assert _class_mi(bind_big, lambda r: (r["meta"]["n_roles"], r["meta"]["binding_depth"],
                                          n_distinct(r), shared(r))) < 0.02


def test_target_atom_independent_of_query_atom(bind_big):
    # 20x20 table over ~48,000 answered items: plug-in bias ~0.0054 bits, so < 0.01 is a real bound
    ans = [r for r in bind_big if r["target"] != BOTTOM]
    assert len(ans) > 45000
    mi = mutual_information(ans, lambda r: r["input"].split()[-1])
    assert mi < 0.01, mi


def test_cycles_occur_and_targets_can_equal_query_atom(bind_big):
    eq: Counter = Counter()
    tot: Counter = Counter()
    for r in bind_big:
        if r["target"] == BOTTOM:
            continue
        d = r["meta"]["binding_depth"]
        tot[d] += 1
        eq[d] += r["target"] == r["input"].split()[-1]
    assert eq[1] == 0  # no self-loops: one link never returns to the start
    assert eq[2] > 0 and eq[3] > 0
    assert 0.03 <= sum(eq.values()) / sum(tot.values()) <= 0.07


def test_confusable_eligible_flag(bind_big):
    # eligible <=> the cell shows every (bottom/answered) x (confusable/not) combination
    combos: dict[tuple, set] = {}
    flags: dict[tuple, set] = {}
    for cell, recs in _by_cell(bind_big).items():
        combos[cell] = {(r["target"] == BOTTOM, r["meta"]["confusable"]) for r in recs}
        flags[cell] = {r["meta"]["confusable_eligible"] for r in recs}
    full = {(b, c) for b in (True, False) for c in (True, False)}
    for cell in combos:
        assert len(flags[cell]) == 1 and isinstance(next(iter(flags[cell])), bool), cell
        assert next(iter(flags[cell])) == (combos[cell] == full), cell
    assert flags[(4, 1)] == {False} and flags[(2, 2)] == {False}
    assert flags[(8, 2)] == {True} and flags[(16, 3)] == {True}


def test_confusable_eligible_k_equals_depth_cells():
    recs = list(bind_records(n_roles=(2, 3), binding_depth=(2, 3), n=4000, seed=7))
    got = {cell: {(r["target"] == BOTTOM, r["meta"]["confusable"]) for r in rs}
           for cell, rs in _by_cell(recs).items()}
    full = {(b, c) for b in (True, False) for c in (True, False)}
    assert got[(2, 2)] != full and got[(3, 3)] == full and got[(3, 2)] == full
    assert {cell: {r["meta"]["confusable_eligible"] for r in rs}
            for cell, rs in _by_cell(recs).items()} == {(2, 2): {False}, (3, 2): {True}, (3, 3): {True}}


def test_depth_one_bottom_is_never_confusable(bind_big):
    # inherent to one lookup: cons X is bottom only if X is never an antecedent
    d1 = [r for r in bind_big if r["meta"]["binding_depth"] == 1]
    assert not any(r["meta"]["confusable"] for r in d1 if r["target"] == BOTTOM)
    assert not any(r["meta"]["confusable_eligible"] for r in d1)


# ------------------------------------------------------------------ bind_light

def test_light_schema_and_matched_premises(light):
    assert len(light) == 6000
    for r in light:
        assert set(r) == {"id", "task", "input", "target", "meta"}
        assert r["task"] == "bind_light" and r["id"].startswith("bind_light-")
        m = r["meta"]
        assert m["control"] is True
        assert m["binding_depth"] == m["min_steps"] == m["depth_parallel"] == m["steps_sequential"] == 1
        assert m["query_role"] == "ante"
        assert r["target"] in ("0", "1")
    # same length as bind at the same k
    b = list(bind_records(n=600, seed=1, **GRID))
    by_k = lambda recs: {r["meta"]["n_roles"]: len(r["input"].split()) for r in recs}
    assert by_k(b) == by_k(light)


def _parse_light(rec):
    toks = rec["input"].split()
    i = toks.index("<sep>")
    head, query = toks[:i], toks[i + 1:]
    prem = [(head[j], head[j + 2]) for j in range(0, len(head), 4)]
    assert query[0] == "has" and len(query) == 2
    return prem, query[1]


def test_light_target_by_lookup_and_injection(light):
    for r in light:
        prem, x = _parse_light(r)
        antes = [a for a, _ in prem]
        conses = [c for _, c in prem]
        assert len(set(antes)) == len(antes) and len(set(conses)) == len(conses)
        assert len(prem) == r["meta"]["n_roles"]
        assert r["target"] == ("1" if x in antes else "0")
        assert r["meta"]["confusable"] == (x in antes and x in conses)
        assert r["meta"]["n_fillers"] == len(set(antes) | set(conses))


def test_light_balanced_50_50(light):
    frac = sum(r["target"] == "1" for r in light) / len(light)
    assert abs(frac - 0.5) <= 0.02
    for k in GRID["n_roles"]:
        sub = [r for r in light if r["meta"]["n_roles"] == k]
        assert abs(sum(r["target"] == "1" for r in sub) / len(sub) - 0.5) <= 0.03


def test_light_is_deterministic():
    a = list(bind_records(n=200, seed=5, control=True, **GRID))
    b = list(bind_records(n=200, seed=5, control=True, **GRID))
    assert a == b
