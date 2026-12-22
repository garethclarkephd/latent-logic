"""Duplicate control, unique ids across calls, ascii style, CLI argument errors (tier-0 integration review)."""

import importlib.util
import sys
import warnings
from collections import Counter
from pathlib import Path

import pytest

from latent_logic.data import GENERATORS, TASKS
from latent_logic.data.cli import main
from latent_logic.data.dedup import STALL_LIMIT, Seen, ShortfallWarning
from latent_logic.data.io import read_jsonl

# small calls, chosen so that duplicates would occur if nothing removed them
CALLS = {
    "evaluate": dict(max_depth=1, atoms=("p", "q"), sample_depths=(2,), n_per_sampled_depth=5, max_tokens=40),
    "evaluate_pos": dict(max_depth=1, atoms=("p", "q", "r")),
    "validity": dict(mode="sampled", n_per_rule=40, max_sub_depth=1),
    "chain": dict(ks=(1, 2), per_cell=60, families=("contra_m", "flip"), family_ks=(1, 2), family_pairs=40),
    "sat": dict(n=300),
    "fixedpoint": dict(n=60, const_prob=0.5),
    "compose": dict(rungs=["R0", "Z2", "S5"], ks=[1, 2, 3], per_cell=120),
    "entail": dict(n=80),
    "entail_pos": dict(n=80),
    "bind": dict(n=600, n_roles=(2, 4), binding_depth=(1, 2)),
    "bind_light": dict(n=600, n_roles=(2, 4)),
    "good": dict(n=400, n_parties=(2,), n_options=(3,)),  # twins and their answers: tests/test_good.py
}
PAIRED = ("validity", "chain", "compose")


def _gen(task, seed=0, **over):
    return list(GENERATORS[task](**{**CALLS[task], **over}, seed=seed))


def test_calls_cover_every_task():
    assert set(CALLS) == set(TASKS)


@pytest.mark.parametrize("task", sorted(CALLS))
def test_no_duplicate_inputs_and_pairs_are_whole(task):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ShortfallWarning)
        recs = _gen(task)
    assert recs
    counts = Counter(r["input"] for r in recs)
    assert max(counts.values()) == 1, counts.most_common(1)
    if task in PAIRED:
        sizes = Counter(r["meta"]["pair_id"] for r in recs)
        assert set(sizes.values()) == {2}
        # pairs stay intact: one valid and one invalid member each, so the labels stay exactly balanced
        by_pair = {}
        for r in recs:
            by_pair.setdefault(r["meta"]["pair_id"], set()).add(r["target"])
        assert all(t == {"valid", "invalid"} for t in by_pair.values())
        assert Counter(r["target"] for r in recs)["valid"] == len(recs) // 2


@pytest.mark.parametrize("task", sorted(CALLS))
def test_ids_and_pair_ids_unique_across_seeds(task):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ShortfallWarning)
        a, b = _gen(task, seed=0), _gen(task, seed=1)
    ids = [r["id"] for r in a + b]
    assert len(set(ids)) == len(ids)
    assert all(f"-s{s}-" in r["id"] for s, recs in ((0, a), (1, b)) for r in recs)
    pairs = {s: {r["meta"]["pair_id"] for r in recs if "pair_id" in r["meta"]} for s, recs in ((0, a), (1, b))}
    assert pairs[0].isdisjoint(pairs[1])
    if task in PAIRED:
        assert pairs[0] and pairs[1]
        sizes = Counter(r["meta"]["pair_id"] for r in a + b)
        assert set(sizes.values()) == {2}  # concatenated calls never merge pairs


def test_chain_family_tags_in_ids():
    recs = _gen("chain")
    tags = {r["id"].rsplit("-s0-", 1)[0] for r in recs}
    assert tags == {"chain", "chain-contra_m", "chain-flip"}


def test_a_cell_short_of_distinct_items_emits_what_exists_and_warns():
    """A one-link chain without distractors has a few hundred distinct items: ask for far more; it must stop,
    keep pairs whole and warn instead of looping."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        recs = list(GENERATORS["chain"](ks=(1,), kinds=("mp",), per_cell=3000, max_distractors=0, seed=0))
    short = [w.message for w in caught if isinstance(w.message, ShortfallWarning)]
    assert len(short) == 1 and short[0].wanted == 3000 and 0 < short[0].got < 3000
    assert len(recs) == 2 * short[0].got
    assert len({r["input"] for r in recs}) == len(recs)
    assert set(Counter(r["meta"]["pair_id"] for r in recs).values()) == {2}
    assert Counter(r["target"] for r in recs)["valid"] == short[0].got
    assert STALL_LIMIT > 0


def test_seen_admits_pairs_whole():
    s = Seen()
    assert s.admit(["a", "b"]) and not s.admit(["c", "a"]) and "c" not in s  # nothing of a rejected unit is kept
    assert not s.admit(["d", "d"]) and s.admit(["c", "d"])


def test_bind_redraws_duplicates_keeping_class_balance():
    recs = _gen("bind", n=2000, n_roles=(2,), binding_depth=(1,))
    assert len(recs) == 2000
    assert sum(r["target"] == "⊥" for r in recs) == 400  # exactly 20%, even though k=2 depth 1 has duplicates to avoid


# ---------------------------------------------------------------- ascii style


@pytest.mark.parametrize("task", ["evaluate", "evaluate_pos", "validity", "chain", "sat", "fixedpoint", "entail",
                                  "entail_pos"])
def test_ascii_records_are_pure_ascii(task):
    recs = _gen(task, style="ascii")
    assert recs
    for r in recs:
        assert r["input"].isascii() and r["target"].isascii(), r["input"]
    if task in ("validity", "chain", "entail", "entail_pos"):
        assert all(" |- " in r["input"] for r in recs)


def test_symbolic_style_keeps_the_unicode_turnstile():
    assert all(" ⊢ " in r["input"] for r in _gen("entail"))


@pytest.mark.parametrize("task", ["compose", "bind", "bind_light"])
def test_tasks_without_an_ascii_style_say_so(task, tmp_path):
    from latent_logic.data import bind, tasks

    with pytest.raises(TypeError):
        GENERATORS[task](style="ascii", **CALLS[task])
    extra = ["--rungs", "R0"] if task == "compose" else []
    with pytest.raises(SystemExit) as e:
        main(["generate", task, *extra, "--style", "ascii", "--out", str(tmp_path / "x.jsonl")])
    assert e.value.code == 2  # no such flag
    doc = tasks.composition_records.__doc__ if task == "compose" else bind.__doc__
    assert "no ascii style" in doc.lower().replace("there is ", "")


# ----------------------------------------------------------- CLI argument errors


@pytest.mark.parametrize("argv", [
    ["evaluate_pos", "--max-depth", "1", "--atoms", "p", "q", "--ops", "not", "and"],
    ["entail_pos", "--n", "5", "--ops", "not", "and"],
    ["entail", "--n", "5", "--ops", "not"],
    ["bind", "--n", "5", "--n-roles", "25"],
])
def test_invalid_arguments_are_usage_errors_not_tracebacks(argv, tmp_path, capsys):
    out = tmp_path / "x.jsonl"
    with pytest.raises(SystemExit) as e:
        main(["generate", *argv, "--out", str(out)])
    assert e.value.code == 2
    assert "error" in capsys.readouterr().err
    assert not out.exists()  # nothing was written


def test_valid_ops_subsets_still_work(tmp_path):
    out = tmp_path / "x.jsonl"
    assert main(["generate", "entail", "--n", "20", "--ops", "and", "imp", "--out", str(out)]) == 0
    assert {r["task"] for r in read_jsonl(out)} == {"entail_pos"}


# ------------------------------------------------------------------ the gate script


def _gate():
    path = Path(__file__).resolve().parent.parent / "scripts" / "tier0_gate.py"
    spec = importlib.util.spec_from_file_location("tier0_gate", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tier0_gate"] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_gate_asserts_instead_of_deduplicating(tmp_path, monkeypatch):
    gate = _gate()
    bad = tmp_path / "chain.jsonl"
    rec = {"id": "x", "task": "chain", "input": "a b", "target": "valid", "meta": {"pair_id": "p"}}
    bad.write_text("\n".join(__import__("json").dumps(r) for r in (rec, {**rec, "id": "y"})) + "\n", encoding="utf-8")
    monkeypatch.setattr(gate, "cli_main", lambda argv: 0)  # the 'generated' file is the tampered one
    with pytest.raises(AssertionError, match="duplicate input"):
        gate.prepare("chain", True, str(tmp_path), reuse=False)


def test_gate_reuse_checks_arguments_and_source(tmp_path):
    gate = _gate()
    first = gate.prepare("chain", True, str(tmp_path), reuse=False)
    clean = tmp_path / "chain.clean.jsonl"
    stamp = clean.stat().st_mtime_ns
    again = gate.prepare("chain", True, str(tmp_path), reuse=True)
    assert again["fingerprint"] == first["fingerprint"] and clean.stat().st_mtime_ns == stamp  # reused
    # arguments differ (quick vs full) -> different fingerprint
    argv = ["generate", "chain", *gate.CORPORA["chain"].quick, "--seed", "0", "--out", "x"]
    assert gate.fingerprint(argv, True) != gate.fingerprint([*argv, "--per-cell", "99"], True)
    # a stale fingerprint is regenerated
    stats_path = tmp_path / "chain.clean.stats.json"
    import json

    st = json.loads(stats_path.read_text(encoding="utf-8"))
    st["fingerprint"] = "stale"
    stats_path.write_text(json.dumps(st), encoding="utf-8")
    third = gate.prepare("chain", True, str(tmp_path), reuse=True)
    assert third["fingerprint"] == first["fingerprint"] and clean.stat().st_mtime_ns != stamp


def test_gate_pools_small_compose_groups():
    gate = _gate()
    recs = ([{"meta": {"rung": "R0", "k": k}} for k in (1, 2, 3) for _ in range(300)]
            + [{"meta": {"rung": "R0", "k": k}} for k in (4, 5) for _ in range(3000)]
            + [{"meta": {"rung": "S5", "k": k}} for k in (1, 2) for _ in range(3000)])
    assert gate.compose_pools(recs, 400) == {"R0": 3}  # 0.2 * 300 = 60 < 440; 0.2 * 3000 = 600 is fine
    assert gate.compose_pools(recs, 100) == {"R0": 3}  # 60 < 110 still pools at the quick floor
    assert gate.compose_pools(recs, 40) == {}  # 60 >= 44: no pooling
