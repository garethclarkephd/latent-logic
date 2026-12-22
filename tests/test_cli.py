"""The production path: CLI flags in, JSONL on disk, records out (tier-0 plan task 11)."""

import json

import pytest

from latent_logic.data import GENERATORS, TASKS
from latent_logic.data.cli import main
from latent_logic.data.io import read_jsonl

# one small corpus per task, spelled as the command line a user would type
CALLS = {
    "evaluate": ["--max-depth", "1", "--atoms", "p", "q", "--sample-depths", "2", "--n-per-sampled-depth", "3",
                 "--max-tokens", "40"],
    "evaluate_pos": ["--max-depth", "1", "--atoms", "p", "q", "r"],
    "validity": ["--mode", "sampled", "--n-per-rule", "3"],
    "chain": ["--ks", "1", "2", "--per-cell", "2", "--families", "contra_m", "flip", "--family-ks", "2", "3",
              "--family-pairs", "2"],
    "sat": ["--n", "20"],
    "fixedpoint": ["--n", "20", "--const-prob", "0.5"],
    "compose": ["--rungs", "R0", "Z2", "--ks", "1", "2", "--orders", "sorted", "--per-cell", "2"],
    "entail": ["--n", "30", "--ops", "not", "and", "or", "imp"],
    "entail_pos": ["--n", "30"],
    "bind": ["--n", "30", "--n-roles", "2", "4"],
    "bind_light": ["--n", "30", "--n-roles", "2", "4"],
    "good": ["--n", "64", "--n-parties", "2", "3", "8", "--n-options", "3", "5"],
}


def _check_schema(records, task):
    assert records, task
    ids = set()
    for r in records:
        assert set(r) == {"id", "task", "input", "target", "meta"}, task
        assert r["task"] == task and r["id"] not in ids
        ids.add(r["id"])
        assert isinstance(r["input"], str) and r["input"].split() and isinstance(r["target"], str)
        assert "min_steps" in r["meta"] and r["meta"]["min_steps"] == r["meta"]["depth_parallel"], task
        assert "steps_sequential" in r["meta"], task


def test_calls_cover_every_generator():
    assert set(CALLS) == set(GENERATORS) == set(TASKS)


@pytest.mark.parametrize("task", sorted(CALLS))
def test_every_generator_reachable_from_cli(task, tmp_path):
    out = tmp_path / f"{task}.jsonl"
    assert main(["generate", task, *CALLS[task], "--out", str(out), "--seed", "1"]) == 0
    records = list(read_jsonl(out))
    _check_schema(records, task)
    json.dumps(records, ensure_ascii=False)


def test_cli_matches_the_python_api(tmp_path):
    """Flag wiring: the file holds exactly what the generator returns for the same arguments."""
    out = tmp_path / "e.jsonl"
    main(["generate", "entail", "--n", "30", "--seed", "3", "--out", str(out)])
    assert list(read_jsonl(out)) == list(GENERATORS["entail"](n=30, seed=3))
    main(["generate", "bind", "--n", "30", "--n-roles", "4", "--binding-depth", "2", "--seed", "3", "--out", str(out)])
    assert list(read_jsonl(out)) == list(GENERATORS["bind"](n=30, n_roles=(4,), binding_depth=(2,), seed=3))


def test_evaluate_flags_take_effect(tmp_path):
    out = tmp_path / "e.jsonl"
    main(["generate", "evaluate", "--max-depth", "1", "--atoms", "p", "q", "--ops", "and", "or", "--out", str(out)])
    recs = list(read_jsonl(out))
    assert {r["task"] for r in recs} == {"evaluate_pos"}  # no 'not' -> the negation-free fragment
    assert not any("¬" in r["input"] for r in recs)
    main(["generate", "evaluate", "--max-depth", "none", "--atoms", "p", "q", "r", "--sample-depths", "3",
          "--n-per-sampled-depth", "5", "--no-balance-cells", "--out", str(out)])
    recs = list(read_jsonl(out))
    # 5 sampled depth-3 formulas, each with its negation (depth 4): 10 formulas x 8 assignments
    assert len(recs) == 2 * 5 * 8 and {r["meta"]["depth"] for r in recs} == {3, 4}
    main(["generate", "evaluate", "--max-depth", "none", "--atoms", "p", "q", "r", "--sample-depths", "3",
          "--n-per-sampled-depth", "5", "--out", str(out)])
    balanced = list(read_jsonl(out))  # default: D5 cell balance drops pair-assignments
    assert 0 < len(balanced) < len(recs) and sum(r["target"] == "1" for r in balanced) * 2 == len(balanced)
    assert {r["meta"]["pair_depth"] for r in recs} == {3} and {r["meta"]["pair_role"] for r in recs} == {"pos", "neg"}
    main(["generate", "evaluate", "--max-depth", "1", "--atoms", "p", "q", "--shuffle-labels", "--out", str(out)])
    assert all(r["meta"]["label_shuffled"] for r in read_jsonl(out))


def test_exhaustive_evaluate_refusal_uses_the_paired_record_count(tmp_path, capsys):
    out = tmp_path / "x.jsonl"
    with pytest.raises(SystemExit) as e:
        main(["generate", "evaluate", "--max-depth", "3", "--out", str(out)])
    assert e.value.code == 2 and not out.exists()
    err = capsys.readouterr().err
    assert "sample_depths" in err and "records" in err
    # depth 2 at 5 atoms is 1,387,840 paired records, inside the 2M limit: not refused
    from latent_logic.data.tasks import MAX_EXHAUSTIVE_RECORDS, evaluate_record_count

    assert evaluate_record_count(5, 2) <= MAX_EXHAUSTIVE_RECORDS < evaluate_record_count(5, 3)


def test_chain_families_only_and_bind_control(tmp_path):
    out = tmp_path / "c.jsonl"
    main(["generate", "chain", "--ks", "--families", "flip", "--family-ks", "2", "--family-pairs", "3",
          "--out", str(out)])
    recs = list(read_jsonl(out))
    assert len(recs) == 6 and {r["meta"]["family"] for r in recs} == {"flip"}
    main(["generate", "bind", "--control", "--n", "20", "--n-roles", "4", "--out", str(out)])
    assert {r["task"] for r in read_jsonl(out)} == {"bind_light"}


def test_validity_records_carry_slot_only_and_concatenate(tmp_path):
    a = list(GENERATORS["validity"](mode="sampled", n_per_rule=3, seed=0))
    b = list(GENERATORS["validity"](mode="sampled", n_per_rule=3, seed=1))
    assert all(isinstance(r["meta"]["slot_only"], bool) for r in a + b)
    ids = [r["meta"]["pair_id"] for r in a + b]
    assert all(ids.count(i) == 2 for i in set(ids))  # unique per call: two members per pair, none shared
    from latent_logic.data.bind import add_slot_only

    add_slot_only(a + b)  # strict: raises if a pair id were reused
