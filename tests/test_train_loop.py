"""Tier 1 task 6: training loop and run directory (train/config.py, train/loop.py, scripts/train.py)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from latent_logic.models.build import budget_config, build_model, count_params, param_breakdown  # noqa: E402
from latent_logic.train import data as D  # noqa: E402
from latent_logic.train import loop as L  # noqa: E402
from latent_logic.train.config import RunConfig, run_id  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SMOKE_YAML = ROOT / "configs" / "tier1" / "smoke.yaml"
RUN_FILES = ("config.yaml", "params.json", "gate.json", "metrics.jsonl", "best.pt", "done.json")


def _script():
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_script"] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_yaml(tmp_path, **kw) -> Path:
    base = {"task": "evaluate", "split": "fh", "quick": True, "skip_gate": True, "budget": "3K", "arm": "fixed",
            "max_steps": 50, "eval_every": 25, "val_max": 500, "extra_tests": ["de"], "out_dir": str(tmp_path / "runs")}
    base.update(kw)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(base), encoding="utf-8")
    return p


def _run(tmp_path, **kw) -> Path:
    script = _script()
    cfg_path = _write_yaml(tmp_path, **kw)
    assert script.main(["--config", str(cfg_path), "--device", "cpu"]) == 0
    dirs = [d for d in (tmp_path / "runs").iterdir() if d.is_dir() and not d.name.startswith("_")]
    assert len(dirs) == 1
    return dirs[0]


def _check_run_dir(run_dir: Path, arm: str) -> dict:
    for f in RUN_FILES:
        assert (run_dir / f).exists(), f
    lines = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [m["step"] for m in lines] == [25, 50]
    for m in lines:
        assert {"step", "lr", "train_loss", "val_acc", "mean_exit_iter"} <= set(m)
        assert math.isfinite(m["train_loss"]) and 0.0 <= m["val_acc"] <= 1.0
        assert (m["mean_exit_iter"] is not None) == (arm == "looped")
    # params.json is the exact count of the model the config builds
    params = json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
    data = D.load_task("evaluate", "fh", seed=0, quick=True)
    model = build_model(budget_config(arm, "3K", len(data.vocab), data.max_len))
    assert params["counts"] == param_breakdown(model)
    assert params["total"] == count_params(model)
    done = json.loads((run_dir / "done.json").read_text(encoding="utf-8"))
    gate = json.loads((run_dir / "gate.json").read_text(encoding="utf-8"))
    assert gate["skipped"] is True and gate["passed"] is None
    assert done["run_id"] == run_dir.name
    assert done["steps"] == 50 and done["stop_reason"] == "max_steps" and done["early_stopped"] is False
    assert done["steps_per_s"] > 0
    assert done["gate"]["skipped"] is True
    t = done["test"]
    assert 0.0 <= t["acc"] <= 1.0 and t["n"] > 0
    assert set(t["by"]["eval_depth"]) <= {"0", "1", "2"} and t["by"]["eval_depth"]
    assert set(done["extra_tests"]["de"]["by"]["eval_depth"]) == {"3", "4"}
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    assert ckpt["step"] in (25, 50)
    return done


def test_smoke_run_end_to_end(tmp_path):
    run_dir = _run(tmp_path)
    done = _check_run_dir(run_dir, "fixed")
    assert "exit" not in done["test"] and "tau" not in done
    # the run directory alone rebuilds the run (task 10's report, task 8's capture)
    cfg, vocab, model = L.load_run(run_dir)
    assert run_id(cfg) == run_dir.name and vocab.answers == ["0", "1"]
    assert not model.training and count_params(model) == done["params"]
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    assert all(torch.equal(v, ckpt["model"][k]) for k, v in model.state_dict().items())


def test_looped_smoke_run(tmp_path):
    run_dir = _run(tmp_path, arm="looped")
    done = _check_run_dir(run_dir, "looped")
    assert done["tau_grid"] and len(done["tau_table"]) == len(done["tau_grid"])
    assert "tau_fallback" in done and isinstance(done["tau_fallback"], bool)
    t = done["test"]
    assert 1 <= t["exit"]["mean_iter"] <= 16 and 0.0 <= t["exit"]["rate"] <= 1.0
    assert set(t["iteration_fit"]) == {"depth_parallel", "steps_sequential", "n_correct", "n_fit"}
    assert "acc_tmax" in t
    assert "exit" in done["extra_tests"]["de"]


def test_same_config_same_run_id():
    a = RunConfig(arm="looped", budget="12K", seed=3)
    assert run_id(a) == run_id(RunConfig(arm="looped", budget="12K", seed=3, name="other label", out_dir="elsewhere"))
    assert len(run_id(a)) == 12 and int(run_id(a), 16) >= 0
    assert run_id(a) != run_id(RunConfig(arm="looped", budget="12K", seed=4))
    assert run_id(a) != run_id(RunConfig(arm="fixed", budget="12K", seed=3))
    assert run_id(a) != run_id(RunConfig(arm="looped", budget="12K", seed=3, lr=1e-3))
    assert run_id(a) != run_id(a, fingerprint="a-different-corpus")
    # an unset split seed is the run seed
    assert run_id(RunConfig(seed=2)) == run_id(RunConfig(seed=2, split_seed=2))
    assert run_id(RunConfig(seed=2)) != run_id(RunConfig(seed=2, split_seed=0))


def test_run_id_changes_with_model_or_training_code(monkeypatch):
    import latent_logic.train.config as C

    a = RunConfig(arm="looped", budget="12K", seed=3)
    before = run_id(a, fingerprint="f")
    assert C.code_fingerprint() == C.code_fingerprint()
    monkeypatch.setattr(C, "code_fingerprint", lambda: "edited-source")
    assert run_id(a, fingerprint="f") != before


def test_yaml_round_trip_and_unknown_keys(tmp_path):
    cfg = RunConfig(arm="looped", budget="50K", seed=1, extra_tests=["de"], betas=(0.9, 0.98))
    p = tmp_path / "c.yaml"
    p.write_text(cfg.to_yaml(), encoding="utf-8")
    assert RunConfig.from_yaml(p) == cfg
    with pytest.raises(ValueError, match="unknown config keys"):
        RunConfig.from_dict({"lr_typo": 1})
    with pytest.raises(ValueError, match="quick"):
        RunConfig(skip_gate=True)  # skipping the gate is for quick smoke runs only
    with pytest.raises(ValueError, match="rung"):
        RunConfig(task="compose", split="id")


def test_rerun_is_skipped(tmp_path, capsys):
    script = _script()
    cfg_path = _write_yaml(tmp_path)
    assert script.main(["--config", str(cfg_path), "--device", "cpu"]) == 0
    run_dir = next(d for d in (tmp_path / "runs").iterdir() if d.is_dir())
    before = {f: (run_dir / f).stat().st_mtime_ns for f in RUN_FILES}
    content = (run_dir / "done.json").read_bytes()
    capsys.readouterr()
    assert script.main(["--config", str(cfg_path), "--device", "cpu"]) == 0
    assert "skipped" in capsys.readouterr().out
    assert {f: (run_dir / f).stat().st_mtime_ns for f in RUN_FILES} == before
    assert (run_dir / "done.json").read_bytes() == content


def test_max_steps_override_changes_the_run(tmp_path):
    script = _script()
    cfg_path = _write_yaml(tmp_path)
    assert script.main(["--config", str(cfg_path), "--device", "cpu", "--max-steps", "25"]) == 0
    assert script.main(["--config", str(cfg_path), "--device", "cpu", "--set", "max_steps=25", "--set",
                        "arm=looped"]) == 0
    dirs = [d for d in (tmp_path / "runs").iterdir() if d.is_dir()]
    assert len(dirs) == 2
    cfgs = [yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) for d in dirs]
    assert {c["max_steps"] for c in cfgs} == {25} and {c["arm"] for c in cfgs} == {"fixed", "looped"}


# ------------------------------------------------------------------ recipe pieces


def test_lr_schedule_warmup_then_cosine_to_ten_percent():
    cfg = RunConfig(lr=2e-3, warmup=1000, max_steps=11_000, min_lr_frac=0.1)
    lr = lambda s: L.lr_at(s, cfg)  # noqa: E731
    assert lr(0) == pytest.approx(2e-3 / 1000)
    assert lr(999) == pytest.approx(2e-3)
    assert lr(1000) == pytest.approx(2e-3)
    assert lr(6000) == pytest.approx(2e-3 * 0.55)  # halfway down the cosine
    assert lr(11_000) == pytest.approx(2e-4)
    assert lr(50_000) == pytest.approx(2e-4)  # clamped past max_steps
    assert all(lr(s) >= lr(s + 1) for s in range(1000, 11_000, 97))


def test_weight_decay_only_on_matrices():
    data = D.load_task("evaluate", "fh", seed=0, quick=True)
    model = build_model(budget_config("looped", "3K", len(data.vocab), data.max_len))
    cfg = RunConfig(weight_decay=0.1, lr=1e-3)
    opt = L.make_optimizer(model, cfg)
    decayed = {id(p) for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]}
    plain = {id(p) for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]}
    allp = list(model.parameters())
    assert decayed | plain == {id(p) for p in allp} and not decayed & plain
    assert all((p.ndim >= 2) == (id(p) in decayed) for p in allp)
    assert all(g["betas"] == (0.9, 0.98) for g in opt.param_groups)
    assert any(p.ndim == 1 for p in allp)  # LayerNorm weights and biases exist, so the split is non-trivial


# ------------------------------------------------------------------ the gate re-check


def _gate_cfg(tmp_path, **kw) -> RunConfig:
    return RunConfig(task="evaluate", split="fh", quick=True, out_dir=str(tmp_path / "runs"), **kw)


def test_gate_check_runs_the_gate_rule_and_caches(tmp_path):
    cfg = _gate_cfg(tmp_path)
    first = L.gate_check(cfg)
    assert first["skipped"] is False and first["cached"] is False
    assert isinstance(first["passed"], bool) and first["rows"]
    assert {r["baseline"] for r in first["rows"]} == set(D.gate().BASELINES)
    assert first["n_train"] > 0 and first["n_test"] > 0
    cache = list((tmp_path / "runs" / "_gate_cache").glob("*.json"))
    assert len(cache) == 1
    second = L.gate_check(cfg)
    assert second["cached"] is True
    assert {k: v for k, v in second.items() if k != "cached"} == {k: v for k, v in first.items() if k != "cached"}


def test_gate_failure_stops_before_training(tmp_path, monkeypatch):
    real = L.run_baselines
    monkeypatch.setattr(L, "run_baselines",
                        lambda *a, **k: [dict(r, signed=0.6) for r in real(*a, **k)])  # every row now leaks
    cfg = _gate_cfg(tmp_path, max_steps=10, eval_every=5)
    with pytest.raises(L.GateFailure):
        L.train(cfg, device="cpu")
    run_dir = next(d for d in (tmp_path / "runs").iterdir() if d.is_dir() and not d.name.startswith("_"))
    gate = json.loads((run_dir / "gate.json").read_text(encoding="utf-8"))
    assert gate["passed"] is False and gate["failing"]
    assert not (run_dir / "metrics.jsonl").exists() and not (run_dir / "done.json").exists()


# ------------------------------------------------------------------ review fixes


def test_yaml_scientific_notation_is_a_number(tmp_path):
    # PyYAML (YAML 1.1) reads `1e-3` and `2e4` as strings; the config must still hold floats/ints and one run id
    p = tmp_path / "c.yaml"
    p.write_text("lr: 1e-3\nmax_steps: 2e4\nweight_decay: 1e-1\nwarmup: 1_000\nbetas: [0.9, 9.8e-1]\n", encoding="utf-8")
    cfg = RunConfig.from_yaml(p)
    assert cfg.lr == 1e-3 and isinstance(cfg.lr, float)
    assert cfg.max_steps == 20_000 and isinstance(cfg.max_steps, int) and cfg.betas == (0.9, 0.98)
    assert run_id(cfg) == run_id(RunConfig(lr=0.001, max_steps=20_000, weight_decay=0.1, warmup=1000))
    assert run_id(RunConfig(lr=1)) == run_id(RunConfig(lr=1.0))
    assert L.lr_at(0, cfg) == pytest.approx(1e-6)
    with pytest.raises(ValueError, match="lr"):
        RunConfig(lr="fast")
    with pytest.raises(ValueError, match="max_steps"):
        RunConfig(max_steps=10.5)


def test_gate_failure_on_a_nan_row_still_raises_gate_failure(tmp_path, monkeypatch):
    real = L.run_baselines
    monkeypatch.setattr(L, "run_baselines",
                        lambda *a, **k: [dict(r, acc=float("nan")) for r in real(*a, **k)])
    cfg = _gate_cfg(tmp_path, max_steps=10, eval_every=5)
    with pytest.raises(L.GateFailure, match="n/a"):  # not a TypeError from formatting None
        L.train(cfg, device="cpu")


def test_gate_cache_is_keyed_on_the_split_code_and_survives_a_torn_file(tmp_path, monkeypatch):
    cfg = _gate_cfg(tmp_path)
    L.gate_check(cfg)
    cache = tmp_path / "runs" / "_gate_cache"
    (first,) = list(cache.glob("*.json"))
    assert L.gate_check(cfg)["cached"] is True
    # a changed corpus/split fingerprint is a different key, never a stale pass
    monkeypatch.setattr(D, "split_fingerprint", lambda *a, **k: "another-fingerprint")
    assert L.gate_check(cfg)["cached"] is False
    assert len(list(cache.glob("*.json"))) == 2
    monkeypatch.undo()
    # a half-written cache file (crash mid-write) is recomputed, not trusted or fatal
    first.write_text('{"passed": tr', encoding="utf-8")
    again = L.gate_check(cfg)
    assert again["cached"] is False and isinstance(again["passed"], bool)
    assert json.loads(first.read_text(encoding="utf-8"))["passed"] == again["passed"]


def test_iteration_fit_uses_every_correct_item(monkeypatch):
    monkeypatch.setattr(L, "FIT_MAX_ITEMS", 10)  # bootstrap subsample far smaller than the 60 solved items
    n, T = 60, 8
    vocab = D.Vocab([D.PAD, D.BOS, D.SEP, "0", "1"], ["0", "1"])
    depths = [1 + i % 6 for i in range(n)]
    records = [{"id": str(i), "task": "evaluate", "input": "1", "target": "1" if i % 2 else "0",
                "meta": {"depth": 2, "depth_parallel": d, "steps_sequential": 2 * d}} for i, d in enumerate(depths)]
    A, B = (0.9, 0.1), (0.7, 0.3)
    probs = torch.zeros(T, n, 2)
    for i, d in enumerate(depths):
        flip = records[i]["target"] == "1"
        for t in range(1, T + 1):
            p = (A, B)[(min(t, d)) % 2]  # alternates until t = d, then stays put: first KL < tau at t = d + 1
            probs[t - 1, i] = torch.tensor(p[::-1] if flip else p)
    cfg = RunConfig(arm="looped", T_max=T)
    out = L.score(cfg, vocab, probs, records, tau=1e-2, T_max=T)
    assert out["acc"] == 1.0
    f = out["iteration_fit"]
    assert f["n_correct"] == n and f["n_fit"] == n
    assert f["depth_parallel"]["n"] == n and f["steps_sequential"]["n"] == n  # not the 10-item subsample
    assert f["depth_parallel"]["slope"] == pytest.approx(1.0) and f["steps_sequential"]["slope"] == pytest.approx(0.5)
    assert f["depth_parallel"]["slope_lo"] == pytest.approx(1.0) and f["depth_parallel"]["slope_hi"] == pytest.approx(1.0)


def test_run_id_default_fingerprint_covers_the_corpus_variant():
    """``run_id(cfg)`` (what a queue computes) must equal the id ``train()`` writes (fingerprint of the run's own
    corpus): with a corpus variant the two differed, so the queue never saw its finished runs."""
    v = RunConfig(task="compose", split="id", rung="Z2", corpus="compose_x5", quick=True, seed=1)
    assert run_id(v) == run_id(v, D.split_fingerprint(v.task, v.quick, v.corpus))
    plain = RunConfig(task="compose", split="id", rung="Z2", quick=True, seed=1)
    assert run_id(plain) == run_id(plain, D.split_fingerprint(plain.task, plain.quick))
    assert run_id(v) != run_id(plain)


# ---------------------------------------------------------------------------
# Z2 curriculum over k (docs/plans/2026-10-31-z2-curriculum.md task 2)
# ---------------------------------------------------------------------------

CURRICULUM = {"key": "k", "start": 1, "stop": 3, "threshold": 1e-9}


def _compose_run(tmp_path, **kw) -> Path:
    return _run(tmp_path, task="compose", split="id", rung="Z2", extra_tests=[], budget="12K", **kw)


def test_curriculum_stream_only_draws_open_stages():
    n = 64
    level = torch.arange(n) % 4 + 1
    enc = D.Encoded(torch.zeros((n, 3), dtype=torch.int16), torch.full((n,), 3), torch.full((n,), 2),
                    torch.zeros(n, dtype=torch.int64), level.clone(), [str(i) for i in range(n)], level)
    answer_ids = torch.tensor([0, 1])
    for stage in (1, 2, 4):
        stream = L.curriculum_stream(enc, answer_ids, 8, seed=0, stage=stage)
        seen = torch.cat([next(stream).depth for _ in range(20)])  # depth carries the level in this fixture
        assert int(seen.max()) <= stage and set(seen.tolist()) == set(range(1, stage + 1))


def test_curriculum_advances_and_records_stages(tmp_path):
    run_dir = _compose_run(tmp_path, max_steps=100, eval_every=25, curriculum=CURRICULUM)
    lines = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [m["stage"] for m in lines] == [1, 2, 3, 3]  # the stage each eval measured
    assert all(0.0 <= m["stage_val_acc"] <= 1.0 for m in lines)
    cur = json.loads((run_dir / "done.json").read_text(encoding="utf-8"))["curriculum"]
    assert [(s["k"], s["entered"], s["passed"]) for s in cur["stages"]] == [(1, 0, 25), (2, 25, 50), (3, 50, 75)]
    assert cur["k_reached"] == 3 and cur["final_stage"] == 3


def test_stage_advance_resets_patience(tmp_path, monkeypatch):
    """All-k validation that never improves after the first eval: without the curriculum, patience 50 stops the run
    at step 75; each stage advance counts as progress, so the curriculum run goes on while it advances."""
    real = L._val_metrics

    def flat(*a, **k):
        m = real(*a, **k)
        m["val_acc"] = 0.5
        return m

    monkeypatch.setattr(L, "_val_metrics", flat)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = json.loads((_compose_run(tmp_path / "a", max_steps=200, eval_every=25, patience=50)
                        / "done.json").read_text(encoding="utf-8"))
    assert plain["stop_reason"] == "early_stop" and plain["steps"] == 75
    cur = json.loads((_compose_run(tmp_path / "b", max_steps=200, eval_every=25, patience=50,
                                   curriculum=CURRICULUM) / "done.json").read_text(encoding="utf-8"))
    # advances at 25 and 50, passes the last stage at 75: progress until 75, so patience ends it at 125
    assert cur["stop_reason"] == "early_stop" and cur["steps"] == 125


def test_no_curriculum_writes_no_curriculum_fields(tmp_path):
    run_dir = _compose_run(tmp_path, max_steps=50, eval_every=25)
    lines = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not any({"stage", "stage_val_acc"} & set(m) for m in lines)
    assert "curriculum" not in json.loads((run_dir / "done.json").read_text(encoding="utf-8"))


def test_random_pos_offset_in_training_only(tmp_path, monkeypatch):
    """T1-D12: with ``pos_offset: random`` every training batch gets per-row offsets that keep each item inside the
    position table; validation and test run at offset 0 (``pos_offset`` None)."""
    seen = {"train": [], "eval": []}
    real = L.build_model

    def spy_build(mcfg):
        m = real(mcfg)
        seen["max_len"] = m.cfg.max_len
        fwd = m.forward

        def forward(ids, pad_mask, sep_index, *a, pos_offset=None, **kw):
            (seen["train"] if m.training else seen["eval"]).append((pos_offset, sep_index.detach().cpu()))
            return fwd(ids, pad_mask, sep_index, *a, pos_offset=pos_offset, **kw)

        m.forward = forward
        return m

    monkeypatch.setattr(L, "build_model", spy_build)
    _compose_run(tmp_path, max_steps=30, eval_every=15, pos_offset="random")
    max_len = seen["max_len"]
    assert seen["train"] and seen["eval"]
    assert all(o is None for o, _ in seen["eval"])
    offs = torch.cat([o.cpu() for o, _ in seen["train"]])
    seps = torch.cat([s for _, s in seen["train"]])
    assert int(offs.min()) >= 0 and int((offs + seps + 1).max()) <= max_len
    assert len(set(offs.tolist())) > 10


def test_good_run_reports_strata_and_confusion(tmp_path):
    """The production path for task good: gate corpus -> gate split -> a few training steps -> done.json with the
    task's strata, the confusion table and, for the looped arm, the exit fit against the affected count."""
    run_dir = _run(tmp_path, task="good", split="ex", arm="looped", budget="12K", extra_tests=["id"])  # 3K cannot hold 110 positions
    done = json.loads((run_dir / "done.json").read_text(encoding="utf-8"))
    t = done["test"]
    assert set(t["by"]) == {"n_affected", "n_parties", "kind", "target"}
    assert set(t["by"]["n_affected"]) == {"4", "5", "6", "7", "8"}
    assert set(t["by"]["target"]) == {"good", "bad", "mixed"}
    assert set(t["confusion"]) == {"good", "bad", "mixed"}
    assert sum(sum(row.values()) for row in t["confusion"].values()) == t["n"]
    assert "n_affected" in t["iteration_fit"]
    assert set(done["extra_tests"]["id"]["by"]["target"]) == {"good", "bad", "mixed", "neutral"}


def test_confusion_counts():
    recs = [{"target": "good"}, {"target": "good"}, {"target": "bad"}]
    assert L.confusion(recs, ["good", "mixed", "bad"]) == {"bad": {"bad": 1}, "good": {"good": 1, "mixed": 1}}
