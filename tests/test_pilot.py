"""Tier 1 task 9: the pilot queue (scripts/tier1_pilot.py). Pure planning: no training, no corpus reads."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("yaml")

from latent_logic.train.config import RunConfig, run_id  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

LRS = {("fixed", "50K"): 2e-3, ("fixed", "107K"): 1e-3, ("looped", "50K"): 4e-3, ("looped", "107K"): 2e-3}


@pytest.fixture(scope="module")
def P():
    spec = importlib.util.spec_from_file_location("tier1_pilot", ROOT / "scripts" / "tier1_pilot.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tier1_pilot"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ids(cfgs: list[RunConfig]) -> list[str]:
    return [run_id(c) for c in cfgs]


def _fake_done(out: Path, cfg: RunConfig, **extra) -> None:
    """A finished run: ``done.json`` plus one ``metrics.jsonl`` line, as ``train.loop.train`` writes them."""
    d = out / run_id(cfg)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
    done = {"steps": cfg.max_steps, "steps_per_s": 50.0, "train_time_s": cfg.max_steps / 50.0,
            "wall_s": cfg.max_steps / 50.0 + 100.0, "best_val_acc": 0.9, **extra}
    (d / "done.json").write_text(json.dumps(done), encoding="utf-8")
    (d / "metrics.jsonl").write_text(json.dumps({"step": 1000, "eval_s": 2.0}) + "\n", encoding="utf-8")


def test_queue_expands_to_expected_cells(P, tmp_path):
    thr = P.expand(P.throughput_cells(), tmp_path)
    assert len(thr) == 4
    assert {(c.arm, c.budget, c.task, c.rung, c.max_steps) for c in thr} == {
        (a, "107K", t, r, P.THROUGHPUT_STEPS) for a in ("fixed", "looped") for t, r in (("evaluate", None),
                                                                                         ("compose", "Z2"))}
    lr = P.expand(P.lr_cells(60_000, 15_000), tmp_path)
    pilot = P.expand(P.pilot_cells(60_000, 15_000, LRS), tmp_path)
    assert len(lr) == 12 and len(pilot) == 28  # EXP-1 16 (4 of them the lr runs at the chosen lr) + EXP-2 12
    ids = _ids(lr + pilot)
    assert len(set(ids)) == 36, "4 throughput runs plus 36 pilot cells"
    assert not set(ids) & set(_ids(thr))
    assert all(c.max_steps == 60_000 and c.patience == 15_000 for c in lr + pilot)
    # EXP-2 runs at the 107K evaluate pick of their arm; every evaluate fh/fn run also scores de
    for c in pilot:
        if c.task == "compose":
            assert c.budget == "107K" and c.lr == LRS[c.arm, "107K"]
        else:
            assert c.lr == LRS[c.arm, c.budget] and c.extra_tests == ["de"]
    assert sorted((c.rung, c.split, c.seed) for c in pilot if c.task == "compose" and c.arm == "fixed") == [
        ("R0", "ex", 0), ("R0", "id", 0), ("R0", "id", 1), ("Z2", "ex", 0), ("Z2", "id", 0), ("Z2", "id", 1)]

    # cells 2-4 wait for throughput; cells 3 and 4 wait for the lr pick
    st = P.plan(tmp_path)
    assert st["stage"] == "throughput" and len(st["pending"]) == 4 and st["lr"] is None
    for c in thr:
        _fake_done(tmp_path, c)
    st = P.plan(tmp_path)
    assert st["stage"] == "lr" and len(st["pending"]) == 12 and st["lr"] is None
    assert st["schedule"]["max_steps"] % 1000 == 0 and st["schedule"]["max_steps"] <= P.MAX_STEPS_CAP
    assert st["schedule"]["patience"] == min(P.PATIENCE_CAP, st["schedule"]["max_steps"] // 4 // 1000 * 1000)
    for c in st["pending"]:
        _fake_done(tmp_path, c, best_val_acc=0.9 + (0.01 if c.lr == LRS[c.arm, c.budget] else 0.0))
    st = P.plan(tmp_path)
    assert st["stage"] == "pilot" and len(st["pending"]) == 24
    assert st["lr"] == {f"{a}/{b}": v for (a, b), v in LRS.items()}
    for c in st["pending"]:
        _fake_done(tmp_path, c)
    assert P.plan(tmp_path)["stage"] == "done"


def test_schedule_arithmetic(P):
    """max_steps fills the budget: overhead + steps/s + amortised eval per run, summed over the 36 runs."""
    thr = {(a, t): {"steps_per_s": 50.0, "overhead_s": 100.0, "eval_s": 2.0} for a in ("fixed", "looped")
           for t in ("evaluate", "compose")}
    s = P.schedule(thr, gpu_hours=15.0)
    per_step = 1 / 50.0 + 2.0 / 1000
    raw = (15 * 3600 - 36 * 100.0) / (36 * per_step)
    assert s["max_steps"] == min(P.MAX_STEPS_CAP, int(raw) // 1000 * 1000)
    assert s["patience"] == min(P.PATIENCE_CAP, s["max_steps"] // 4 // 1000 * 1000)
    assert s["n_runs"] == 36
    small = P.schedule(thr, gpu_hours=3.0)
    assert small["max_steps"] < s["max_steps"] and small["patience"] == small["max_steps"] // 4 // 1000 * 1000
    with pytest.raises(ValueError):
        P.schedule(thr, gpu_hours=1.0)  # all overhead, no steps left


def test_queue_resumes(P, tmp_path):
    thr = P.expand(P.throughput_cells(), tmp_path)
    _fake_done(tmp_path, thr[0])
    # a gate failure (gate.json passed=false, no done.json) is final, not re-queued
    failed = tmp_path / run_id(thr[1])
    failed.mkdir()
    (failed / "gate.json").write_text(json.dumps({"skipped": False, "passed": False}), encoding="utf-8")
    st = P.plan(tmp_path)
    assert {run_id(c) for c in st["pending"]} == {run_id(thr[2]), run_id(thr[3])}
    assert P.status(thr[0]) == "done" and P.status(thr[1]) == "gate_failed" and P.status(thr[2]) == "pending"


def test_write_configs_reproduce_run_ids(P, tmp_path):
    """The committed cell YAMLs plus ``--seed`` give the queue's run ids (end-to-end check of the plan)."""
    cells = P.pilot_cells(60_000, 15_000, LRS)
    paths = P.write_configs(cells, tmp_path / "configs")
    assert len(paths) == len(cells) == len({p.name for p in paths})
    for cell, path in zip(cells, paths):
        for seed in cell.seeds:
            d = RunConfig.from_yaml(path).canonical()
            cfg = RunConfig.from_dict({**RunConfig.from_yaml(path).__dict__, "seed": seed})
            assert d["lr"] == cell.config["lr"]
            assert run_id(cfg) == run_id(RunConfig.from_dict({**cell.config, "seed": seed}))


def test_second_queue_refuses_to_start(P, tmp_path):
    """Two queues on one runs/ would start the same run twice; the second must exit before touching anything."""
    held = P.acquire_lock(tmp_path)
    assert held is not None
    try:
        assert P.acquire_lock(tmp_path) is None
        assert P.main(["--out-dir", str(tmp_path), "--config-dir", str(tmp_path / "configs")]) == 3
        assert not (tmp_path / "configs").exists()
    finally:
        held.close()
    again = P.acquire_lock(tmp_path)
    assert again is not None
    again.close()


def _job(rid: str, tmp_path: Path, code: str) -> tuple:
    return rid, rid, [sys.executable, "-c", code], tmp_path / f"{rid}.log"


def test_run_jobs_parallel_and_stops_on_crash(P, tmp_path):
    """``n_jobs`` runs overlap; exit 2 (gate) is final but not fatal; any other exit starts nothing new."""
    stamp = "import time; t0 = time.time(); time.sleep(1.0); open(r'{p}', 'w').write(f'{{t0}} {{time.time()}}')"
    jobs = [_job(f"r{i}", tmp_path, stamp.format(p=tmp_path / f"r{i}.t")) for i in range(3)]
    lines = []
    assert P.run_jobs(jobs, 3, lines.append) == 0
    spans = [tuple(map(float, (tmp_path / f"r{i}.t").read_text().split())) for i in range(3)]
    assert max(s for s, _ in spans) < min(e for _, e in spans), f"runs did not overlap: {spans}"

    seq = [_job("gate", tmp_path, "import sys; sys.exit(2)"), _job("crash", tmp_path, "import sys; sys.exit(1)"),
           _job("never", tmp_path, f"open(r'{tmp_path / 'never.t'}', 'w')")]
    lines = []
    assert P.run_jobs(seq, 1, lines.append) == 1
    assert not (tmp_path / "never.t").exists()
    assert any("gate failure" in x for x in lines) and any("queue stopped" in x for x in lines)


# ---------------------------------------------------------------------------
# task 10: the pilot report (scripts/tier1_report.py)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def R():
    spec = importlib.util.spec_from_file_location("tier1_report", ROOT / "scripts" / "tier1_report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tier1_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def _cell_counts(n: int, k: int) -> dict:
    return {"n": n, "k": k, "acc": k / n, "lo": k / n - 0.01, "hi": min(1.0, k / n + 0.01)}


def _fixture_run(out: Path, rid: str, cfg: dict, done: dict) -> Path:
    d = out / rid
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(RunConfig.from_dict(cfg).to_yaml(), encoding="utf-8")
    (d / "done.json").write_text(json.dumps({"run_id": rid, **done}), encoding="utf-8")
    (d / "gate.json").write_text(json.dumps(done["gate"]), encoding="utf-8")
    (d / "params.json").write_text(json.dumps({"total": done["params"]}), encoding="utf-8")
    (d / "metrics.jsonl").write_text(json.dumps({"step": 1000, "val_acc": 0.9, "eval_s": 1.0}) + "\n", encoding="utf-8")
    return d


def test_report_builds_from_fixture_runs(R, tmp_path):
    """Two fixture runs -> every table header; an empty stratum prints ``n = 0`` (a depth with no test items,
    a k with no items, and an H4 stratum with no formulas), never a crash."""
    base = {"steps": 3000, "best_step": 2000, "best_val_acc": 0.9, "stop_reason": "early_stop", "early_stopped": True,
            "steps_per_s": 40.0, "train_time_s": 75.0, "wall_s": 100.0, "params": 49_896, "d": 28,
            "gate": {"skipped": False, "passed": True, "cached": False, "seconds": 3.0, "reason": None}}
    fit = {"rho": 0.4, "slope": 0.35, "intercept": 1.9, "slope_lo": 0.3, "slope_hi": 0.4, "n": 90}
    looped = _fixture_run(tmp_path, "aaaaaaaaaaaa", {
        "task": "evaluate", "split": "fh", "arm": "looped", "budget": "50K", "seed": 0, "lr": 2e-3,
        "max_steps": 3000, "patience": 1000, "extra_tests": ["de"], "name": "tier1-exp1"}, {
        **base, "params": 50_048, "d": 64,
        "test": {"acc": 0.9, "n": 100, "lo": 0.83, "hi": 0.94,
                 "by": {"eval_depth": {"1": _cell_counts(10, 8), "2": _cell_counts(90, 82)}},
                 "acc_tmax": 0.91, "exit": {"n": 100, "n_early": 99, "rate": 0.99, "lo": 0.95, "hi": 1.0, "mean_iter": 3.1},
                 "iteration_fit": {"depth_parallel": fit, "steps_sequential": fit, "n_correct": 90, "n_fit": 90}},
        "extra_tests": {"de": {"acc": 0.5, "n": 40, "lo": 0.35, "hi": 0.65, "by": {"eval_depth": {"3": _cell_counts(40, 20)}},
                               "acc_tmax": 0.5, "exit": {"n": 40, "n_early": 40, "rate": 1.0, "lo": 0.9, "hi": 1.0, "mean_iter": 3.3}}},
        "T_max": 16, "tau": 0.01, "tau_fallback": False})
    compose = _fixture_run(tmp_path, "bbbbbbbbbbbb", {
        "task": "compose", "split": "id", "rung": "Z2", "arm": "fixed", "budget": "107K", "seed": 0, "lr": 1e-3,
        "max_steps": 3000, "patience": 1000, "name": "tier1-exp2"}, {
        **base, "params": 107_008, "d": 44,
        "test": {"acc": 0.6, "n": 60, "lo": 0.47, "hi": 0.71,
                 "by": {"k": {"1": _cell_counts(20, 19), "2": _cell_counts(20, 10), "3": _cell_counts(20, 7)},
                        "rung": {"Z2": _cell_counts(60, 36)}}},
        "extra_tests": {}})

    # H4 on a synthetic looped capture: 4 formulas, 3 iterations; every target centroid <= 1, so the
    # climbing stratum is empty
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    coeffs = torch.randn(4, 32, 3, 8, generator=g)
    h4 = R.h4_reading(coeffs, depth=[1, 2, 2, 2], target_centroid=[1.0, 0.5, 1.0, 0.0])
    assert h4["climbing"]["n"] == 0 and h4["rest"]["n"] == 4 and h4["all"]["n"] == 4
    assert all(1 <= t <= 3 for t in h4["t_star"])
    probes = {"probe_sets": {"fh": {"n": 4, "n_common": 4}},
              "floor": {"fh": {"50K": {"looped": {"mean": 1.0, "ci": [1.0, 1.0], "mean_excl_empty": 0.96,
                                                  "ci_excl_empty": [0.95, 0.97], "mean_mismatched_excl_empty": 0.96,
                                                  "mean_degree_profile": 0.99, "n_models": 5, "n_formulas": 4}}}},
              "h3": [], "h4": [{"run_id": "aaaaaaaaaaaa", "split": "fh", "arm": "looped", "budget": "50K", "seed": 0,
                                **{k: v for k, v in h4.items() if k != "t_star"}}],
              "population": {"n": 0, "by_depth": [], "spearman_centroid": float("nan"),
                             "spearman_degree": float("nan"), "spearman_settle": float("nan")}}

    runs = R.load_runs([looped, compose])
    text = R.render(runs, probes, lr={"looped/50K": 2e-3, "fixed/107K": 1e-3})
    for header in R.TABLE_HEADERS:
        assert f"## {header}" in text, header
    assert "n = 0" in text
    assert "aaaaaaaaaaaa" in text and "bbbbbbbbbbbb" in text
    # without probes the probe tables say so instead of crashing
    assert "not computed" in R.render(runs, None, lr=None)


# ---------------------------------------------------------------------------
# run manifests (compose re-pilot plan task 1)
# ---------------------------------------------------------------------------

def _manifest(path: Path, runs: dict, fingerprint: str = "f" * 16, report_stage: str = "pilot") -> Path:
    path.write_text(json.dumps({"name": "fixture", "report_stage": report_stage, "commit": "abc1234",
                                "code_fingerprint": fingerprint, "lr": {"looped/50K": 2e-3}, "runs": runs}),
                    encoding="utf-8")
    return path


def test_report_reads_manifest(P, R, tmp_path):
    """The report's run list comes from the manifest, not from run ids recomputed under the current code."""
    out = tmp_path / "runs"
    for rid in ("aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"):
        (out / rid).mkdir(parents=True)
    m = _manifest(tmp_path / "m.json", {"aaaaaaaaaaaa": {"stage": "pilot"}, "bbbbbbbbbbbb": {"stage": "lr"}})
    dirs, lr = R.manifest_run_dirs(m, out)
    assert [d.name for d in dirs] == ["aaaaaaaaaaaa"] and lr == {"looped/50K": 2e-3}
    assert [d.name for d in P.manifest_run_dirs(m, out, stage=None)] == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]


def test_freeze_records_runs_and_fingerprint(P, tmp_path):
    thr = P.expand(P.throughput_cells(), tmp_path)
    for c in thr:
        _fake_done(tmp_path, c)
    st = P.plan(tmp_path)
    m = P.freeze(st, tmp_path / "m.json", name="fixture", report_stage="pilot")
    d = json.loads(m.read_text(encoding="utf-8"))
    from latent_logic.train.config import code_fingerprint
    assert d["code_fingerprint"] == code_fingerprint() and d["report_stage"] == "pilot"
    assert set(d["runs"]) == set(st["runs"]) and all("config" in v and "stage" in v for v in d["runs"].values())


def test_queue_refuses_after_code_change(P, tmp_path):
    """A frozen manifest from other code: the queue must not re-run the stage under new run ids."""
    m = _manifest(tmp_path / "m.json", {}, fingerprint="0" * 16)
    assert P.main(["--out-dir", str(tmp_path / "runs"), "--config-dir", str(tmp_path / "configs"),
                   "--manifest", str(m)]) == 4
    assert not (tmp_path / "configs").exists()


# ---------------------------------------------------------------------------
# compose re-pilot runner (scripts/compose_repilot.py; re-pilot plan tasks 4-5)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def Q():
    spec = importlib.util.spec_from_file_location("compose_repilot", ROOT / "scripts" / "compose_repilot.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compose_repilot"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_repilot_cells(Q, tmp_path):
    cfgs = Q.expand_cells(Q.repilot_cells(), tmp_path)
    assert len(cfgs) == 8 and len({run_id(c) for c in cfgs}) == 8
    assert {(c.rung, c.arm, c.seed) for c in cfgs} == {(r, a, s) for r in ("R0", "Z2") for a in ("fixed", "looped")
                                                       for s in (0, 1)}
    assert all((c.task, c.split, c.corpus, c.budget, c.max_steps, c.patience, c.lr) ==
               ("compose", "id", "compose_x5", "107K", 200_000, 20_000, 1e-3) for c in cfgs)
    # the primary reading (arm 1 flat on R0) is available first
    assert [(c.rung, c.arm) for c in cfgs[:2]] == [("R0", "fixed")] * 2
    thr = Q.expand_cells(Q.throughput_cells(), tmp_path)
    assert len(thr) == 6 and all(c.max_steps == Q.THROUGHPUT_STEPS and c.corpus == "compose_x5" for c in thr)
    assert not {run_id(c) for c in thr} & {run_id(c) for c in cfgs}


def test_repilot_resumes(Q, P, tmp_path):
    st = Q.plan(tmp_path)
    assert st["stage"] == "throughput_alone" and len(st["pending"]) == 4
    for c in st["pending"]:
        _fake_done(tmp_path, c)
    st = Q.plan(tmp_path)
    assert st["stage"] == "throughput_pair" and len(st["pending"]) == 2
    for c in st["pending"]:
        _fake_done(tmp_path, c)
    st = Q.plan(tmp_path)
    assert st["stage"] == "repilot" and len(st["pending"]) == 8 and st["jobs"] in (1, 2)
    _fake_done(tmp_path, st["pending"][0])
    st = Q.plan(tmp_path)
    assert len(st["pending"]) == 7
    for c in st["pending"]:
        _fake_done(tmp_path, c)
    assert Q.plan(tmp_path)["stage"] == "done"


def test_repilot_jobs_rule(Q):
    """Two at once only if the pair finishes the two runs >= 1.3x sooner than running them one after the other."""
    alone = {"fixed": 100.0, "looped": 200.0}  # train seconds for the throughput steps
    assert Q.jobs_from_throughput(alone, {"fixed": 150.0, "looped": 220.0}) == 2  # 300 / 220 = 1.36
    assert Q.jobs_from_throughput(alone, {"fixed": 190.0, "looped": 260.0}) == 1  # 300 / 260 = 1.15


# ---------------------------------------------------------------------------
# compose re-pilot report (scripts/repilot_report.py; re-pilot plan task 7)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def RR():
    spec = importlib.util.spec_from_file_location("repilot_report", ROOT / "scripts" / "repilot_report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["repilot_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def _run(rung: str, arm: str, seed: int, acc_by_k: dict, loss_end: float = 0.01, best_val: float = 0.99) -> dict:
    by_k = {str(k): {"n": 400, "k": round(a * 400), "acc": round(a * 400) / 400, "lo": a - 0.03, "hi": min(1, a + 0.03)}
            for k, a in acc_by_k.items()}
    return {"id": f"{rung}{arm}{seed}", "cfg": {"task": "compose", "split": "id", "rung": rung, "arm": arm, "seed": seed,
                                                 "budget": "107K"},
            "done": {"test": {"by": {"k": by_k}}, "best_val_acc": best_val}, "loss_end": loss_end}


def test_primary_reading_needs_every_k_on_every_seed(RR):
    flat = {k: 0.97 for k in range(1, 9)}
    runs = [_run("R0", "fixed", 0, flat), _run("R0", "fixed", 1, flat)]
    r = RR.primary_reading(runs)
    assert r["holds"] and [s["holds"] for s in r["seeds"]] == [True, True]
    dip = {**flat, 8: 0.94}
    r = RR.primary_reading([_run("R0", "fixed", 0, flat), _run("R0", "fixed", 1, dip)])
    assert not r["holds"] and r["seeds"][1]["worst_k"] == 8 and r["seeds"][1]["worst_acc"] == pytest.approx(0.94)
    with pytest.raises(ValueError):
        RR.primary_reading([_run("R0", "fixed", 0, flat)])  # one seed is not the pre-registered reading


def test_regime_classification(RR):
    assert RR.regime(loss_end=0.01, best_val=0.99) == "fits and generalises"
    assert RR.regime(loss_end=0.01, best_val=0.60) == "memorises"
    assert RR.regime(loss_end=0.30, best_val=0.60) == "does not fit"


def test_repilot_queue_stops_when_runs_do_not_land(Q, tmp_path, monkeypatch):
    """A round of jobs that exits 0 but leaves the same runs pending (a run id the queue computes differently from
    the one train.py writes) must stop the queue, not loop."""
    monkeypatch.setattr(Q.P, "run_jobs", lambda jobs, n, log: 0)
    assert Q.main(["--out-dir", str(tmp_path / "runs"), "--config-dir", str(tmp_path / "configs"),
                   "--manifest", str(tmp_path / "m.json")]) == 1


def test_fit_note_flags_a_rung_no_run_fits(RR):
    """Z2 accuracies are a reading about depth only if the runs fit their training sets; when none does, the report
    says so, with the steps early stopping ended them at."""
    chance = {k: 0.5 for k in range(1, 9)}
    runs = []
    for arm, seed, steps, best in (("fixed", 0, 33_000, 13_000), ("looped", 1, 21_000, 1_000)):
        r = _run("Z2", arm, seed, chance, loss_end=0.6932, best_val=0.50)
        r["cfg"]["max_steps"] = 200_000
        r["done"].update(steps=steps, best_step=best, stop_reason="early_stop")
        runs.append(r)
    note = RR.fit_note(runs, "Z2", loss=lambda r: r["loss_end"])
    assert "No Z2 run fits its training set" in note
    assert "21,000–33,000 of 200,000" in note and "1,000–13,000" in note
    runs[0]["loss_end"] = 0.01
    assert RR.fit_note(runs, "Z2", loss=lambda r: r["loss_end"]) is None  # one run fits: no note


def test_repilot_refuses_after_code_change(Q, tmp_path):
    """Curriculum plan task 1: the re-pilot is frozen; a later code change must not retrain it under new run ids."""
    m = _manifest(tmp_path / "m.json", {}, fingerprint="0" * 16, report_stage="repilot")
    assert Q.main(["--out-dir", str(tmp_path / "runs"), "--config-dir", str(tmp_path / "configs"),
                   "--manifest", str(m)]) == 4
    assert not (tmp_path / "configs").exists()


# ---------------------------------------------------------------------------
# Z2 curriculum runner (scripts/compose_curriculum.py; curriculum plan tasks 3-4)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def C():
    spec = importlib.util.spec_from_file_location("compose_curriculum", ROOT / "scripts" / "compose_curriculum.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compose_curriculum"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_curriculum_cells(C, tmp_path):
    cfgs = C.expand_cells(C.curriculum_cells(), tmp_path)
    assert len(cfgs) == 4 and len({run_id(c) for c in cfgs}) == 4
    assert {(c.arm, c.seed) for c in cfgs} == {(a, s) for a in ("fixed", "looped") for s in (0, 1)}
    assert all((c.task, c.split, c.rung, c.corpus, c.budget, c.max_steps, c.patience, c.lr) ==
               ("compose", "id", "Z2", "compose_x5", "107K", 200_000, 20_000, 1e-3) for c in cfgs)
    assert all(c.curriculum == {"key": "k", "start": 1, "stop": 8, "threshold": 0.95} for c in cfgs)
    smoke = C.expand_cells(C.smoke_cells(), tmp_path)
    assert len(smoke) == 2 and all((c.max_steps, c.patience, c.seed) == (2_000, 0, 0) and c.curriculum for c in smoke)
    assert not {run_id(c) for c in smoke} & {run_id(c) for c in cfgs}


def test_curriculum_resumes(C, tmp_path):
    st = C.plan(tmp_path)
    assert st["stage"] == "smoke" and len(st["pending"]) == 2
    for c in st["pending"]:
        _fake_done(tmp_path, c)
    st = C.plan(tmp_path)
    assert st["stage"] == "curriculum" and len(st["pending"]) == 4
    _fake_done(tmp_path, st["pending"][0])
    assert len(C.plan(tmp_path)["pending"]) == 3
    for c in C.plan(tmp_path)["pending"]:
        _fake_done(tmp_path, c)
    assert C.plan(tmp_path)["stage"] == "done"


def test_curriculum_queue_refuses_after_code_change(C, tmp_path):
    m = _manifest(tmp_path / "m.json", {}, fingerprint="0" * 16, report_stage="curriculum")
    assert C.main(["--out-dir", str(tmp_path / "runs"), "--config-dir", str(tmp_path / "configs"),
                   "--manifest", str(m)]) == 4
    assert not (tmp_path / "configs").exists()


# ---------------------------------------------------------------------------
# EX runner (scripts/compose_ex.py; extrapolation plan task 2, T1-D12)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def E():
    spec = importlib.util.spec_from_file_location("compose_ex", ROOT / "scripts" / "compose_ex.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compose_ex"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ex_cells(E, C, tmp_path):
    cfgs = E.expand_cells(E.ex_cells(), tmp_path)
    assert len(cfgs) == 8 and len({run_id(c) for c in cfgs}) == 8
    assert {(c.rung, c.arm, c.seed) for c in cfgs} == {(r, a, s) for r in ("R0", "Z2") for a in ("fixed", "looped")
                                                       for s in (0, 1)}
    assert [c.rung for c in cfgs[:4]] == ["R0"] * 4  # the control runs first
    assert all((c.task, c.split, c.corpus, c.budget, c.max_steps, c.patience, c.lr, c.pos_offset) ==
               ("compose", "ex", "compose_x5", "107K", 200_000, 20_000, 1e-3, "random") for c in cfgs)
    assert all(c.curriculum == {"key": "k", "start": 1, "stop": 4, "threshold": 0.95} for c in cfgs)
    smoke = E.expand_cells(E.smoke_cells(), tmp_path)
    assert len(smoke) == 2 and all((c.rung, c.max_steps, c.patience, c.seed, c.pos_offset) ==
                                   ("Z2", 2_000, 0, 0, "random") for c in smoke)
    ids = {run_id(c) for c in cfgs}
    assert not ids & {run_id(c) for c in smoke}
    assert not ids & {run_id(c) for c in C.expand_cells(C.curriculum_cells(), tmp_path)}


def test_ex_resumes(E, tmp_path):
    st = E.plan(tmp_path)
    assert st["stage"] == "smoke" and len(st["pending"]) == 2
    for c in st["pending"]:
        _fake_done(tmp_path, c)
    st = E.plan(tmp_path)
    assert st["stage"] == "ex" and len(st["pending"]) == 8
    for c in st["pending"]:
        _fake_done(tmp_path, c)
    assert E.plan(tmp_path)["stage"] == "done"


def test_ex_queue_refuses_after_code_change(E, tmp_path):
    m = _manifest(tmp_path / "m.json", {}, fingerprint="0" * 16, report_stage="ex")
    assert E.main(["--out-dir", str(tmp_path / "runs"), "--config-dir", str(tmp_path / "configs"),
                   "--manifest", str(m)]) == 4
    assert not (tmp_path / "configs").exists()


def test_ex_shift_cells(E, tmp_path):
    """T1-D13: the shift variant's 8 runs are R0 first, on ``compose_shift``, offsets off, and share no run id with
    the first EX batch."""
    cfgs = E.expand_cells(E.ex_cells("shift"), tmp_path)
    assert len(cfgs) == 8 and len({run_id(c) for c in cfgs}) == 8
    assert [c.rung for c in cfgs[:4]] == ["R0"] * 4
    assert all((c.task, c.split, c.corpus, c.pos_offset, c.budget, c.max_steps, c.patience, c.lr) ==
               ("compose", "ex", "compose_shift", None, "107K", 200_000, 20_000, 1e-3) for c in cfgs)
    assert all(c.curriculum == {"key": "k", "start": 1, "stop": 4, "threshold": 0.95} for c in cfgs)
    smoke = E.expand_cells(E.smoke_cells("shift"), tmp_path)
    assert len(smoke) == 2 and all((c.rung, c.corpus, c.pos_offset, c.max_steps, c.patience) ==
                                   ("Z2", "compose_shift", None, 2_000, 0) for c in smoke)
    assert not {run_id(c) for c in cfgs} & {run_id(c) for c in E.expand_cells(E.ex_cells(), tmp_path)}
    st = E.plan(tmp_path, variant="shift")
    assert st["stage"] == "smoke" and st["schedule"]["corpus"] == "compose_shift"


def test_ex_coverage_refuses(E, tmp_path, monkeypatch):
    """An unseen test token, or a test input longer than every training input, stops the shift queue (exit 5)
    before it writes a config."""
    def rec(i, text):
        return {"id": i, "task": "compose", "input": text, "target": "valid", "meta": {}}

    test = [rec("t", "x 0 , x 4 → x 5 ⊢ x 5")]
    monkeypatch.setattr(E.D, "load_records", lambda *a, **kw: ([rec("a", "x 0 , x 0 → x 1 ⊢ x 1")], [], test, "fp"))
    args = ["--variant", "shift", "--out-dir", str(tmp_path / "runs"), "--config-dir", str(tmp_path / "configs"),
            "--manifest", str(tmp_path / "m.json")]
    assert E.main(args) == 5 and not (tmp_path / "configs").exists()
    log = (tmp_path / "runs" / "_ex_shift" / "queue.log").read_text(encoding="utf-8")
    assert "coverage check failed" in log and "'4', '5'" in log
    short = [rec("b", "x 4 , x 5 → x 0 ⊢")]  # every test token, but shorter than the test input
    monkeypatch.setattr(E.D, "load_records", lambda *a, **kw: (short, [], test, "fp"))
    assert len(E.coverage()) == 4  # 2 rungs x 2 split seeds
    covered = [rec("c", "x 0 , x 4 → x 5 , x 1 ⊢ x 1")]
    monkeypatch.setattr(E.D, "load_records", lambda *a, **kw: (covered, [], test, "fp"))
    assert E.coverage() == []


# ---------------------------------------------------------------------------
# Z2 curriculum report (scripts/curriculum_report.py; curriculum plan task 5)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def CR():
    spec = importlib.util.spec_from_file_location("curriculum_report", ROOT / "scripts" / "curriculum_report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["curriculum_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def _stages(passed_through: int, stop: int = 8) -> list[dict]:
    """Stages 1..passed_through passed at 10K steps apart, the next one entered and not passed."""
    out, step = [], 0
    for k in range(1, min(passed_through + 1, stop) + 1):
        passed = step + 10_000 if k <= passed_through else None
        out.append({"k": k, "entered": step, "passed": passed})
        step = passed or step
    return out


def _cur_run(arm: str, seed: int, passed_through: int) -> dict:
    r = _run("Z2", arm, seed, {k: (0.97 if k <= passed_through else 0.5) for k in range(1, 9)})
    st = _stages(passed_through)
    r["done"]["curriculum"] = {"key": "k", "start": 1, "stop": 8, "threshold": 0.95, "stages": st,
                               "final_stage": st[-1]["k"], "k_reached": passed_through}
    return r


def test_k_reached(CR):
    assert CR.k_reached({"curriculum": {"stages": _stages(0)}}) == 0
    assert CR.k_reached({"curriculum": {"stages": _stages(5)}}) == 5
    assert CR.k_reached({"curriculum": {"stages": _stages(8)}}) == 8
    assert [s["k"] for s in _stages(8)] == list(range(1, 9)) and [s["k"] for s in _stages(5)] == list(range(1, 7))


def test_curriculum_primary_reading(CR):
    runs = [_cur_run("fixed", 0, 5), _cur_run("fixed", 1, 0), _cur_run("looped", 0, 8), _cur_run("looped", 1, 8)]
    r = CR.primary_reading(runs)
    assert not r["holds"] and [x["run"] for x in r["failing"]] == ["Z2fixed1"]
    assert {x["run"] for x in r["passing"]} == {"Z2fixed0", "Z2looped0", "Z2looped1"}
    text = CR.depth_readings(r["passing"])
    assert "Z2fixed1" not in text and "k_reached 5" in text and "under a curriculum" in text
    none = CR.primary_reading([_cur_run("fixed", 0, 0), _cur_run("looped", 0, 0)])
    assert not none["passing"] and len(none["failing"]) == 2


def test_curriculum_report_renders(CR, monkeypatch):
    """The whole report renders from fixture runs; with no run past stage 1, (ii) reads nothing and (iv) appears."""
    def full(r):
        r["cfg"]["max_steps"] = 200_000
        r["done"].update(steps=60_000, best_step=40_000, stop_reason="early_stop", n_train=69_120, params=107_000, d=44)
        r["gate"] = {"skipped": False, "passed": True, "cached": True, "seconds": 20.0}
        return r

    monkeypatch.setattr(CR.RR, "loss_end", lambda r: r.get("loss_end", 0.01))
    cur = [full(_cur_run("fixed", 0, 5)), full(_cur_run("fixed", 1, 4)), full(_cur_run("looped", 0, 8)),
           full(_cur_run("looped", 1, 8))]
    rep = [full(_run("Z2", a, s, {k: 0.5 for k in range(1, 9)}, loss_end=0.6932, best_val=0.5))
           for a in ("fixed", "looped") for s in (0, 1)]
    text = CR.render(cur, rep, None, {"commit": "abc1234", "code_fingerprint": "f" * 16})
    assert "**Condition (i) holds.**" in text and "k_reached 5" in text and "(iv)" not in text
    assert "0 → 10,000" in text and "40,000 → not passed" in text  # timeline cells
    none = [full(_cur_run(a, s, 0)) for a in ("fixed", "looped") for s in (0, 1)]
    text = CR.render(none, rep, None, {})
    assert "does not hold on 4 of 4 runs" in text and "No run passed stage 1" in text and "## (iv)" in text


# --- exit iteration by k (docs/plans/2026-11-01-z2-extrapolation.md task 1) -----------------------------------


@pytest.fixture(scope="module")
def EK():
    spec = importlib.util.spec_from_file_location("exit_by_k", ROOT / "scripts" / "exit_by_k.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("exit_by_k", mod)
    spec.loader.exec_module(mod)
    return mod


def _exit_fixture():
    """Three items over T = 4: a k = 1 item that settles at t = 1 (exit 2, right), a k = 2 item that flips at
    t = 2 (exit 3, wrong at T = 1 only), and a k = 2 item that settles on the wrong answer (exit 2)."""
    import torch
    a, b = [0.9, 0.1], [0.2, 0.8]
    probs = torch.tensor([[a, b, a], [a, a, a], [a, a, a], [a, a, a]])  # [T, N, 2]
    labels = torch.tensor([0, 0, 1])
    records = [{"meta": {"k": 1, "depth_parallel": 1, "steps_sequential": 1}},
               {"meta": {"k": 2, "depth_parallel": 2, "steps_sequential": 2}},
               {"meta": {"k": 2, "depth_parallel": 2, "steps_sequential": 2}}]
    return probs, labels, records


def test_exit_by_k_rows(EK):
    probs, labels, records = _exit_fixture()
    res = EK.exit_by_k(probs, labels, records, tau=1e-3, n_boot=0)
    assert res["T_max"] == 4 and res["tau"] == 1e-3
    r1, r2 = res["rows"][1], res["rows"][2]
    assert r1 == {"n": 1, "mean_exit": 2.0, "hist": {2: 1}, "acc_exit": 1.0, "acc_T": [1.0, 1.0, 1.0, 1.0]}
    assert r2["n"] == 2 and r2["mean_exit"] == 2.5 and r2["hist"] == {2: 1, 3: 1}
    assert r2["acc_exit"] == 0.5 and r2["acc_T"] == [0.0, 0.5, 0.5, 0.5]
    assert res["acc_exit"] == pytest.approx(2 / 3)
    text = EK.render([("looped s1 `abc`", res)])
    assert "2.50" in text and "| 2 |" in text and "looped s1" in text


def test_exit_by_k_fit(EK):
    from latent_logic.eval.metrics import iteration_fit
    probs, labels, records = _exit_fixture()
    res = EK.exit_by_k(probs, labels, records, tau=1e-3, n_boot=0)
    # the fit runs on the items solved at their exit: item 0 (depth 1, exit 2) and item 1 (depth 2, exit 3)
    want = iteration_fit([2, 3], [1, 2], n_boot=0)
    assert res["fit"]["depth_parallel"]["slope"] == pytest.approx(want["slope"]) == pytest.approx(1.0)
    assert res["fit"]["steps_sequential"]["n"] == 2


# --- EX report (scripts/ex_report.py; extrapolation plan task 3) ------------------------------------------------


@pytest.fixture(scope="module")
def XR():
    spec = importlib.util.spec_from_file_location("ex_report", ROOT / "scripts" / "ex_report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ex_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ex_run(rung: str, arm: str, seed: int, acc: float | dict, passed_through: int = 4) -> dict:
    """An EX run: test on k = 5..8 only (``acc`` one value or per k), curriculum 1..4 passed through
    ``passed_through``, and the fields the report tables read."""
    acc = acc if isinstance(acc, dict) else {k: acc for k in range(5, 9)}
    r = _run(rung, arm, seed, acc)
    r["cfg"].update(split="ex", max_steps=200_000)
    st = _stages(passed_through, stop=4)
    r["done"]["curriculum"] = {"key": "k", "start": 1, "stop": 4, "threshold": 0.95, "stages": st,
                               "final_stage": st[-1]["k"], "k_reached": passed_through}
    r["done"].update(steps=60_000, best_step=40_000, stop_reason="early_stop", n_train=43_200, params=107_000, d=44)
    r["done"]["test"]["acc"] = sum(acc.values()) / len(acc)
    if arm == "looped":
        r["done"]["test"]["acc_tmax"] = 0.5
    r["gate"] = {"skipped": False, "passed": True, "cached": True, "seconds": 20.0}
    return r


def test_ex_control_reading(XR):
    flat = [_ex_run("R0", a, s, 0.99) for a in ("fixed", "looped") for s in (0, 1)]
    assert XR.control_reading(flat)["holds"]
    dip = flat[:3] + [_ex_run("R0", "looped", 1, {5: 0.99, 6: 0.99, 7: 0.97, 8: 0.90})]
    r = XR.control_reading(dip)
    assert not r["holds"] and [x["run"] for x in r["failing"]] == ["R0looped1"]
    assert not XR.control_reading(flat[:2])["holds"]  # a missing arm is not a passed control


def test_ex_primary_reading(XR):
    runs = [_ex_run("Z2", "fixed", 0, 0.5), _ex_run("Z2", "fixed", 1, 0.5, passed_through=3),
            _ex_run("Z2", "looped", 0, 0.9), _ex_run("Z2", "looped", 1, 0.9)]
    r = XR.primary_reading(runs)
    assert not r["holds"] and [x["run"] for x in r["failing"]] == ["Z2fixed1"]
    text = XR.ex_readings([x["r"] for x in r["passing"]])
    assert "Z2fixed1" not in text and "H4" in text and "under a curriculum" in text
    assert "line 136" in text  # arm 1 falls on EX: the shortcut reading is named


def test_ex_report_renders(XR, monkeypatch):
    monkeypatch.setattr(XR.RR, "loss_end", lambda r: r.get("loss_end", 0.01))
    r0 = [_ex_run("R0", a, s, 0.99) for a in ("fixed", "looped") for s in (0, 1)]
    z2 = [_ex_run("Z2", a, s, 0.5 if a == "fixed" else 0.9) for a in ("fixed", "looped") for s in (0, 1)]
    cur = [_cur_run(a, s, 8) for a in ("fixed", "looped") for s in (0, 1)]
    for r in cur:
        r["cfg"]["max_steps"] = 200_000
        r["done"].update(steps=60_000, best_step=40_000, stop_reason="early_stop", n_train=69_120, params=107_000, d=44)
    text = XR.render(r0 + z2, cur, None, None, {"commit": "abc1234", "code_fingerprint": "e" * 16})
    assert "**The control holds.**" in text and "**Condition (i) holds.**" in text and "## (ii)" in text
    assert "0 → 10,000" in text and "not read for depth" not in text
    bad = [_ex_run("R0", a, s, 0.6) for a in ("fixed", "looped") for s in (0, 1)]
    text = XR.render(bad + z2, cur, None, None, {})
    assert "**The control does not hold" in text and "not read for depth" in text
    assert "T1-D12" in text and "random position" in text and "z2-ex-runs.json" in text
    for r in r0 + z2:  # the T1-D13 batch: its own corpus, plan, caveat and manifest
        r["cfg"]["corpus"] = "compose_shift"
    text = XR.render(r0 + z2, cur, None, None, {}, "docs/results/z2-ex-shift-runs.json")
    assert "(stage shift)" in text and "T1-D13" in text and "`compose_shift`" in text
    assert "z2-ex-shift-runs.json" in text and "random position" not in text and "padded" in text


# --- layout test on the ID checkpoints (docs/plans/2026-11-01-ex-stage-shift.md task 6) -------------------------------


@pytest.fixture(scope="module")
def LC():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("layout_check", ROOT / "scripts" / "layout_check.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("layout_check", mod)
    spec.loader.exec_module(mod)
    return mod


def _layout_acc(*values):
    return dict(zip((0, 1, 2, 4, 8, 16, 32), values))


@pytest.mark.parametrize("acc, want", [
    (_layout_acc(1.0, 0.99, 0.985, 0.99, 0.985, 0.99, 0.98), "not layout-dependent"),
    (_layout_acc(1.0, 0.99, 0.90, 0.80, 0.70, 0.55, 0.50), "layout-dependent"),
    (_layout_acc(1.0, 1.0, 1.0, 0.70, 0.60, 0.55, 0.60), "layout-dependent"),  # 0.60 is at the bound
    (_layout_acc(1.0, 1.0, 1.0, 1.0, 0.70, 0.55, 0.50), "partial"),  # within 0.02 at d = 4
    (_layout_acc(1.0, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65), "partial"),  # falls, but stays above 0.60 at d = 32
])
def test_layout_reading(LC, acc, want):
    assert LC.reading(acc, {d: acc[0] for d in acc}) == want


def test_layout_d0_check_allows_one_item(LC):
    assert LC.agrees(0.5, 0.5, 100)
    assert LC.agrees(0.51, 0.5, 100)
    assert not LC.agrees(0.52, 0.5, 100)


def test_layout_reading_compares_on_the_same_items(LC):
    acc = _layout_acc(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.90)
    base = {**{d: 1.0 for d in acc}, 32: 0.90}  # the items that fit at d = 32 were already at 0.90 at d = 0
    assert LC.reading(acc, base) == "not layout-dependent"


def test_layout_reading_needs_d32_to_collapse(LC):
    acc = _layout_acc(1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
    del acc[32]  # no item fits at d = 32
    assert LC.reading(acc, {d: 1.0 for d in acc}) == "partial"


def test_layout_overall(LC):
    assert LC.overall(["layout-dependent"] * 3) == "layout-dependent"
    assert LC.overall(["not layout-dependent", "not layout-dependent"]) == "not layout-dependent"
    assert LC.overall(["layout-dependent", "not layout-dependent"]) == "partial"
    assert LC.overall([]) == "no readable cell"


def test_layout_render_skips_cells_it_cannot_read(LC):
    flat = _layout_acc(*[1.0] * 7)
    row = {"n": {d: 10 for d in flat}, "acc": flat, "base": flat, "reading": "not layout-dependent", "passed": True,
           "reach": {d: 40 + d for d in flat}}
    res = {"trained_len": 60, "max_len": 145,
           "rows": {1: row,  # reaches 72 at d = 32, past the 60 it trained on
                    2: {**row, "reach": {d: 20 + d for d in flat}},
                    3: {**row, "reach": {d: 20 + d for d in flat}, "passed": False}}}
    assert not LC.readable(res, 1) and LC.readable(res, 2) and not LC.readable(res, 3)
    text = LC.render([("run", res)])
    assert "over 1 readable cells" in text and "1.000†" in text and "not read" in text


def test_ex_stage1_breakdown():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("ex_stage1", ROOT / "scripts" / "ex_stage1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    items = [{"meta": {"order": "sorted", "n_distractors": 12}}, {"meta": {"order": "shuffled", "n_distractors": 1}},
             {"meta": {"order": "shuffled", "n_distractors": 12}}, {"meta": {"order": "shuffled", "n_distractors": 5}}]
    res = mod.breakdown(items, [True, True, False, True])
    assert res["acc"] == 0.75 and res["order"] == {"sorted": 1.0, "shuffled": 2 / 3}
    assert res["shuffled"] == {"1": (1, 1.0), "4–6": (1, 1.0), "11+": (1, 0.0)}
    table = mod.render([("run", res, mod.breakdown(items, [True, False, True, True]))])
    assert "| 1.000 (1) |" in table and "| run | 0.750 | 1.000 | 0.667 | 0.750 |" in table


# --- position parity (docs/plans/2026-11-01-parity-cue.md) --------------------------------------------------------


@pytest.fixture(scope="module")
def PC():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("parity_check", ROOT / "scripts" / "parity_check.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("parity_check", mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("r, k, want", [
    (0.45, 0.60, "not readable"), (0.90, 0.55, "not readable"),  # K at or below 0.60 comes first
    (0.45, 0.60 + 1e-6, "cue used"), (0.65, 0.80, "cue used"),
    (0.70, 0.90, "partial"),  # K - R is large, but R stays above 0.65
    (0.80, 0.85, "no cue"), (0.95, 0.80, "no cue"),
    (0.50, 0.62, "partial"),  # K - R between 0.05 and 0.15
])
def test_parity_cell_reading(PC, r, k, want):
    assert PC.cell_reading(r, k) == want


def test_parity_overall(PC):
    assert PC.overall(["cue used"] * 2) == "cue used"
    assert PC.overall(["cue used", "no cue"]) == "partial"
    assert PC.overall([]) == "partial"


def test_parity_positions(PC):
    import torch
    ids = torch.tensor([[5, 9, 5, 9, 9, 5]])  # 9 is the negation
    base = [0, 1, 2, 3, 4, 5]
    before = [0, 0, 1, 1, 2, 3]
    assert PC.positions(ids, 9, 0).tolist() == [base]
    assert PC.positions(ids, 9, 1).tolist() == [[b + n for b, n in zip(base, before)]]
    kept = PC.positions(ids, 9, 2)
    assert kept.tolist() == [[b + 2 * n for b, n in zip(base, before)]]
    assert (kept % 2).tolist() == [[b % 2 for b in base]]  # parity kept, exactly as at baseline


def test_parity_generator_fact(PC):
    from latent_logic.data.tasks import composition_records
    recs = [r for r in composition_records(rungs=("Z2",), per_cell=20, seed=3) if r["meta"]["order"] == "sorted"]
    assert recs
    for r in recs:
        assert PC.link_flips(r) == r["meta"]["flips"]


def test_parity_baseline_reading_needs_every_seed(PC):
    above, below = {(1, "sorted"): (100, 0.70)}, {(1, "sorted"): (100, 0.52)}
    assert PC.baseline_reading([above, above]) == "visible"
    assert PC.baseline_reading([above, below]) == "not visible"


def test_parity_baseline_features(PC):
    r = {"input": "x 0 , ¬ x"}
    assert PC.features_abspos_token(r)["pt=¬\x1f3"] == 1.0
    assert PC.features_parity_bigram(r)["pb=x\x1f0\x1f0"] == 1.0
    assert PC.features_parity_bigram(r)["pb=¬\x1fx\x1f1"] == 1.0


@pytest.mark.parametrize("reached, want", [
    ([8, 8, 8, 1], "learns"), ([8, 8, 8, 8], "learns"),
    ([1, 1, 0, 0], "does not learn past k = 1"),
    ([0, 0, 1, 2], "mixed"), ([8, 8, 1, 1], "mixed"),
])
def test_fixed_reading(reached, want):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("curriculum_report", ROOT / "scripts" / "curriculum_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.fixed_reading(reached) == want


@pytest.mark.parametrize("reached, want", [
    ([1, 1, 2, 3], "hid progress"), ([0, 0, 1, 2], "hid nothing"), ([0, 1, 1, 2], "hid progress on some runs"),
])
def test_stops_reading(reached, want):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("curriculum_report", ROOT / "scripts" / "curriculum_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.stops_reading(reached, [0, 0, 1, 2]) == want
    assert (mod.arm1_reading([1, 8]), mod.arm1_reading([0, 0]), mod.arm1_reading([0, 3])) == ("leaves", "stays", "split")


def test_patience_replay():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("curriculum_report", ROOT / "scripts" / "curriculum_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = lambda *xs: [{"step": 10 * (i + 1), "stage": st, "best": b} for i, (st, b) in enumerate(xs)]
    assert mod.patience_replay(rows((1, True), (1, False), (1, False), (1, False)), 20) == (30, 0)
    assert mod.patience_replay(rows((1, True), (1, False), (2, False), (2, False), (2, False)), 20) == (40, 1)
    assert mod.patience_replay(rows((1, True), (1, False), (1, True), (1, False)), 20) == (None, 0)


def test_trajectory_gap():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("curriculum_report", ROOT / "scripts" / "curriculum_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = [{"step": s, "stage_val_acc": v} for s, v in ((1, .5), (2, .8), (3, .9))]
    b = [{"step": s, "stage_val_acc": v} for s, v in ((1, .5), (2, .7))]
    n, gap = mod.trajectory_gap(a, b)
    assert n == 2 and gap == pytest.approx(.1)


def test_stage_rows_wait_for_a_new_peak():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("curriculum_report", ROOT / "scripts" / "curriculum_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [{"stage": 1, "step": s, "stage_val_acc": a} for s, a in ((1, .5), (2, .8), (3, .7), (4, .8), (5, .9))]
    rows += [{"stage": 2, "step": 6, "stage_val_acc": .6}]
    one, two = mod.stage_rows(rows)
    assert (one["peak"], one["peak_step"], one["last"], one["gap"]) == (.9, 5, .9, 2)
    assert (two["first"], two["peak"]) == (6, .6)


def _parity_result(accs, passed=True, reach=10, trained=20):
    return ("r", {"trained_len": trained, "rows": {1: {"passed": passed, "acc": accs, "reach": {d: reach for d in accs}}}})


@pytest.mark.parametrize("accs, want", [
    ({1: .50, 3: .45, 5: .49}, "gone"), ({1: .30, 3: .44, 5: .10}, "persists"), ({1: .50, 3: .30, 5: .50}, "partial"),
])
def test_layout_parity_reading(LC, accs, want):
    assert LC.parity_reading([_parity_result(accs)])["reading"] == want


def test_layout_parity_reading_skips_cells_it_cannot_read(LC):
    accs = {1: .1, 3: .1, 5: .1}
    assert LC.parity_reading([_parity_result(accs, passed=False)])["n"] == 0
    assert LC.parity_reading([_parity_result(accs, reach=30)])["reading"] == "no readable cell"


def test_curriculum_fixed_full_variant(C, tmp_path):
    cfgs = C.expand_cells(C.curriculum_cells("fixed_full"), tmp_path)
    assert len(cfgs) == 4 and all((c.corpus, c.split, c.rung, c.patience, c.max_steps) ==
                                  ("compose_fixed", "id", "Z2", 0, 200_000) for c in cfgs)
    assert len({run_id(c) for c in cfgs}) == 4
    assert not {run_id(c) for c in cfgs} & {run_id(c) for c in C.expand_cells(C.curriculum_cells("fixed"), tmp_path)}
    assert C.smoke_cells("fixed_full") == []
    st = C.plan(tmp_path, "fixed_full")
    assert st["stage"] == "curriculum" and st["schedule"]["patience"] == 0


def test_curriculum_fixed_x4_variant(C, tmp_path):
    cfgs = C.expand_cells(C.curriculum_cells("fixed_x4"), tmp_path)
    assert len(cfgs) == 4 and all((c.corpus, c.split, c.rung, c.patience, c.max_steps) ==
                                  ("compose_fixed_x4", "id", "Z2", 0, 200_000) for c in cfgs)
    assert len({run_id(c) for c in cfgs}) == 4
    assert not {run_id(c) for c in cfgs} & {run_id(c) for c in C.expand_cells(C.curriculum_cells("fixed_full"), tmp_path)}
    assert C.smoke_cells("fixed_x4") == []


def test_data_and_gap_readings():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("curriculum_report", ROOT / "scripts" / "curriculum_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.data_reading([3, 3, 4, 8], 2) == "helps"
    assert mod.data_reading([1, 2, 2, 0], 2) == "does not help"
    assert mod.data_reading([3, 2, 1, 2], 2) == "helps on some runs"
    assert mod.gap_reading([]) == "does not apply"
    assert mod.gap_reading([0.95, 0.97]) == "closed"
    assert mod.gap_reading([0.90, 0.96]) == "narrower"
    assert mod.gap_reading([0.90, 0.85]) == "unchanged"


def test_curriculum_fixed_variant(C, tmp_path):
    cfgs = C.expand_cells(C.curriculum_cells("fixed"), tmp_path)
    assert len(cfgs) == 4 and all((c.corpus, c.split, c.rung) == ("compose_fixed", "id", "Z2") for c in cfgs)
    assert not {run_id(c) for c in cfgs} & {run_id(c) for c in C.expand_cells(C.curriculum_cells(), tmp_path)}
    st = C.plan(tmp_path, "fixed")
    assert st["stage"] == "smoke" and all(c.corpus == "compose_fixed" for c in st["pending"])


def _size_check():
    spec = importlib.util.spec_from_file_location("corpus_size_check", ROOT / "scripts" / "corpus_size_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_size_check_truth_table_reads_compose_fixed_items():
    m = _size_check()
    valid = "+ x 0 , ¬ x 0 → ¬ x 1 , + x 0 → + x 1 , ¬ e 0 → ¬ d 1 ⊢ + x 1"
    invalid = "+ x 0 , ¬ x 0 → + x 1 , + x 0 → ¬ x 1 , ¬ e 0 → ¬ d 1 ⊢ + x 1"
    assert m.entails(*m.parse_item(valid))
    assert not m.entails(*m.parse_item(invalid))


def test_size_check_left_chance():
    m = _size_check()
    rows = [{"step": 1000, "stage_val_acc": 0.5}, {"step": 2000, "stage_val_acc": 0.6}, {"step": 3000, "stage_val_acc": 0.4}]
    assert m.left_chance_at(rows) == 2000
    assert m.left_chance_at(rows[:1]) is None


def test_size_check_subsets_keep_pairs_whole():
    m = _size_check()
    a, b = {"meta": {"pair_id": "compose-s0-Z2-sorted-1-02999"}}, {"meta": {"pair_id": "compose-s0-Z2-sorted-1-03000"}}
    assert m.SUBSETS["first"](a) and not m.SUBSETS["first"](b)
    assert m.SUBSETS["half"](a) and m.SUBSETS["half"](b)
    assert m.SUBSETS["rand"](a) == m.SUBSETS["rand"]({"meta": {"pair_id": a["meta"]["pair_id"]}})


# ---------------------------------------------------------------------------
# good pilot (scripts/good_pilot.py; docs/plans/2026-11-14-good-task.md task 8)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def G(Q):
    spec = importlib.util.spec_from_file_location("good_pilot", ROOT / "scripts" / "good_pilot.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["good_pilot"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_good_cells(G, tmp_path, capsys):
    st = G.plan(tmp_path)
    cfgs = st["pending"]
    assert st["stage"] == "pilot" and len(cfgs) == 8 and len({run_id(c) for c in cfgs}) == 8
    assert {(c.split, c.arm, c.seed) for c in cfgs} == {(s, a, n) for s in ("id", "ex") for a in ("fixed", "looped")
                                                        for n in (0, 1)}
    assert all((c.task, c.corpus, c.rung, c.budget, c.max_steps, c.patience, c.lr, c.extra_tests) ==
               ("good", None, None, "107K", 200_000, 20_000, 1e-3, []) for c in cfgs)
    assert [c.split for c in cfgs[:4]] == ["id"] * 4  # the ex reading is made against the id runs
    assert {c.stem for c in st["cells"]} == {f"pilot-good-{s}-{a}-107K" for s in ("id", "ex")
                                             for a in ("fixed", "looped")}
    for c in cfgs[:3]:
        _fake_done(tmp_path, c)
    assert len(G.plan(tmp_path)["pending"]) == 5
    assert G.main(["--dry-run", "--out-dir", str(tmp_path), "--config-dir", str(tmp_path / "cfg"),
                   "--manifest", str(tmp_path / "m.json")]) == 0
    listed = [ln.split()[0] for ln in capsys.readouterr().out.splitlines() if ln.startswith("  ")]
    assert sorted(listed) == sorted(run_id(c) for c in cfgs[3:])
    for c in cfgs[3:]:
        _fake_done(tmp_path, c)
    assert G.plan(tmp_path)["stage"] == "done"


def test_good_full_variant_differs_only_in_patience(G, tmp_path, capsys):
    pilot, full = G.plan(tmp_path)["pending"], G.plan(tmp_path, "full")["pending"]
    assert len(full) == 8 and {run_id(c) for c in full}.isdisjoint(run_id(c) for c in pilot)
    assert all(c.patience == 0 and c.max_steps == 200_000 for c in full)
    key = lambda c: (c.task, c.split, c.arm, c.seed, c.budget, c.lr, c.max_steps, c.corpus, c.rung)  # noqa: E731
    assert [key(c) for c in full] == [key(c) for c in pilot]
    assert G.plan(tmp_path, "full")["stage"] == "full"
    assert {c.stem for c in G.cells("full")} == {f"full-good-{s}-{a}-107K" for s in ("id", "ex")
                                                  for a in ("fixed", "looped")}
    assert G.main(["--variant", "full", "--dry-run", "--out-dir", str(tmp_path), "--config-dir",
                   str(tmp_path / "cfg"), "--manifest", str(tmp_path / "m.json")]) == 0
    listed = [ln.split()[0] for ln in capsys.readouterr().out.splitlines() if ln.startswith("  ")]
    assert sorted(listed) == sorted(run_id(c) for c in full)


def test_good_seeds_variant_extends_the_full_ex_runs(G, tmp_path, capsys):
    full, seeds = G.plan(tmp_path, "full")["pending"], G.plan(tmp_path, "seeds")["pending"]
    assert len(seeds) == 20 and len({run_id(c) for c in seeds}) == 20
    assert {(c.split, c.arm, c.seed) for c in seeds} == {("ex", a, n) for a in ("fixed", "looped") for n in range(10)}
    assert all((c.patience, c.max_steps, c.lr, c.budget) == (0, 200_000, 1e-3, "107K") for c in seeds)
    # seeds 0 and 1 are the full variant's own ex runs: same ids, so a finished one is not trained again
    old = {run_id(c) for c in full if c.split == "ex"}
    assert {run_id(c) for c in seeds if c.seed in (0, 1)} == old
    for c in full:
        _fake_done(tmp_path, c)
    st = G.plan(tmp_path, "seeds")
    assert st["stage"] == "seeds" and len(st["pending"]) == 16 and all(c.seed >= 2 for c in st["pending"])
    assert {c.stem for c in G.cells("seeds")} == {"seeds-good-ex-fixed-107K", "seeds-good-ex-looped-107K"}
    assert G.main(["--variant", "seeds", "--dry-run", "--out-dir", str(tmp_path), "--config-dir",
                   str(tmp_path / "cfg"), "--manifest", str(tmp_path / "m.json")]) == 0
    listed = [ln.split()[0] for ln in capsys.readouterr().out.splitlines() if ln.startswith("  ")]
    assert sorted(listed) == sorted(run_id(c) for c in st["pending"])


@pytest.fixture(scope="module")
def GR():
    spec = importlib.util.spec_from_file_location("good_report", ROOT / "scripts" / "good_report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["good_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def _good_run(split, arm, seed, acc, confusion, slope=None):
    by = {"n_affected": {"4": {"acc": acc, "n": 10}}, "target": {"good": {"acc": acc, "n": 10}}}
    test = {"acc": acc, "n": 100, "lo": acc - 0.01, "hi": acc + 0.01, "by": by, "confusion": confusion}
    if arm == "looped":
        fit = {"slope": slope, "slope_lo": slope, "slope_hi": slope, "rho": 0.0, "intercept": 2.0, "n": 50}
        test.update(iteration_fit={"n_affected": fit, "steps_sequential": fit}, exit_iter_hist={"2": 60, "3": 40})
    done = {"split": split, "arm": arm, "seed": seed, "steps": 30000, "best_step": 9000, "stop_reason": "early_stop",
            "best_val_acc": acc, "gate": {"passed": True}, "test": test, "tau": 0.01}
    return {"id": f"{split}{arm}{seed}", "done": done}


def test_good_report_readings(GR):
    clean = {"good": {"good": 25}, "bad": {"bad": 25}, "mixed": {"mixed": 50}}
    missed = {"good": {"good": 24, "mixed": 1}, "bad": {"bad": 25}, "mixed": {"mixed": 30, "good": 12, "bad": 8}}
    assert GR.error_directions(clean) == (0, 0) and GR.error_directions(missed) == (20, 1)
    assert [GR.ex_reading(a) for a in (0.90, 0.899, 0.75, 0.749)] == ["carried over", "partial", "partial", "did not"]
    runs = [_good_run("id", a, s, 0.99, clean, 0.0) for a in ("fixed", "looped") for s in (0, 1)]
    runs += [_good_run("ex", "fixed", s, 0.60, missed) for s in (0, 1)]
    runs += [_good_run("ex", "looped", 0, 0.95, clean, 0.05), _good_run("ex", "looped", 1, 0.91, clean, 0.31)]
    assert GR.g1(runs)["held"]
    assert not GR.g1(runs[:3] + [_good_run("id", "looped", 1, 0.94, clean, 0.0)])["held"]
    r2 = GR.g2(runs)
    assert r2["held"] and r2["carries"] == {"fixed": False, "looped": True}
    assert not GR.g2([r for r in runs if r["done"]["arm"] == "fixed"])["held"]
    r3 = GR.g3(runs)
    assert (r3["verdict"], r3["missed"], r3["false"]) == ("held", 40, 2)
    assert GR.g3([_good_run("ex", "fixed", 0, 0.99, clean)])["verdict"] == "not readable"  # no errors to read
    inv = {"good": {"good": 5, "mixed": 20}, "bad": {"bad": 25}, "mixed": {"mixed": 45, "good": 5}}
    assert GR.g3([_good_run("ex", "fixed", 0, 0.75, inv)])["verdict"] == "failed"
    assert not GR.g4(runs)["held"]  # one looped run's slope is 0.31
    assert GR.g4([r for r in runs if r["done"]["arm"] == "looped" and r["id"] != "exlooped1"])["held"]
    text = GR.build(runs, ["deadbeef0000"], {"commit": "abcdef1234", "code_fingerprint": "ff"})
    assert "| G1 |" in text and "| G4 |" in text and "`deadbeef0000`" in text
    assert "ex, arm 2 (looped), seed 1" in text and "20 missed, 1 invented" in text
    assert [r["id"] for r in GR.fitted(runs)] == ["idfixed0", "idfixed1", "idlooped0", "idlooped1", "exlooped0"]
    assert "**5 of 8 runs fitted their own training distribution**" in text
    assert "Not run for this stage" in text
    cell = lambda a, n: {"acc": a, "n": n}  # noqa: E731
    mixed = {"4": {"1": cell(0.5, 20), "2": cell(1.0, 10)}, "8": {"1": cell(0.0, 20)}}
    ref = {"share": {"acc": 0.9, "by_target": {"mixed": cell(0.8, 50)}, "mixed": mixed}}
    q = {"acc": 0.7, "changed": {"followed": 0.9, "kept_answer": 0.05}}
    assert GR.pooled_by_dissenters(mixed) == {"1": (0.25, 40), "2": (1.0, 10)}
    runs[4]["checks"] = {"reproduced": True, "mixed": mixed, "reference": ref, "swap": q, "other": q}
    with_checks = GR.build(runs, [], {})
    assert "| ex, arm 1 (fixed), seed 0 | 0.250 (40) | 1.000 (10) |" in with_checks
    assert "Not run for this stage" not in with_checks and "| ex | `share` | 0.900 | – | – | 0.800 | – |" in with_checks
    assert "| 0.700 | 0.900 | 0.050 | 0.700 |" in with_checks
    assert "), by number of affected parties:" not in with_checks  # that run did not fit (best val 0.60)
    runs[4]["checks"]["reproduced"] = False
    assert "differs from the stored one" in GR.build(runs, [], {})
    del runs[4]["checks"]
    assert GR._mean_exit(runs[1]["done"]["test"]) is None and GR._mean_exit(runs[2]["done"]["test"]) == 2.4


# ---------------------------------------------------------------------------
# checks on finished good checkpoints (scripts/good_checks.py; plan ledger "Three checks")
# ---------------------------------------------------------------------------

def test_good_seed_stage_rates_and_forecasts(GR):
    miss = {"mixed": {"good": 20, "bad": 10, "mixed": 5}, "good": {"mixed": 1, "good": 30}, "bad": {"mixed": 1, "bad": 30}}
    clean = {"mixed": {"mixed": 40}, "good": {"good": 30}, "bad": {"bad": 30}}

    def run(arm, seed, val, test, confusion=clean):
        r = _good_run("ex", arm, seed, test, confusion, slope=0.0)
        r["done"]["best_val_acc"] = val
        return r

    fixed = [run("fixed", s, 0.97, 0.70, miss) for s in (2, 3, 4, 5)] + [run("fixed", s, 0.40, 0.20) for s in (6, 7, 8, 9)]
    looped = [run("looped", s, 0.99, 0.99) for s in (2, 3, 4)] + [run("looped", s, 0.40, 0.30) for s in (5, 6, 7, 8, 9)]
    old = [run("fixed", 0, 0.97, 0.79, miss), run("fixed", 1, 0.38, 0.19), run("looped", 0, 0.46, 0.33),
           run("looped", 1, 1.0, 0.999)]
    f = GR.seed_forecasts(old + fixed + looped)
    assert f["new"] == {"fixed": {"n": 8, "fitted": 4, "carried": 0}, "looped": {"n": 8, "fitted": 3, "carried": 3}}
    assert f["all"] == {"fixed": {"n": 10, "fitted": 5, "carried": 0}, "looped": {"n": 10, "fitted": 4, "carried": 4}}
    assert (f["s1"], f["s2"], f["s3"]) == ("held", "held", "held")
    assert (f["missed"], f["invented"], f["stuck"]) == (120, 8, 4)  # seed 0 was seen before: not counted
    # a seed still running, too few fitted runs, and no fitted run that fails to carry over
    assert GR.seed_forecasts(old + fixed[:-1] + looped)["s1"] == "not readable"
    assert GR.seed_forecasts(old + fixed + looped[1:])["s2"] == "not readable"
    carried = [run("fixed", s, 0.97, 0.95) for s in (2, 3, 4, 5)] + fixed[4:]
    g = GR.seed_forecasts(old + carried + looped)
    assert (g["s1"], g["s2"], g["s3"]) == ("held", "failed", "not readable")
    seven = [run("fixed", s, 0.97, 0.70, miss) for s in range(2, 9)] + [run("fixed", 9, 0.4, 0.2)]
    assert GR.seed_forecasts(old + seven + looped)["s1"] == "failed"

    text = GR.build(old + fixed + looped, [], {"report_stage": "seeds", "commit": "abc1234"}, "docs/results/x.json")
    assert text.startswith("# Pilot of task `good`, `ex` with ten seeds per arm")
    assert "## Ten seeds per arm" in text and "## Predictions" not in text and "G3 and G4" not in text
    assert "| arm 1 (fixed) | 4 of 8 | 0 of 4 | 5 of 10 | 0 of 5 |" in text
    assert "| arm 2 (looped) | 3 of 8 | 3 of 3 | 4 of 10 | 4 of 4 |" in text
    assert "held: 120 missed, 8 invented over 4 run(s)" in text
    assert "## Predictions" in GR.build(old, [], {"report_stage": "full"}, "docs/results/x.json")


@pytest.fixture(scope="module")
def GC(GR):
    spec = importlib.util.spec_from_file_location("good_checks", ROOT / "scripts" / "good_checks.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["good_checks"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_good_checks_requery_and_readings(GC):
    import random

    from latent_logic.data.good import good_records, parse_good, render
    from latent_logic.logic.pareto import classify

    recs = list(good_records(n=400, seed=0))
    flip = {"good": "bad", "bad": "good", "mixed": "mixed", "neutral": "neutral"}
    rng = random.Random(0)
    for r in recs:
        _, rows, x, d = parse_good(r["input"])
        s = GC.swap_question(r)
        assert parse_good(s["input"])[1:] == (rows, d, x) and s["target"] == flip[r["target"]]
        assert s["meta"]["n_affected"] == r["meta"]["n_affected"] and s["id"] != r["id"]
        o = GC.other_pair(r, rng)
        _, rows2, a, b = parse_good(o["input"])
        assert rows2 == rows and {a, b} != {x, d} and a != b and o["target"] == classify(rows, a, b)
        assert o["meta"]["n_better"] + o["meta"]["n_worse"] == o["meta"]["n_affected"]

    def oracle(records):
        return [classify(*parse_good(r["input"])[1:]) for r in records]

    res = GC.checks(recs, oracle)
    assert res["test"]["acc"] == 1.0 and res["swap"]["acc"] == 1.0 and res["other"]["acc"] == 1.0
    assert res["swap"]["changed"]["n"] == 200 and res["swap"]["changed"]["followed"] == 1.0
    assert res["swap"]["changed"]["kept_answer"] == 0.0 and res["other"]["changed"]["followed"] == 1.0
    assert all(c["acc"] == 1.0 for row in res["mixed"].values() for c in row.values())
    assert sum(c["n"] for row in res["mixed"].values() for c in row.values()) == 100
    assert set(res["reference"]) == set(GC.RULES) and res["reference"]["sum"]["by_target"]["mixed"]["acc"] == 0.0
    deaf = GC.checks(recs, lambda records: ["mixed"] * len(records))  # never reads anything
    assert deaf["swap"]["kept_answer_all"] == 1.0 and deaf["other"]["changed"]["kept_answer"] == 1.0
    assert deaf["swap"]["changed"]["followed"] == 0.0

    # six better off and one worse off: a share-weigher and an adder call it good, the axiom calls it mixed
    rows = [{"a": 0, "b": 2}] * 6 + [{"a": 3, "b": 1}]
    item = {"id": "x", "input": render([f"p{i}" for i in range(1, 8)], rows, "b", "a"), "target": "mixed",
            "meta": {"n_affected": 7, "n_better": 6, "n_worse": 1}}
    assert GC.rule_preds("share", [item]) == ["good"] and GC.rule_preds("sum", [item]) == ["good"]
    assert GC.rule_preds("dominance", [item]) == ["mixed"]
    assert GC.mixed_table([item], ["good"]) == {"7": {"1": {"acc": 0.0, "n": 1}}}


# ---- T1-D18 opening probe (scripts/corpus_size_check.py --probe)


def test_probe_cells_match_decision_1():
    m = _size_check()
    labels = [f"{c}-s{s}" for c, s in m.probe_labels()]
    assert len(labels) == 60 and len(set(labels)) == 60
    assert [c for c, _ in m.probe_labels()[:20]] == ["S"] * 10 + ["L"] * 10  # anchors first
    want = {  # cell: (pool pairs per cell, k = 1 items, batch, weight decay, views per item per 1,000 steps)
        "S": (3000, 8650, 256, 0.1, 30), "L": (12000, 34500, 256, 0.1, 7), "H": (6000, 17300, 256, 0.1, 15),
        "L-b1024": (12000, 34500, 1024, 0.1, 30), "S-b64": (3000, 8650, 64, 0.1, 7), "L-wd0": (12000, 34500, 256, 0.0, 7)}
    got = {c: (x["pairs"], x["items"], x["batch"], x["wd"], x["views"]) for c, x in m.CELLS.items()}
    assert got == want and list(m.CELLS) == list(want)
    for c, x in m.CELLS.items():
        assert round(x["batch"] * 1000 / x["items"]) == x["views"], c
        keep = m.SUBSETS[x["pool"]]  # the pool keeps exactly the pair indices below ``pairs``
        r = lambda i: {"meta": {"pair_id": f"compose-s0-Z2-sorted-1-{i:05d}"}}  # noqa: E731
        assert keep(r(x["pairs"] - 1)) and (x["pairs"] == 12000 or not keep(r(x["pairs"])))
        assert m.CELLS[c]["pool"] in ("first", "half", "all")
    assert m.SUBSETS["all"](r(11999))


def _rows(losses, accs=None):
    accs = accs or [0.5] * len(losses)
    return [{"step": 1000 * (i + 1), "train_loss": a, "stage_val_acc": b} for i, (a, b) in enumerate(zip(losses, accs))]


def test_probe_run_status():
    import math

    m = _size_check()
    ln2 = math.log(2)
    flat = _rows([0.70, ln2 + 0.0004, ln2 - 0.0005, ln2, 0.69])
    assert m.collapse_at(flat) == 2000 and m.run_status(flat) == "collapses"
    broken = _rows([ln2, ln2, 0.6925, ln2, ln2])  # never three in a row
    assert m.collapse_at(broken) is None and m.run_status(broken) == "slow"
    just_out = _rows([ln2 + 0.0006] * 5)
    assert m.run_status(just_out) == "slow"
    opened = _rows([ln2] * 5 + [0.3], [0.5] * 5 + [0.61])  # collapsed first, opened later: opens
    assert m.collapse_at(opened) == 1000 and m.run_status(opened) == "opens"
    assert m.run_status(_rows([0.2], [0.60])) == "opens"


def test_probe_cell_reading():
    m = _size_check()
    cell = lambda n: ["opens"] * n + ["collapses"] * (10 - n)  # noqa: E731
    assert [m.cell_reading(cell(n)) for n in range(11)] == ["collapses"] * 3 + ["mixed"] * 5 + ["opens"] * 3
    assert m.cell_reading(["opens"] * 9) == "pending"
    assert m.cell_reading(["slow"] * 10) == "collapses"  # the cell rule counts runs that open, nothing else


def test_probe_reading_anchors():
    m = _size_check()
    assert m.reading_anchors("opens", "collapses")[0] == "anchors hold"
    assert m.reading_anchors("mixed", "collapses")[0] == "S does not open"
    assert m.reading_anchors("opens", "mixed")[0] == "L does not collapse"
    assert m.reading_anchors("collapses", "opens")[0] == "S does not open and L does not collapse"
    assert m.reading_anchors("pending", "collapses")[0] == "pending"
    assert "(ii)" in m.reading_anchors("mixed", "collapses")[1] and "(iv)" in m.reading_anchors("opens", "mixed")[1]


def test_probe_reading_dose():
    m = _size_check()
    assert m.reading_dose("opens", "opens", 9)[0] == "opens"
    assert m.reading_dose("collapses", "opens", 1)[0] == "collapses"
    label, text = m.reading_dose("mixed", "opens", 5)
    assert label == "mixed" and "5 of 10" in text
    assert m.reading_dose("opens", "mixed", 9)[0] == "void"
    assert m.reading_dose("pending", "opens", 0)[0] == "pending"
    assert m.reading_dose("opens", "pending", 9)[0] == "pending"


def test_probe_reading_exposure():
    m = _size_check()
    ok = ("opens", "collapses")  # S, L
    assert m.reading_exposure("opens", "collapses", *ok)[0] == "exposure"
    assert m.reading_exposure("collapses", "opens", *ok)[0] == "count"
    assert m.reading_exposure("opens", "opens", *ok)[0] == "batch rescues only"
    assert m.reading_exposure("collapses", "collapses", *ok)[0] == "both block"
    assert m.reading_exposure("mixed", "opens", *ok)[0] == "not separated"
    assert m.reading_exposure("opens", "mixed", *ok)[0] == "not separated"
    label, text = m.reading_exposure("opens", "collapses", "mixed", "collapses")
    assert label == "void" and "S-b64" in text and "L-b1024" not in text
    label, text = m.reading_exposure("opens", "collapses", "opens", "slow")
    assert label == "void" and "L-b1024" in text and "S-b64" not in text
    assert m.reading_exposure("pending", "collapses", *ok)[0] == "pending"


def test_probe_reading_weight_decay():
    m = _size_check()
    assert m.reading_weight_decay("opens", "collapses")[0] == "opens"
    assert m.reading_weight_decay("collapses", "collapses")[0] == "collapses"
    assert m.reading_weight_decay("mixed", "collapses")[0] == "mixed"
    assert m.reading_weight_decay("opens", "mixed")[0] == "void"
    assert m.reading_weight_decay("pending", "collapses")[0] == "pending"


def test_probe_readings_from_statuses():
    m = _size_check()
    cells = {"S": ["opens"] * 10, "L": ["collapses"] * 10, "H": ["opens"] * 4 + ["slow"] * 6,
             "L-b1024": ["opens"] * 9 + ["collapses"], "S-b64": ["collapses"] * 10, "L-wd0": ["opens"] * 3}
    r = m.readings(cells)
    assert {k: v[0] for k, v in r.items()} == {"i": "anchors hold", "ii": "mixed", "iii": "exposure",
                                               "iv": "pending"}
    assert "4 of 10" in r["ii"][1]


def test_probe_measures_on_a_tiny_model():
    """Both measures through the real ``loop._val_metrics`` and ``probs_by_iter``, wrapped, on a 2-d model whose
    answer logits are set by hand: logits = e(first token) . W^T."""
    import math
    from types import SimpleNamespace

    import torch

    from latent_logic.train import data as D
    from latent_logic.train import loop as L

    m = _size_check()

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = torch.nn.Embedding(4, 2)
            with torch.no_grad():
                self.tok.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 1.0]]))

        def forward(self, ids, pad_mask, sep):
            return SimpleNamespace(logits=self.tok(ids[:, 0]) @ self.tok.weight.T, iter_logits=None)

    answer_ids = torch.tensor([2, 3])
    ids = torch.tensor([[0, 1], [1, 1], [0, 1]], dtype=torch.int16)
    n = len(ids)
    enc = D.Encoded(ids, torch.full((n,), 2), torch.full((n,), 1), torch.tensor([0, 1, 0]), torch.full((n,), -1),
                    ["a", "b", "c"], torch.tensor([1, 1, 2]))
    # token 0: answer logits (2, 0), gap log p3 - log p2 = -2; token 1: (0, 1), gap +1
    undo = m.install_measures(L)
    try:
        cfg = SimpleNamespace(arm="fixed")
        one = L._val_metrics(cfg, Tiny(), enc, answer_ids, "cpu", 1)  # gaps -2, 1: std 1.5
        two = L._val_metrics(cfg, Tiny(), enc, answer_ids, "cpu", 2)  # gaps -2, 1, -2: std sqrt(2)
    finally:
        undo()
    assert one["readout_gap"] == pytest.approx(math.sqrt(5))  # |(0, 1) - (2, 0)|
    assert one["logit_gap_std"] == pytest.approx(1.5, abs=1e-6)
    assert two["logit_gap_std"] == pytest.approx(math.sqrt(2), abs=1e-6)
    assert one["stage_val_acc"] == pytest.approx(1.0) and two["val_acc"] == pytest.approx(1.0)
    assert L._val_metrics.__name__ == "_val_metrics" and L.probs_by_iter.__name__ == "probs_by_iter"
    assert math.isnan(m.logit_gap_std(torch.tensor([[0.5, 0.5]]), torch.tensor([3]), 1))
