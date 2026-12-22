"""Tier 1 pilot queue (plan task 9): ``.venv\\Scripts\\python scripts/tier1_pilot.py`` runs every cell in order.

One resumable queue. Each run is ``scripts/train.py --config configs/tier1/<cell>.yaml --seed <s>`` in its own
process; a run whose ``done.json`` exists is skipped, and a run whose split failed the gate (exit 2:
``gate.json`` with ``passed: false`` and no ``done.json``) is final and never re-queued. Stages:

1. ``throughput``: one 2K-step run per arm at 107K on ``evaluate`` fh and compose Z2 ID. From them,
   ``max_steps`` = min(200K, the step count at which the 36 pilot runs fill a 15 GPU-hour budget), counting per
   run the measured off-GPU overhead (gate, corpus read, final test and tau tuning), the training steps/s and
   the periodic evaluation amortised over ``eval_every``; patience = min(20K, max_steps / 4).
2. ``lr``: ``evaluate`` fh, arms 1 and 2, 50K and 107K, lr in {1e-3, 2e-3, 4e-3}, seed 0 (12 runs); the lr per
   (arm, budget) is the one with the best validation accuracy (ties to the smaller lr).
3. ``pilot``: EXP-1 (arms x 50K, 107K x fh, fn x seeds 0, 1 at the chosen lr; the fh seed-0 runs are the
   lr runs, so 12 new) and EXP-2 (R0 and Z2 at 107K, arms 1 and 2, ID seeds 0, 1 and EX seed 0, at the 107K
   ``evaluate`` pick per arm; 12 runs). Every ``evaluate`` fh/fn run also scores the ``de`` test side.

Each stage's cell YAMLs are written to ``configs/tier1/`` when the stage is expanded (they need ``max_steps``
and the lr pick), so a cell can be re-run by hand. ``runs/_pilot/plan.json`` records the throughput figures,
the arithmetic, the lr pick and every run's status; ``runs/_pilot/logs/<run_id>.log`` holds each run's output.
``--jobs`` runs that many at once (default 3: a single run leaves the GPU mostly idle, and the step budget
is unchanged, so the queue just finishes sooner). ``--dry-run`` prints the current stage without training. Any exit other than 0 or 2 stops the queue. A second
queue on the same ``runs/`` exits 3 at once (an OS lock on ``runs/_pilot/queue.lock``).

``--freeze`` writes the finished pilot's manifest, ``docs/results/tier1-pilot-runs.json``: every run id with its
stage and canonical config, the lr picks, ``code_fingerprint()`` and the commit. Run ids hash the code under
``models/``, ``train/`` and ``eval/``, so after any change there the ids this queue computes no longer name the
pilot's runs; the report, hand-read, digs, acceptance and end-to-end scripts read the manifest instead, and the
queue exits 4 rather than start when the manifest's fingerprint differs from the current code's.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from latent_logic.train.config import RunConfig, code_fingerprint, run_id  # noqa: E402

THROUGHPUT_STEPS = 2_000
GPU_HOURS = 15.0
MAX_STEPS_CAP = 200_000
PATIENCE_CAP = 20_000
EVAL_EVERY = 1_000  # RunConfig's default; max_steps and patience are rounded down to multiples of it
LR_GRID = (1e-3, 2e-3, 4e-3)
ARMS = ("fixed", "looped")
BUDGETS = ("50K", "107K")
N_PILOT_RUNS = 36
JOBS = 3  # runs at once on the one GPU: each run is launch-bound (one Python thread), so one run leaves it ~65% idle
CONFIG_DIR = ROOT / "configs" / "tier1"
MANIFEST = ROOT / "docs" / "results" / "tier1-pilot-runs.json"


@dataclass(frozen=True)
class Cell:
    """One YAML: every config field but the seed; ``seeds`` are expanded by the queue."""

    stage: str
    config: dict
    seeds: tuple[int, ...] = (0,)
    name: str = field(default="", compare=False)

    @property
    def stem(self) -> str:
        c = self.config
        parts = [self.stage, c["task"], c["split"], c.get("rung"), c["arm"], c["budget"]]
        if self.stage == "lr":
            parts.append(f"lr{c['lr']:g}")
        return "-".join(p for p in parts if p)


def _cell(stage: str, task: str, split: str, arm: str, budget: str, seeds=(0,), rung=None, **kw) -> Cell:
    cfg = {"task": task, "split": split, "arm": arm, "budget": budget}
    if rung:
        cfg["rung"] = rung
    if task == "evaluate":
        cfg["extra_tests"] = ["de"]  # bonus reading: depth 3-4 records, never trained on
    cfg.update(kw)
    cfg["name"] = f"tier1-{stage}"
    return Cell(stage, cfg, tuple(seeds))


def throughput_cells() -> list[Cell]:
    return [_cell("throughput", t, s, a, "107K", rung=r, max_steps=THROUGHPUT_STEPS, patience=0)
            for t, s, r in (("evaluate", "fh", None), ("compose", "id", "Z2")) for a in ARMS]


def lr_cells(max_steps: int, patience: int) -> list[Cell]:
    return [_cell("lr", "evaluate", "fh", a, b, lr=lr, max_steps=max_steps, patience=patience)
            for a in ARMS for b in BUDGETS for lr in LR_GRID]


def pilot_cells(max_steps: int, patience: int, lr: dict) -> list[Cell]:
    """EXP-1 and EXP-2 cells; ``lr`` maps (arm, budget) to the chosen learning rate."""
    kw = {"max_steps": max_steps, "patience": patience}
    exp1 = [_cell("exp1", "evaluate", s, a, b, seeds=(0, 1), lr=lr[a, b], **kw)
            for s in ("fh", "fn") for a in ARMS for b in BUDGETS]
    exp2 = [_cell("exp2", "compose", s, a, "107K", seeds=seeds, rung=r, lr=lr[a, "107K"], **kw)
            for r in ("R0", "Z2") for s, seeds in (("id", (0, 1)), ("ex", (0,))) for a in ARMS]
    return exp1 + exp2


def expand(cells: list[Cell], out_dir: str | Path = "runs") -> list[RunConfig]:
    return [RunConfig.from_dict({**c.config, "seed": s, "out_dir": str(out_dir)}) for c in cells for s in c.seeds]


def _run_dir(cfg: RunConfig) -> Path:
    p = Path(cfg.out_dir)
    return (p if p.is_absolute() else ROOT / p) / run_id(cfg)


def status(cfg: RunConfig) -> str:
    """``done`` (has ``done.json``), ``gate_failed`` (final: the split failed the gate) or ``pending``."""
    d = _run_dir(cfg)
    if (d / "done.json").exists():
        return "done"
    gate = d / "gate.json"
    if gate.exists():
        try:
            if json.loads(gate.read_text(encoding="utf-8")).get("passed") is False:
                return "gate_failed"
        except ValueError:
            pass
    return "pending"


def _done(cfg: RunConfig) -> dict:
    return json.loads((_run_dir(cfg) / "done.json").read_text(encoding="utf-8"))


def _periodic_eval_s(cfg: RunConfig) -> list[float]:
    path = _run_dir(cfg) / "metrics.jsonl"
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [x["eval_s"] for x in lines if x.get("eval_s") is not None]


def throughput_figures(cfgs: list[RunConfig]) -> dict:
    """Per (arm, task): training steps/s, mean periodic eval seconds, and the off-GPU overhead of a run
    (wall time minus training time minus the periodic evals: gate on a cache miss, corpus reads, the final
    tau tuning and test scoring)."""
    out = {}
    for cfg in cfgs:
        d = _done(cfg)
        evals = _periodic_eval_s(cfg)
        out[cfg.arm, cfg.task] = {
            "steps_per_s": d["steps_per_s"], "eval_s": sum(evals) / len(evals) if evals else 0.0,
            "overhead_s": d["wall_s"] - d["train_time_s"] - sum(evals), "wall_s": d["wall_s"],
            "steps": d["steps"], "run_id": run_id(cfg)}
    return out


def _floor(x: float) -> int:
    return int(x) // EVAL_EVERY * EVAL_EVERY


def schedule(thr: dict, gpu_hours: float = GPU_HOURS) -> dict:
    """``max_steps`` M solving sum_r [overhead_r + M (1/sps_r + eval_s_r / eval_every)] = budget over the 36
    pilot runs (24 ``evaluate`` and 12 compose, half per arm). 50K runs are charged at the 107K figures and
    compose R0 at Z2's (both upper bounds), and every run is charged a gate cache miss."""
    runs = [(a, "evaluate") for a in ARMS for _ in range(12)] + [(a, "compose") for a in ARMS for _ in range(6)]
    assert len(runs) == N_PILOT_RUNS
    budget = gpu_hours * 3600
    overhead = sum(thr[r]["overhead_s"] for r in runs)
    per_step = sum(1 / thr[r]["steps_per_s"] + thr[r]["eval_s"] / EVAL_EVERY for r in runs)
    raw = (budget - overhead) / per_step
    if raw < 4 * EVAL_EVERY:
        raise ValueError(f"budget {gpu_hours} h leaves {raw:.0f} steps per run after {overhead:.0f} s overhead")
    max_steps = min(MAX_STEPS_CAP, _floor(raw))
    patience = min(PATIENCE_CAP, _floor(max_steps / 4))
    return {"gpu_hours": gpu_hours, "budget_s": budget, "n_runs": len(runs), "overhead_s_total": overhead,
            "seconds_per_step_total": per_step, "max_steps_raw": raw, "max_steps": max_steps,
            "patience": patience, "expected_s_at_max_steps": overhead + max_steps * per_step}


def pick_lr(cfgs: list[RunConfig]) -> dict:
    """(arm, budget) -> lr with the best validation accuracy among finished lr runs (ties to the smaller lr)."""
    best: dict = {}
    for cfg in cfgs:
        if status(cfg) != "done":
            continue
        key, acc = (cfg.arm, cfg.budget), _done(cfg)["best_val_acc"]
        if key not in best or (acc, -cfg.lr) > (best[key][0], -best[key][1]):
            best[key] = (acc, cfg.lr)
    missing = [k for k in ((a, b) for a in ARMS for b in BUDGETS) if k not in best]
    if missing:
        raise RuntimeError(f"no finished lr run for {missing} (all gate-failed?)")
    return {k: v[1] for k, v in best.items()}


def _unique(cfgs: list[RunConfig]) -> list[RunConfig]:
    seen, out = set(), []
    for c in cfgs:
        rid = run_id(c)
        if rid not in seen:
            seen.add(rid)
            out.append(c)
    return out


def plan(out_dir: str | Path = "runs", gpu_hours: float = GPU_HOURS) -> dict:
    """The queue's current stage, its cells and pending runs, from the run directories alone."""
    st = {"stage": None, "cells": [], "pending": [], "throughput": None, "schedule": None, "lr": None, "runs": {}}

    def stage(name: str, cells: list[Cell]) -> bool:
        cfgs = _unique(expand(cells, out_dir))
        for c in cfgs:
            st["runs"][run_id(c)] = {"stage": name, "status": status(c), "config": c.canonical()}
        pending = [c for c in cfgs if status(c) == "pending"]
        if pending:
            st.update(stage=name, cells=cells, pending=pending)
        return not pending

    thr_cells = throughput_cells()
    if not stage("throughput", thr_cells):
        return st
    thr_cfgs = expand(thr_cells, out_dir)
    failed = [run_id(c) for c in thr_cfgs if status(c) != "done"]
    if failed:
        raise RuntimeError(f"throughput runs failed the gate: {failed}")
    figs = throughput_figures(thr_cfgs)
    st["throughput"] = {f"{a}/{t}": v for (a, t), v in figs.items()}
    sched = st["schedule"] = schedule(figs, gpu_hours)

    lr_c = lr_cells(sched["max_steps"], sched["patience"])
    if not stage("lr", lr_c):
        return st
    lr = pick_lr(expand(lr_c, out_dir))
    st["lr"] = {f"{a}/{b}": v for (a, b), v in lr.items()}

    if not stage("pilot", pilot_cells(sched["max_steps"], sched["patience"], lr)):
        return st
    st["stage"] = "done"
    return st


def write_configs(cells: list[Cell], config_dir: str | Path = CONFIG_DIR) -> list[Path]:
    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in cells:
        p = config_dir / f"{c.stem}.yaml"
        head = (f"# Tier 1 pilot cell ({c.stage}), written by scripts/tier1_pilot.py. "
                f"Seeds: {', '.join(map(str, c.seeds))} (pass --seed).\n")
        p.write_text(head + yaml.safe_dump(c.config, sort_keys=False), encoding="utf-8")
        paths.append(p)
    return paths


def _save_plan(st: dict, out_dir: Path) -> None:
    d = out_dir / "_pilot"
    d.mkdir(parents=True, exist_ok=True)
    keep = {k: st[k] for k in ("stage", "throughput", "schedule", "lr", "runs")}
    keep["n_pending"] = len(st["pending"])
    keep["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = d / "plan.json.tmp"
    tmp.write_text(json.dumps(keep, indent=1), encoding="utf-8")
    tmp.replace(d / "plan.json")


def freeze(st: dict, path: Path, name: str, report_stage: str) -> Path:
    """Write a stage's manifest: run ids with stage and canonical config, the lr picks, the code fingerprint and
    the commit they were trained at. ``report_stage`` names the runs a report of this manifest shows."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    runs = {rid: {"stage": v["stage"], "status": v["status"], "config": v["config"]}
            for rid, v in sorted(st["runs"].items())}
    doc = {"name": name, "report_stage": report_stage, "commit": commit or None,
           "code_fingerprint": code_fingerprint(), "lr": st.get("lr"), "schedule": st.get("schedule"), "runs": runs}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def load_manifest(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def manifest_run_dirs(path: Path, out_dir: Path, stage: str | None = "report") -> list[Path]:
    """Run directories listed in a manifest, sorted by run id: the report stage's (default), one named stage,
    or every run (``stage=None``)."""
    m = load_manifest(path)
    want = m.get("report_stage") if stage == "report" else stage
    return [Path(out_dir) / rid for rid, v in sorted(m["runs"].items()) if want is None or v.get("stage") == want]


def frozen_under_other_code(path: Path) -> str | None:
    """A message when ``path`` is a manifest frozen under another ``code_fingerprint()`` (its stage is finished, and
    queueing it again would retrain every run under new run ids), else None."""
    if not path.exists():
        return None
    fp = load_manifest(path).get("code_fingerprint")
    if fp == code_fingerprint():
        return None
    return (f"{path} was frozen under code fingerprint {fp}, the code is now {code_fingerprint()}: the stage is "
            "finished and its run ids are in the manifest; not starting")


def acquire_lock(out_dir: Path, stage_dir: str = "_pilot"):
    """An exclusive OS lock on ``<out_dir>/<stage_dir>/queue.lock``, held while the returned file stays open (the OS
    drops it when the process exits, so a crash leaves no stale lock); None if another queue holds it."""
    path = Path(out_dir) / stage_dir / "queue.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a+")
    try:
        if sys.platform == "win32":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def run_jobs(jobs: list[tuple[str, str, list[str], Path]], n_jobs: int, log) -> int:
    """Run ``(run_id, label, cmd, log_path)`` jobs in order, ``n_jobs`` at a time. Exit 2 (the split failed the gate)
    is final for that run; any other non-zero exit starts nothing new, waits for the runs in flight and
    returns 1. Returns 0 when every job exited 0 or 2."""
    stop = threading.Event()
    say = threading.Lock()

    def one(job) -> int:
        rid, label, cmd, log_path = job
        if stop.is_set():
            return 0
        with say:
            log(f"start {rid} ({label})")
        t0 = time.time()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        with say:
            log(f"end {rid}: exit {rc} after {time.time() - t0:.0f}s")
            if rc == 2:
                log(f"  {rid}: gate failure, final (see {log_path})")
            elif rc != 0:
                stop.set()
                log(f"  {rid}: unexpected exit {rc}; queue stopped after the runs in flight (see {log_path})")
        return rc

    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        codes = list(pool.map(one, jobs))
    return 1 if any(rc not in (0, 2) for rc in codes) else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    ap.add_argument("--gpu-hours", type=float, default=GPU_HOURS)
    ap.add_argument("--jobs", type=int, default=JOBS,
                    help=f"runs trained at once on the one GPU (default {JOBS}; the runs are launch-bound)")
    ap.add_argument("--dry-run", action="store_true", help="print the current stage and pending runs, then exit")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--freeze", action="store_true", help="write the finished pilot's manifest and exit")
    args = ap.parse_args(argv)
    out = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    logs = out / "_pilot" / "logs"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logs.parent.mkdir(parents=True, exist_ok=True)
        with (logs.parent / "queue.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    lock = None if args.dry_run else acquire_lock(out)
    if not args.dry_run and lock is None:
        print(f"another pilot queue is already running on {out} (see {out / '_pilot' / 'queue.log'}); not starting",
              file=sys.stderr)
        return 3
    if not args.freeze and (msg := frozen_under_other_code(args.manifest)):
        print(msg, file=sys.stderr)
        return 4
    if args.freeze:
        st = plan(args.out_dir, args.gpu_hours)
        if st["stage"] != "done":
            print(f"pilot not finished (stage {st['stage']}); nothing frozen", file=sys.stderr)
            return 1
        print(f"wrote {freeze(st, args.manifest, 'tier1-pilot', 'pilot')}")
        return 0
    if lock:
        log(f"queue started (pid {os.getpid()})")
    if sys.platform == "win32" and not args.dry_run:
        import ctypes  # no idle sleep while the queue runs (released when the process exits; settings untouched)

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    while True:
        st = plan(args.out_dir, args.gpu_hours)
        _save_plan(st, out)
        if st["stage"] == "done":
            n = sum(r["status"] == "done" for r in st["runs"].values())
            g = [k for k, r in st["runs"].items() if r["status"] == "gate_failed"]
            log(f"pilot complete: {n} runs done" + (f"; gate failures (final): {g}" if g else ""))
            return 0
        paths = {c.stem: p for c, p in zip(st["cells"], write_configs(st["cells"], args.config_dir))}
        if st["schedule"]:
            s = st["schedule"]
            log(f"stage {st['stage']}: max_steps {s['max_steps']:,} patience {s['patience']:,}"
                + (f", lr {st['lr']}" if st["lr"] else ""))
        log(f"stage {st['stage']}: {len(st['pending'])} pending")
        if args.dry_run:
            for c in st["pending"]:
                print(f"  {run_id(c)} {c.arm} {c.budget} {c.task}/{c.split} {c.rung or ''} seed {c.seed} lr {c.lr:g}")
            return 0
        by_cfg = {}
        for cell in st["cells"]:
            for s in cell.seeds:
                by_cfg.setdefault(run_id(RunConfig.from_dict({**cell.config, "seed": s, "out_dir": args.out_dir})),
                                  (paths[cell.stem], s))
        jobs = []
        for cfg in st["pending"]:
            rid = run_id(cfg)
            path, seed = by_cfg[rid]
            cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(path), "--seed", str(seed),
                   "--device", args.device, "--out-dir", args.out_dir]
            jobs.append((rid, f"{path.name} seed {seed}", cmd, logs / f"{rid}.log"))
        if run_jobs(jobs, args.jobs, log):
            return 1


if __name__ == "__main__":
    sys.exit(main())
