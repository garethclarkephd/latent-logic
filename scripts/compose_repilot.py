"""Compose re-pilot queue (T1-D8; docs/plans/2026-10-31-compose-repilot.md tasks 4-6).

    .venv\\Scripts\\python scripts/compose_repilot.py            # every stage, resumable
    .venv\\Scripts\\python scripts/compose_repilot.py --dry-run  # the current stage and its runs

Stages, each resumable (a run with ``done.json`` is skipped; exit 2, a gate failure, is final):

1. ``throughput_alone``: 2,000-step runs on ``compose_x5`` `id`, R0 and Z2 x arms 1 and 2, seed 0, one at a time.
2. ``throughput_pair``: the two Z2 runs at seed 1, started together. ``--jobs`` for stage 3 is 2 if the pair
   finished the two runs at least 1.3x sooner than running them one after the other (``jobs_from_throughput``),
   else 1: compose at 145 tokens is GPU-bound, and in the Tier 1 pilot three concurrent Z2 runs did less in total
   than one alone.
3. ``repilot``: R0 and Z2 `id` at 107K, arms 1 and 2, seeds 0 and 1, ``max_steps`` 200,000, ``patience`` 20,000,
   lr 1e-3; R0 arm 1 first, since the pre-registered primary reading (plan decision 4 (i)) needs it.

When stage 3 is finished the queue writes the manifest ``docs/results/compose-repilot-runs.json`` (run ids,
configs, code fingerprint, commit) that the report reads. Logs and the plan state are in ``runs/_repilot/``; an
OS lock on ``runs/_repilot/queue.lock`` stops a second queue (exit 3). The queue's machinery (cells, status,
jobs, lock, manifest) is ``scripts/tier1_pilot.py``'s.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from latent_logic.train.config import RunConfig, run_id  # noqa: E402

_spec = importlib.util.spec_from_file_location("tier1_pilot", ROOT / "scripts" / "tier1_pilot.py")
P = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("tier1_pilot", P)
_spec.loader.exec_module(P)

CORPUS = "compose_x5"
RUNGS = ("R0", "Z2")
ARMS = ("fixed", "looped")
BUDGET = "107K"
SEEDS = (0, 1)
MAX_STEPS = 200_000
PATIENCE = 20_000
LR = 1e-3  # the 107K evaluate pick of both arms (Tier 1 lr stage); T1-D8 changes data and steps, not lr
THROUGHPUT_STEPS = 2_000
PAIR_GAIN = 1.3  # two at once only if the pair is at least this much faster than one after the other
STAGE_DIR = "_repilot"
CONFIG_DIR = ROOT / "configs" / "repilot"
MANIFEST = ROOT / "docs" / "results" / "compose-repilot-runs.json"


def _cell(stage: str, rung: str, arm: str, seeds, **kw) -> "P.Cell":
    cfg = {"task": "compose", "split": "id", "rung": rung, "corpus": CORPUS, "arm": arm, "budget": BUDGET, "lr": LR,
           **kw, "name": f"repilot-{stage}"}
    return P.Cell(stage, cfg, tuple(seeds))


def throughput_cells() -> list:
    alone = [_cell("throughput", r, a, (0,), max_steps=THROUGHPUT_STEPS, patience=0) for r in RUNGS for a in ARMS]
    pair = [_cell("throughputpair", "Z2", a, (1,), max_steps=THROUGHPUT_STEPS, patience=0) for a in ARMS]
    return alone + pair


def repilot_cells() -> list:
    return [_cell("repilot", r, a, SEEDS, max_steps=MAX_STEPS, patience=PATIENCE) for r in RUNGS for a in ARMS]


def expand_cells(cells: list, out_dir: str | Path = "runs") -> list[RunConfig]:
    return P.expand(cells, out_dir)


def jobs_from_throughput(alone_s: dict, pair_s: dict) -> int:
    """``alone_s`` / ``pair_s``: training seconds of the Z2 arm-1 and arm-2 throughput runs, one at a time and
    together. 2 if the pair's wall time (the slower of the two) beats the sum of the solo times by ``PAIR_GAIN``."""
    gain = (alone_s["fixed"] + alone_s["looped"]) / max(pair_s["fixed"], pair_s["looped"])
    return 2 if gain >= PAIR_GAIN else 1


def _train_s(cfg: RunConfig) -> float:
    return float(P._done(cfg)["train_time_s"])


def plan(out_dir: str | Path = "runs") -> dict:
    """The queue's stage, its pending runs and the ``--jobs`` choice, from the run directories alone."""
    st = {"stage": None, "cells": [], "pending": [], "jobs": None, "throughput": None, "runs": {}, "lr": None,
          "schedule": None}
    thr = throughput_cells()
    stages = (("throughput_alone", thr[:4]), ("throughput_pair", thr[4:]))
    for name, cells in stages:
        cfgs = P._unique(expand_cells(cells, out_dir))
        for c in cfgs:
            st["runs"][run_id(c)] = {"stage": name, "status": P.status(c), "config": c.canonical()}
        pending = [c for c in cfgs if P.status(c) == "pending"]
        if pending:
            st.update(stage=name, cells=cells, pending=pending)
            return st
    failed = [rid for rid, v in st["runs"].items() if v["status"] != "done"]
    if failed:
        raise RuntimeError(f"throughput runs failed the gate: {failed}")
    by = {(c.rung, c.arm, c.seed): c for c in expand_cells(thr, out_dir)}
    alone = {a: _train_s(by["Z2", a, 0]) for a in ARMS}
    pair = {a: _train_s(by["Z2", a, 1]) for a in ARMS}
    sps = {f"{r}/{a}": THROUGHPUT_STEPS / _train_s(by[r, a, 0]) for r in RUNGS for a in ARMS}
    st["jobs"] = jobs_from_throughput(alone, pair)
    st["throughput"] = {"steps_per_s_alone": sps, "z2_train_s_alone": alone, "z2_train_s_pair": pair,
                        "pair_gain": (alone["fixed"] + alone["looped"]) / max(pair.values())}
    serial = sum(len(SEEDS) * MAX_STEPS / v for v in sps.values())
    st["schedule"] = {"max_steps": MAX_STEPS, "patience": PATIENCE, "jobs": st["jobs"],
                      "serial_s_at_max_steps": serial}
    cells = repilot_cells()
    cfgs = expand_cells(cells, out_dir)
    for c in cfgs:
        st["runs"][run_id(c)] = {"stage": "repilot", "status": P.status(c), "config": c.canonical()}
    pending = [c for c in cfgs if P.status(c) == "pending"]
    st.update(stage="repilot" if pending else "done", cells=cells, pending=pending)
    return st


def _save_state(st: dict, out: Path, stage_dir: str = STAGE_DIR) -> None:
    d = out / stage_dir
    d.mkdir(parents=True, exist_ok=True)
    keep = {k: st[k] for k in ("stage", "jobs", "throughput", "schedule", "runs")}
    keep["n_pending"] = len(st["pending"])
    keep["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (d / "plan.json").write_text(json.dumps(keep, indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--jobs", type=int, default=None, help="override the measured choice for the re-pilot stage")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    logs = out / STAGE_DIR / "logs"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logs.parent.mkdir(parents=True, exist_ok=True)
        with (logs.parent / "queue.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def jobs_for(st: dict) -> int:
        if st["stage"] == "throughput_pair":
            return 2
        return 1 if st["stage"] == "throughput_alone" else (args.jobs or st["jobs"])

    return run_queue(plan, args, out, log, STAGE_DIR, "compose-repilot", "repilot", jobs_for, "re-pilot")


def run_queue(plan_fn, args, out: Path, log, stage_dir: str, name: str, report_stage: str, jobs_for,
              label: str) -> int:
    """The queue loop shared by the compose re-pilot and the Z2 curriculum: lock (exit 3), refusal after a code
    change (exit 4), then rounds of ``plan_fn(out_dir)`` until its stage is ``done``, when the manifest is frozen.
    ``args`` needs ``out_dir``, ``config_dir``, ``manifest``, ``device`` and ``dry_run``."""
    logs = out / stage_dir / "logs"
    lock = None if args.dry_run else P.acquire_lock(out, stage_dir)
    if not args.dry_run and lock is None:
        print(f"another {label} queue is already running on {out}; not starting", file=sys.stderr)
        return 3
    if msg := P.frozen_under_other_code(args.manifest):
        print(msg, file=sys.stderr)
        return 4
    if lock:
        log(f"queue started (pid {os.getpid()})")
    if sys.platform == "win32" and not args.dry_run:
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    last_pending = None
    while True:
        st = plan_fn(args.out_dir)
        _save_state(st, out, stage_dir)
        pending_ids = sorted(run_id(c) for c in st["pending"])
        if pending_ids and pending_ids == last_pending:
            log(f"stage {st['stage']}: the last round exited 0 but these runs are still pending: {pending_ids}; "
                "the run ids this queue computes do not match the ones train.py writes; stopped")
            return 1
        last_pending = pending_ids
        if st["stage"] == "done":
            g = [k for k, r in st["runs"].items() if r["status"] == "gate_failed"]
            if not args.dry_run:
                path = P.freeze(st, args.manifest, name, report_stage)
                log(f"{label} complete; manifest {path}" + (f"; gate failures (final): {g}" if g else ""))
            return 0
        paths = {c.stem: p for c, p in zip(st["cells"], P.write_configs(st["cells"], args.config_dir))}
        jobs_n = jobs_for(st)
        log(f"stage {st['stage']}: {len(st['pending'])} pending, {jobs_n} at a time"
            + (f"; throughput {st['throughput']}" if st.get("throughput") and st["stage"] == "repilot" else ""))
        if args.dry_run:
            for c in st["pending"]:
                print(f"  {run_id(c)} {c.arm} {c.budget} {c.task}/{c.split} {c.rung} {c.corpus} seed {c.seed} "
                      f"max_steps {c.max_steps:,} lr {c.lr:g}")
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
        if P.run_jobs(jobs, jobs_n, log):
            return 1

if __name__ == "__main__":
    sys.exit(main())
