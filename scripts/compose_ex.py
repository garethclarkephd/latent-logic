"""EX queue under the curriculum (docs/plans/2026-11-01-z2-extrapolation.md tasks 2 and 4; T1-D12, T1-D13).

    .venv\\Scripts\\python scripts/compose_ex.py                  # every stage, resumable
    .venv\\Scripts\\python scripts/compose_ex.py --dry-run        # the current stage and its runs
    .venv\\Scripts\\python scripts/compose_ex.py --variant shift  # T1-D13 (docs/plans/2026-11-01-ex-stage-shift.md)

Two variants. ``offset`` (the default, T1-D12) trains on ``compose_x5`` with random position offsets. ``shift``
(T1-D13) trains on ``compose_shift``, whose chains start at a random stage and are padded to the test lengths, with
offsets off. Before its first stage it checks, per rung and split seed, that no test token is missing from the
training inputs and no test input is longer than the longest training input, and stops (exit 5) otherwise.

Stages, each resumable (a run with ``done.json`` is skipped; exit 2, a gate failure, is final):

1. ``smoke``: 2,000-step runs on the variant's corpus, Z2 ``ex``, arms 1 and 2, seed 0, ``patience`` 0: the variant
   on the real corpus, before the long runs.
2. ``ex``: R0 (the control, first) and Z2, ``ex`` (train k <= 4, test k = 5..8), arms 1 and 2, seeds 0 and 1, 107K,
   the Z2 curriculum's recipe with the curriculum over ``meta.k`` from 1 to 4, one at a time.

When stage 2 is finished the queue writes the variant's manifest (``docs/results/z2-ex-runs.json``,
``z2-ex-shift-runs.json``). Logs and the plan state are in ``runs/_ex/`` (``runs/_ex_shift/``); an OS lock stops a
second queue (exit 3), and a manifest frozen under other code stops the queue (exit 4). The queue loop is
``compose_repilot.run_queue``.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from latent_logic.data.splits import ex_coverage  # noqa: E402
from latent_logic.train import data as D  # noqa: E402
from latent_logic.train.config import RunConfig, run_id  # noqa: E402

_spec = importlib.util.spec_from_file_location("compose_curriculum", ROOT / "scripts" / "compose_curriculum.py")
C = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("compose_curriculum", C)
_spec.loader.exec_module(C)
Q, P = C.Q, C.P

RUNGS = ("R0", "Z2")  # R0 first: if the control does not extrapolate, Z2's EX says nothing about depth
CURRICULUM = {**C.CURRICULUM, "stop": 4}  # training holds k <= 4 only
RESULTS = ROOT / "docs" / "results"
VARIANTS = {
    "offset": {"corpus": C.CORPUS, "pos_offset": "random", "name": "ex", "stage_dir": "_ex",
               "config_dir": ROOT / "configs" / "ex", "manifest": RESULTS / "z2-ex-runs.json", "coverage": False},
    "shift": {"corpus": "compose_shift", "pos_offset": None, "name": "ex-shift", "stage_dir": "_ex_shift",
              "config_dir": ROOT / "configs" / "ex_shift", "manifest": RESULTS / "z2-ex-shift-runs.json",
              "coverage": True},
}
POS_OFFSET = VARIANTS["offset"]["pos_offset"]
STAGE_DIR = VARIANTS["offset"]["stage_dir"]
CONFIG_DIR = VARIANTS["offset"]["config_dir"]
MANIFEST = VARIANTS["offset"]["manifest"]


def _cell(stage: str, rung: str, arm: str, seeds, variant: str = "offset", **kw) -> "P.Cell":
    v = VARIANTS[variant]
    cfg = {"task": "compose", "split": "ex", "rung": rung, "corpus": v["corpus"], "arm": arm, "budget": C.BUDGET,
           "lr": C.LR, "curriculum": dict(CURRICULUM), **kw, "name": f"{v['name']}-{stage}"}
    if v["pos_offset"]:
        cfg["pos_offset"] = v["pos_offset"]
    return P.Cell(stage, cfg, tuple(seeds))


def smoke_cells(variant: str = "offset") -> list:
    return [_cell("smoke", "Z2", a, (0,), variant, max_steps=C.SMOKE_STEPS, patience=0) for a in C.ARMS]


def ex_cells(variant: str = "offset") -> list:
    return [_cell("ex", r, a, C.SEEDS, variant, max_steps=C.MAX_STEPS, patience=C.PATIENCE)
            for r in RUNGS for a in C.ARMS]


def coverage(variant: str = "shift") -> list[str]:
    """T1-D13 decision 5: one line per rung and split seed whose test side is not covered by its train side
    (``data.splits.ex_coverage``); empty when every one is."""
    bad = []
    for rung in RUNGS:
        for seed in C.SEEDS:
            train, _, test, _ = D.load_records("compose", "ex", seed, rung=rung, corpus=VARIANTS[variant]["corpus"])
            cov = ex_coverage(train, test)
            if not cov["ok"]:
                bad.append(f"{rung} split seed {seed}: unseen test tokens {cov['unseen_tokens']}, longest input "
                           f"train {cov['train_max_len']} / test {cov['test_max_len']}")
    return bad


def expand_cells(cells: list, out_dir: str | Path = "runs") -> list[RunConfig]:
    return P.expand(cells, out_dir)


def plan(out_dir: str | Path = "runs", variant: str = "offset") -> dict:
    """The queue's stage and its pending runs, from the run directories alone."""
    v = VARIANTS[variant]
    st = {"stage": None, "cells": [], "pending": [], "jobs": 1, "throughput": None, "runs": {}, "lr": None,
          "schedule": {"max_steps": C.MAX_STEPS, "patience": C.PATIENCE, "jobs": 1, "curriculum": CURRICULUM,
                       "pos_offset": v["pos_offset"], "corpus": v["corpus"]}}
    for name, cells in (("smoke", smoke_cells(variant)), ("ex", ex_cells(variant))):
        cfgs = P._unique(expand_cells(cells, out_dir))
        for c in cfgs:
            st["runs"][run_id(c)] = {"stage": name, "status": P.status(c), "config": c.canonical()}
        pending = [c for c in cfgs if P.status(c) == "pending"]
        if pending:
            st.update(stage=name, cells=cells, pending=pending)
            return st
    st.update(stage="done", cells=ex_cells(variant))
    return st


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="offset")
    ap.add_argument("--config-dir", type=Path, default=None, help="default: the variant's")
    ap.add_argument("--manifest", type=Path, default=None, help="default: the variant's")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    v = VARIANTS[args.variant]
    args.config_dir = args.config_dir or v["config_dir"]
    args.manifest = args.manifest or v["manifest"]
    out = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        (out / v["stage_dir"]).mkdir(parents=True, exist_ok=True)
        with (out / v["stage_dir"] / "queue.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    if v["coverage"] and not args.dry_run and not args.manifest.exists():
        if bad := coverage(args.variant):
            for line in bad:
                log(f"coverage: {line}")
            log("coverage check failed; not starting")
            return 5
        log(f"coverage check passed ({v['corpus']}: {', '.join(RUNGS)}, split seeds {C.SEEDS})")
    return Q.run_queue(functools.partial(plan, variant=args.variant), args, out, log, v["stage_dir"],
                       f"z2-{v['name']}", "ex", lambda st: 1, f"EX ({args.variant})")


if __name__ == "__main__":
    sys.exit(main())
