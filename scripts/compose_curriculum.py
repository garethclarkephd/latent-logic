"""Z2 curriculum queue (T1-D11; docs/plans/2026-10-31-z2-curriculum.md tasks 3, 4 and 6).

    .venv\\Scripts\\python scripts/compose_curriculum.py            # every stage, resumable
    .venv\\Scripts\\python scripts/compose_curriculum.py --dry-run  # the current stage and its runs
    .venv\\Scripts\\python scripts/compose_curriculum.py --variant fixed  # T1-D15 (docs/plans/2026-11-01-fixed-width-literals.md)
    .venv\\Scripts\\python scripts/compose_curriculum.py --variant fixed_full  # T1-D16 (docs/plans/2026-11-02-no-early-stop.md)
    .venv\\Scripts\\python scripts/compose_curriculum.py --variant fixed_x4  # T1-D17 (docs/plans/2026-11-02-more-data.md)

Stages, each resumable (a run with ``done.json`` is skipped; exit 2, a gate failure, is final):

1. ``smoke``: 2,000-step curriculum runs on ``compose_x5`` Z2 `id`, arms 1 and 2, seed 0, ``patience`` 0, one at a
   time: stage-1 throughput, and a first look at whether stage 1 is passed (a hint, not a reading).
2. ``curriculum``: Z2 `id` at 107K, arms 1 and 2, seeds 0 and 1, ``max_steps`` 200,000, ``patience`` 20,000,
   lr 1e-3, curriculum over ``meta.k`` from 1 to 8 at threshold 0.95 (plan decisions 2-6), one at a time (the
   re-pilot's Z2 pair gain was 0.78).

When stage 2 is finished the queue writes the manifest ``docs/results/z2-curriculum-runs.json``. Logs and the plan
state are in ``runs/_curriculum/``; an OS lock stops a second queue (exit 3), and a manifest frozen under other code
stops the queue (exit 4). The queue loop is ``compose_repilot.run_queue``. ``--variant fixed`` runs the same stages on
``compose_fixed``, with logs in ``runs/_fixed/`` and the manifest ``docs/results/z2-fixed-runs.json``. ``--variant
fixed_full`` runs stage 2 alone on ``compose_fixed`` with ``patience`` 0, with logs in ``runs/_fixed_full/`` and the
manifest ``docs/results/z2-fixed-full-runs.json``. ``--variant fixed_x4`` is ``fixed_full`` on ``compose_fixed_x4`` (four
times the pairs), with logs in ``runs/_fixed_x4/`` and the manifest ``docs/results/z2-fixed-x4-runs.json``.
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

from latent_logic.train.config import RunConfig, run_id  # noqa: E402

_spec = importlib.util.spec_from_file_location("compose_repilot", ROOT / "scripts" / "compose_repilot.py")
Q = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("compose_repilot", Q)
_spec.loader.exec_module(Q)
P = Q.P

CORPUS = "compose_x5"
ARMS = ("fixed", "looped")
BUDGET = "107K"
SEEDS = (0, 1)
MAX_STEPS = 200_000
PATIENCE = 20_000
LR = 1e-3  # as the re-pilot (decision 1: nothing else in the recipe changes)
SMOKE_STEPS = 2_000
CURRICULUM = {"key": "k", "start": 1, "stop": 8, "threshold": 0.95}
STAGE_DIR = "_curriculum"
CONFIG_DIR = ROOT / "configs" / "curriculum"
MANIFEST = ROOT / "docs" / "results" / "z2-curriculum-runs.json"
VARIANTS = {
    "x5": {"corpus": CORPUS, "name": "z2curriculum", "stage_dir": STAGE_DIR, "config_dir": CONFIG_DIR,
           "manifest": MANIFEST, "report": "z2-curriculum"},
    "fixed": {"corpus": "compose_fixed", "name": "z2fixed", "stage_dir": "_fixed", "config_dir": ROOT / "configs" / "fixed",
              "manifest": ROOT / "docs" / "results" / "z2-fixed-runs.json", "report": "z2-fixed"},
    "fixed_full": {"corpus": "compose_fixed", "name": "z2fixedfull", "stage_dir": "_fixed_full",
                   "config_dir": ROOT / "configs" / "fixed_full",
                   "manifest": ROOT / "docs" / "results" / "z2-fixed-full-runs.json", "report": "z2-fixed-full",
                   "patience": 0, "smoke": False},
    "fixed_x4": {"corpus": "compose_fixed_x4", "name": "z2fixedx4", "stage_dir": "_fixed_x4",
                 "config_dir": ROOT / "configs" / "fixed_x4",
                 "manifest": ROOT / "docs" / "results" / "z2-fixed-x4-runs.json", "report": "z2-fixed-x4",
                 "patience": 0, "smoke": False},
}


def _cell(stage: str, arm: str, seeds, variant: str = "x5", **kw) -> "P.Cell":
    v = VARIANTS[variant]
    cfg = {"task": "compose", "split": "id", "rung": "Z2", "corpus": v["corpus"], "arm": arm, "budget": BUDGET, "lr": LR,
           "curriculum": dict(CURRICULUM), **kw, "name": f"{v['name']}-{stage}"}
    return P.Cell(stage, cfg, tuple(seeds))


def smoke_cells(variant: str = "x5") -> list:
    if not VARIANTS[variant].get("smoke", True):
        return []
    return [_cell("smoke", a, (0,), variant, max_steps=SMOKE_STEPS, patience=0) for a in ARMS]


def curriculum_cells(variant: str = "x5") -> list:
    return [_cell("curriculum", a, SEEDS, variant, max_steps=MAX_STEPS,
                  patience=VARIANTS[variant].get("patience", PATIENCE)) for a in ARMS]


def expand_cells(cells: list, out_dir: str | Path = "runs") -> list[RunConfig]:
    return P.expand(cells, out_dir)


def plan(out_dir: str | Path = "runs", variant: str = "x5") -> dict:
    """The queue's stage and its pending runs, from the run directories alone."""
    st = {"stage": None, "cells": [], "pending": [], "jobs": 1, "throughput": None, "runs": {}, "lr": None,
          "schedule": {"max_steps": MAX_STEPS, "patience": VARIANTS[variant].get("patience", PATIENCE), "jobs": 1,
                       "curriculum": CURRICULUM}}
    for name, cells in (("smoke", smoke_cells(variant)), ("curriculum", curriculum_cells(variant))):
        cfgs = P._unique(expand_cells(cells, out_dir))
        for c in cfgs:
            st["runs"][run_id(c)] = {"stage": name, "status": P.status(c), "config": c.canonical()}
        pending = [c for c in cfgs if P.status(c) == "pending"]
        if pending:
            st.update(stage=name, cells=cells, pending=pending)
            return st
    st.update(stage="done", cells=curriculum_cells(variant))
    return st


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="x5")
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

    return Q.run_queue(functools.partial(plan, variant=args.variant), args, out, log, v["stage_dir"], v["report"],
                       "curriculum", lambda st: 1, "curriculum")


if __name__ == "__main__":
    sys.exit(main())
