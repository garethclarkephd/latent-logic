"""Pilot of task ``good`` (docs/plans/2026-11-14-good-task.md tasks 8 and 9).

    .venv\\Scripts\\python scripts/good_pilot.py            # the 8 runs, resumable
    .venv\\Scripts\\python scripts/good_pilot.py --dry-run  # the pending runs

One stage: ``good`` on its gate corpus, splits ``id`` (pair-safe random) and ``ex`` (train on at most 3 affected
parties, test on 4 to 8), arms 1 and 2 at 107K, seeds 0 and 1, lr 1e-3, ``max_steps`` 200,000, ``patience`` 20,000
(the compose re-pilot's recipe). A run with ``done.json`` is skipped; exit 2 from a run, a gate failure, is final.
``id`` runs go first: the ``ex`` reading is made against their accuracy by affected count.

When every run is finished the queue writes the manifest ``docs/results/good-pilot-runs.json`` (run ids, configs,
code fingerprint, commit) that ``scripts/good_report.py`` reads. Logs and the plan state are in ``runs/_good/``; an
OS lock on ``runs/_good/queue.lock`` stops a second queue (exit 3). The queue loop is ``compose_repilot.run_queue``.

``--variant full`` is the owner's choice after the pilot ("No early stop", 2026-11-14; plan ledger): the same eight
runs with ``patience`` 0, so every run trains for the full 200,000 steps. Nothing else differs. Logs in
``runs/_good_full/``, configs in ``configs/good_full/``, manifest ``docs/results/good-full-runs.json``.

``--variant seeds`` is the owner's choice after those runs ("More seeds, same recipe", 2026-11-21; plan ledger): the
``ex`` split only, both arms, seeds 0 to 9, the ``full`` recipe unchanged. Seeds 0 and 1 are the ``full`` runs
themselves (same config, same code, same run id), so they are skipped and 16 runs are new. Logs in
``runs/_good_seeds/``, configs in ``configs/good_seeds/``, manifest ``docs/results/good-seeds-runs.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from latent_logic.train.config import run_id  # noqa: E402


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


Q = _load("compose_repilot")
P = Q.P

SPLITS = ("id", "ex")
ARMS = ("fixed", "looped")
BUDGET = "107K"
SEEDS = (0, 1)
MAX_STEPS = 200_000
PATIENCE = 20_000
LR = 1e-3  # the 107K pick of both arms on evaluate (Tier 1 lr stage), as in the compose re-pilot
JOBS = 2
STAGE = "pilot"
STAGE_DIR = "_good"
CONFIG_DIR = ROOT / "configs" / "good"
MANIFEST = ROOT / "docs" / "results" / "good-pilot-runs.json"
VARIANTS = {
    "pilot": {"stage": STAGE, "name": "good-pilot", "patience": PATIENCE, "stage_dir": STAGE_DIR,
              "config_dir": CONFIG_DIR, "manifest": MANIFEST, "label": "good pilot"},
    "full": {"stage": "full", "name": "good-full", "patience": 0, "stage_dir": "_good_full",
             "config_dir": ROOT / "configs" / "good_full",
             "manifest": ROOT / "docs" / "results" / "good-full-runs.json", "label": "good pilot, no early stop"},
    # ``config_name`` is the name written into each run's config: the ``full`` one, so seeds 0 and 1 keep their ids
    "seeds": {"stage": "seeds", "name": "good-seeds", "config_name": "good-full", "patience": 0,
              "splits": ("ex",), "seeds": tuple(range(10)), "stage_dir": "_good_seeds",
              "config_dir": ROOT / "configs" / "good_seeds",
              "manifest": ROOT / "docs" / "results" / "good-seeds-runs.json", "label": "good ex, ten seeds"},
}


def cells(variant: str = "pilot") -> list:
    v = VARIANTS[variant]
    return [P.Cell(v["stage"], {"task": "good", "split": s, "arm": a, "budget": BUDGET, "lr": LR,
                                "max_steps": MAX_STEPS, "patience": v["patience"],
                                "name": v.get("config_name", v["name"])}, v.get("seeds", SEEDS))
            for s in v.get("splits", SPLITS) for a in ARMS]


def plan(out_dir: str | Path = "runs", variant: str = "pilot") -> dict:
    """The queue's state from the run directories alone: the variant's stage while a run is pending, then ``done``."""
    v = VARIANTS[variant]
    cs = cells(variant)
    cfgs = P.expand(cs, out_dir)
    runs = {run_id(c): {"stage": v["stage"], "status": P.status(c), "config": c.canonical()} for c in cfgs}
    pending = [c for c in cfgs if P.status(c) == "pending"]
    return {"stage": v["stage"] if pending else "done", "cells": cs, "pending": pending, "jobs": JOBS,
            "throughput": None, "runs": runs, "lr": None,
            "schedule": {"max_steps": MAX_STEPS, "patience": v["patience"], "jobs": JOBS}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="pilot")
    ap.add_argument("--config-dir", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=JOBS, help="runs at once on the one GPU")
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

    if not args.dry_run:
        # Two runs starting together on an empty cache both generate the corpus and one fails on the other's
        # temporary file (seen 2026-11-14), so the cache is filled here, before any run starts.
        from latent_logic.train import data as D

        D.generate_corpus("good")
    return Q.run_queue(lambda out_dir: plan(out_dir, args.variant), args, out, log, v["stage_dir"], v["name"],
                       v["stage"], lambda st: args.jobs, v["label"])


if __name__ == "__main__":
    sys.exit(main())
