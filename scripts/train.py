"""Train one Tier 1 run from a YAML config (plan task 6): ``py scripts/train.py --config configs/tier1/smoke.yaml``.

Writes ``runs/<id>/`` (config.yaml, params.json, gate.json, metrics.jsonl, best.pt, done.json); a run whose
done.json exists is skipped. Overrides: ``--seed``, ``--max-steps``, ``--out-dir`` and repeatable
``--set key=value`` (YAML values), applied before the run id is computed, so an override is a different run.
``--device`` is not part of the run. Exit codes: 0 done or skipped, 2 the run's split failed the gate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from latent_logic.train.config import RunConfig, run_id  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--device", default="auto", help="auto (cuda if available, else cpu), cpu, cuda, cuda:0 ...")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--out-dir")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config field; the value is parsed as YAML (e.g. --set arm=looped)")
    args = ap.parse_args(argv)

    d = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    for kv in args.set:
        key, sep, val = kv.partition("=")
        if not sep:
            ap.error(f"--set expects KEY=VALUE, got {kv!r}")
        d[key.strip()] = yaml.safe_load(val)
    for key, val in (("seed", args.seed), ("max_steps", args.max_steps), ("out_dir", args.out_dir)):
        if val is not None:
            d[key] = val
    cfg = RunConfig.from_dict(d)

    import torch  # after argument parsing so --help is instant

    from latent_logic.train.loop import GateFailure, train

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        run_dir = train(cfg, device)
    except GateFailure as exc:
        print(f"GATE FAILURE: {exc}", file=sys.stderr)
        return 2
    print(f"run {run_id(cfg)}: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
