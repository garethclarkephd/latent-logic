"""Compose re-pilot report (docs/plans/2026-10-31-compose-repilot.md task 7): ``docs/results/compose-repilot.md``.

    .venv\\Scripts\\python scripts/repilot_report.py            # needs the re-pilot manifest; CUDA for the pair table
    .venv\\Scripts\\python scripts/repilot_report.py --no-pairs # skip the minimal-pair table (no model loads)

Reads the re-pilot's runs from ``docs/results/compose-repilot-runs.json`` and the Tier 1 pilot's compose ``id`` runs
from ``docs/results/tier1-pilot-runs.json``, and states the plan's pre-registered reading (decision 4) in its order:

* (i) primary: arm 1 on R0 ``id`` scores >= 0.95 at every k = 1..8, on each seed separately (EXP-2 line 19);
* (ii) only if (i) holds: the Z2 readings for P7, EXP-2 H1 and H2, as readings at 2 seeds;
* (iii) always: each run's regime (fits and generalises / memorises / does not fit), minimal-pair split rates, the
  best step and whether early stopping fired, beside the pilot's compose ``id`` runs;
* (iv) if (i) fails: Z2 is not read, and the next lever is an owner decision.

Everything comes from ``done.json``, ``metrics.jsonl`` and ``config.yaml``; nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


R = _load("tier1_report")

OUT = ROOT / "docs" / "results" / "compose-repilot.md"
MANIFEST = ROOT / "docs" / "results" / "compose-repilot-runs.json"
PILOT_MANIFEST = ROOT / "docs" / "results" / "tier1-pilot-runs.json"
FLAT = 0.95  # EXP-2 line 19: "flat" means >= 95% at every k <= 8
KS = tuple(range(1, 9))
SEEDS = (0, 1)
FIT_LOSS = 0.05  # final train loss under this: the run fits its training set
GENERALISES = 0.9  # best validation accuracy at or above this, with a fitted training set: fits and generalises


def regime(loss_end: float, best_val: float) -> str:
    """Plan decision 4 (iii): a run fits its training set when its final train loss is < 0.05; it memorises when it
    fits but its best validation accuracy is < 0.9."""
    if loss_end >= FIT_LOSS:
        return "does not fit"
    return "memorises" if best_val < GENERALISES else "fits and generalises"


def acc_by_k(run: dict) -> dict[int, float]:
    by = ((run["done"].get("test") or {}).get("by") or {}).get("k") or {}
    return {int(k): v["acc"] for k, v in by.items() if v.get("n")}


def flat_check(run: dict) -> dict:
    acc = acc_by_k(run)
    missing = [k for k in KS if k not in acc]
    worst_k = min(acc, key=lambda k: acc[k]) if acc else None
    return {"seed": run["cfg"]["seed"], "run": run["id"], "holds": not missing and all(acc[k] >= FLAT for k in KS),
            "worst_k": worst_k, "worst_acc": acc.get(worst_k), "missing_k": missing, "acc": acc}


def primary_reading(runs: list[dict]) -> dict:
    """Decision 4 (i): arm 1, R0 ``id``, >= 0.95 at every k on each of seeds 0 and 1."""
    r0 = sorted((r for r in runs if (r["cfg"].get("rung"), r["cfg"]["arm"]) == ("R0", "fixed")),
                key=lambda r: r["cfg"]["seed"])
    if tuple(r["cfg"]["seed"] for r in r0) != SEEDS:
        raise ValueError(f"the primary reading needs arm 1 R0 runs at seeds {SEEDS}, got "
                         f"{[r['cfg']['seed'] for r in r0]}")
    seeds = [flat_check(r) for r in r0]
    return {"holds": all(s["holds"] for s in seeds), "seeds": seeds}


def loss_end(run: dict) -> float:
    lines = (run["dir"] / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[-1])["train_loss"]


def regime_table(runs: list[dict]) -> str:
    rows = []
    for r in runs:
        d, c = r["done"], r["cfg"]
        le = loss_end(r)
        rows.append([R.cell(r), f"`{r['id']}`", f"{d.get('n_train', 0):,}", f"{c['max_steps']:,}", f"{d['steps']:,}",
                     f"{d['best_step']:,}", d.get("stop_reason", "–"), f"{le:.4f}", f"{d['best_val_acc']:.4f}",
                     regime(le, d["best_val_acc"])])
    return R.table(["cell", "run", "train n", "max steps", "steps", "best step", "stop", "final train loss",
                    "best val acc", "regime"], rows, "llrrrrlrrl")


def fit_note(runs: list[dict], rung: str, loss=loss_end) -> str | None:
    """When no run on ``rung`` fits its training set, its accuracies by k are not a reading about depth: say so, with
    where early stopping ended the runs. None when any run fits."""
    rs = [r for r in runs if r["cfg"].get("rung") == rung]
    if not rs or any(loss(r) < FIT_LOSS for r in rs):
        return None
    steps = sorted(r["done"]["steps"] for r in rs)
    best = sorted(r["done"]["best_step"] for r in rs)
    losses = sorted(loss(r) for r in rs)
    note = (f"- No {rung} run fits its training set (final train loss {losses[0]:.4f}–{losses[-1]:.4f}; 0.6931 is "
            "chance), so these accuracies are not a reading about depth: neither arm learned the task at any k.")
    if all(r["done"].get("stop_reason") == "early_stop" for r in rs):
        note += (f" Early stopping ended every run at {steps[0]:,}–{steps[-1]:,} of {rs[0]['cfg']['max_steps']:,} steps "
                 f"(best step {best[0]:,}–{best[-1]:,}); validation accuracy never left chance, so training past the "
                 "patience window is untested.")
    return note


def z2_readings(runs: list[dict]) -> str:
    """Decision 4 (ii): readings at 2 seeds against P7, EXP-2 H1 and H2. Not passes or kills."""
    lines = []
    for arm in ("fixed", "looped"):
        rs = sorted((r for r in runs if (r["cfg"].get("rung"), r["cfg"]["arm"]) == ("Z2", arm)),
                    key=lambda r: r["cfg"]["seed"])
        checks = [flat_check(r) for r in rs]
        flat = all(ch["holds"] for ch in checks)
        accs = "; ".join(f"s{ch['seed']}: " + ", ".join(f"k{k} {ch['acc'].get(k, float('nan')):.3f}" for k in KS)
                         for ch in checks)
        lines.append(f"- Arm {'1' if arm == 'fixed' else '2'} on Z2: flat (≥ {FLAT} at every k on each seed) "
                     f"{'holds' if flat else 'does not hold'}. Accuracy by k: {accs}.")
    lines.append("- Spec conditions these are read against: P7, arm 1 at chance by k ≈ L + 2 = 6 and arm 2 flat to k = 8; "
                 "EXP-2 H1, arm 1 Z2 k* ∈ [4, 7] (k* in the table below); H2, arm 2 flat. Readings at 2 seeds, not "
                 "passes or kills.")
    note = fit_note(runs, "Z2")
    if note:
        lines.append(note)
    return "\n".join(lines)


def render(rep: list[dict], pilot: list[dict], pairs: tuple[str, str] | None, manifest: dict) -> str:
    prim = primary_reading(rep)
    seed_lines = "\n".join(
        f"- Seed {s['seed']} (`{s['run']}`): {'holds' if s['holds'] else 'does not hold'}; lowest accuracy "
        f"{s['worst_acc']:.3f} at k = {s['worst_k']}" + (f"; no test items at k = {s['missing_k']}" if s["missing_k"] else "")
        + ". By k: " + ", ".join(f"{k}: {s['acc'].get(k, float('nan')):.3f}" for k in KS) + "."
        for s in prim["seeds"])
    if prim["holds"]:
        second = "## (ii) Z2 readings\n\nCondition (i) holds, so Z2 is read.\n\n" + z2_readings(rep) + "\n"
        fourth = ""
    else:
        second = ("## (ii) Z2 readings\n\nNot read: condition (i) does not hold, and the plan reads nothing off Z2 "
                  "unless arm 1 is flat on R0.\n")
        fourth = ("## (iv) Condition (i) failed\n\nThe regime of each R0 run is in (iii). Which lever comes next "
                  "(lr and weight decay tuned on compose, more data again, or another change) is an owner decision; "
                  "it is recorded in the Tier 1 ledger.\n")
    sch = manifest.get("schedule") or {}
    head = (f"# Compose re-pilot report\n\nGenerated by `scripts/repilot_report.py` on {dt.date.today().isoformat()} "
            f"from the {len(rep)} re-pilot runs in `docs/results/compose-repilot-runs.json` (commit "
            f"{(manifest.get('commit') or '')[:7]}, code fingerprint {manifest.get('code_fingerprint')}) and the "
            f"{len(pilot)} Tier 1 pilot compose `id` runs. Plan: "
            f"[2026-10-31-compose-repilot.md](../plans/2026-10-31-compose-repilot.md); owner decision T1-D8.\n\n"
            f"The re-pilot trains on `compose_x5` (3,000 pairs per (rung, order, k) cell, five times the pilot's) for "
            f"up to {sch.get('max_steps', 200_000):,} steps with patience {sch.get('patience', 20_000):,}, lr 1e-3, "
            f"{sch.get('jobs', '?')} run(s) at a time; the pilot trained on `compose` for up to 44,000 steps with "
            f"patience 11,000. Readings are at 2 seeds; nothing here passes or kills a prediction.\n")
    parts = [
        head,
        f"## (i) Primary: arm 1 flat on R0\n\nPre-registered condition (plan decision 4 (i)): arm 1 on R0 `id` scores "
        f"≥ {FLAT} at every k = 1…8, on each seed separately. **Condition (i) "
        f"{'holds' if prim['holds'] else 'does not hold'}.**\n\n{seed_lines}\n",
        second,
        "## (iii) Every run\n\nRegime: a run fits its training set when its final train loss (mean over the last 1K "
        f"steps) is < {FIT_LOSS}; it memorises when it fits but its best validation accuracy is < {GENERALISES}.\n\n"
        "Re-pilot:\n\n" + regime_table(rep) + "\n\nTier 1 pilot, compose `id`:\n\n" + regime_table(pilot) + "\n",
        "### Accuracy by k\n\n" + R.COMPOSE_NOTE + "\n\nRe-pilot:\n\n" + R.compose_table(rep)
        + "\n\nTier 1 pilot, compose `id`:\n\n" + R.compose_table(pilot) + "\n",
    ]
    if pairs:
        parts.append("### Minimal pairs\n\nShare of pairs whose two members get different answers, with the share split "
                     "correctly in brackets, by k (a pair split at random is correct half the time).\n\nRe-pilot:\n\n"
                     + pairs[0] + "\n\nTier 1 pilot:\n\n" + pairs[1] + "\n")
    parts += [R.t_params(rep), R.t_gate(rep)]
    if fourth:
        parts.append(fourth)
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--pilot-manifest", type=Path, default=PILOT_MANIFEST)
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-pairs", action="store_true")
    args = ap.parse_args(argv)
    runs_dir = ROOT / "runs"
    rep = R.load_runs(R.manifest_run_dirs(args.manifest, runs_dir)[0])
    pilot = [r for r in R.load_runs(R.manifest_run_dirs(args.pilot_manifest, runs_dir)[0])
             if (r["cfg"]["task"], r["cfg"]["split"]) == ("compose", "id")]
    pairs = None
    if not args.no_pairs:
        digs = _load("tier1_digs")
        pairs = (digs.pair_splits(R, rep, args.device), digs.pair_splits(R, pilot, args.device))
    text = render(rep, pilot, pairs, json.loads(args.manifest.read_text(encoding="utf-8")))
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
