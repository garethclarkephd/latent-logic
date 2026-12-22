"""Z2 curriculum report (docs/plans/2026-10-31-z2-curriculum.md task 7): ``docs/results/z2-curriculum.md``.

    .venv\\Scripts\\python scripts/curriculum_report.py            # needs the curriculum manifest; CUDA for pairs
    .venv\\Scripts\\python scripts/curriculum_report.py --no-pairs # skip the minimal-pair table (no model loads)
    .venv\\Scripts\\python scripts/curriculum_report.py --manifest docs/results/z2-fixed-runs.json --repilot-manifest docs/results/z2-curriculum-runs.json --output docs/results/z2-fixed.md

Reads the curriculum runs from ``docs/results/z2-curriculum-runs.json`` and the re-pilot's Z2 runs from
``docs/results/compose-repilot-runs.json``, and states the plan's pre-registered reading (decision 7) in its order:

* (i) primary: every run passes stage 1 (k = 1 validation >= 0.95); a run that does not gets no depth reading;
* (ii) for the runs that pass (i): ``k_reached``, test accuracy by k and k* against P7, EXP-2 H1 and H2, as readings
  at 2 seeds under a curriculum (decision 1: EXP-2 trains ID on k = 1..8 jointly), not passes or kills;
* (iii) always: each run's stage timeline, regime and minimal-pair split rates, beside the re-pilot's Z2 runs;
* (iv) if (i) fails on every run: the next lever is an owner decision.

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


RR = _load("repilot_report")
R = RR.R

OUT = ROOT / "docs" / "results" / "z2-curriculum.md"
MANIFEST = ROOT / "docs" / "results" / "z2-curriculum-runs.json"
REPILOT_MANIFEST = ROOT / "docs" / "results" / "compose-repilot-runs.json"
KS = RR.KS
CAVEAT = "under a curriculum (EXP-2 line 21 trains ID on k = 1…8 jointly; plan decision 1)"


def arm_label(arm: str) -> str:
    return "arm 1" if arm == "fixed" else "arm 2"


def k_reached(done: dict) -> int:
    """The largest k whose curriculum stage was passed (0 if none). Passing stage 8 means validation over every
    k <= 8 reached the threshold, so 8 is the whole curriculum on the full mix."""
    return max((s["k"] for s in done["curriculum"]["stages"] if s["passed"] is not None), default=0)


def _stage1_step(done: dict) -> int | None:
    return next((s["passed"] for s in done["curriculum"]["stages"] if s["k"] == 1), None)


def primary_reading(runs: list[dict]) -> dict:
    """Decision 7 (i): every run passes stage 1. Runs that do not are named and get no depth reading."""
    rows = [{"run": r["id"], "arm": r["cfg"]["arm"], "seed": r["cfg"]["seed"], "stage1_passed": _stage1_step(r["done"]),
             "r": r} for r in sorted(runs, key=lambda r: (r["cfg"]["arm"], r["cfg"]["seed"]))]
    passing = [x for x in rows if x["stage1_passed"] is not None]
    failing = [x for x in rows if x["stage1_passed"] is None]
    return {"holds": not failing, "rows": rows, "passing": passing, "failing": failing}


def depth_readings(passing: list[dict]) -> str:
    """Decision 7 (ii), for the runs that passed stage 1 only."""
    if not passing:
        return "No run passed stage 1, so nothing about depth is read."
    lines = []
    for x in passing:
        ch = RR.flat_check(x["r"])
        accs = ", ".join(f"k{k} {ch['acc'].get(k, float('nan')):.3f}" for k in KS)
        lines.append(f"- {arm_label(x['arm']).capitalize()} s{x['seed']} (`{x['run']}`): k_reached "
                     f"{k_reached(x['r']['done'])}; flat (≥ {RR.FLAT} at every k) "
                     f"{'holds' if ch['holds'] else 'does not hold'}. Test accuracy by k: {accs}.")
    lines.append(f"- Read against P7 (arm 1 stops near k ≈ L + 2 = 6, arm 2 reaches 8), EXP-2 H1 (arm 1 Z2 k* ∈ "
                 f"[4, 7]; k* in the table below) and H2 (arm 2 flat), {CAVEAT}. Readings at 2 seeds, not passes or "
                 "kills.")
    return "\n".join(lines)


def fixed_reading(reached: list[int]) -> str:
    """T1-D15 decision 6 (i), from each run's k_reached."""
    if sum(k == 8 for k in reached) >= 3:
        return "learns"
    return "does not learn past k = 1" if all(k <= 1 for k in reached) else "mixed"


def stops_reading(reached: list[int], stopped: list[int]) -> str:
    """T1-D16 decision 3 (ii): each run against its patience 20,000 run, in the same order."""
    higher = sum(a > b for a, b in zip(reached, stopped))
    return "hid progress" if higher == len(reached) else "hid nothing" if higher == 0 else "hid progress on some runs"


def data_reading(reached: list[int], best_before: int) -> str:
    """T1-D17 decision 3 (ii): each run's k_reached against the best of the 3,000-pair runs; not paired (T1-D16)."""
    higher = sum(k > best_before for k in reached)
    return "helps" if higher == len(reached) else "does not help" if higher == 0 else "helps on some runs"


def gap_reading(k3: list[float]) -> str:
    """T1-D17 decision 3 (iii): test accuracy at k = 3 on the runs that trained on it, against 0.82–0.86 (T1-D16)."""
    if not k3:
        return "does not apply"
    if all(a >= 0.95 for a in k3):
        return "closed"
    return "narrower" if all(a > 0.86 for a in k3) else "unchanged"


def arm1_reading(reached: list[int]) -> str:
    """T1-D16 decision 3 (iii): does arm 1 pass stage 1?"""
    return "leaves" if all(k >= 1 for k in reached) else "stays" if all(k == 0 for k in reached) else "split"


def trajectory_gap(a: list[dict], b: list[dict]) -> tuple[int, float]:
    """T1-D16 decision 4: shared steps, and the largest difference in stage validation over them."""
    other = {r["step"]: r["stage_val_acc"] for r in b}
    gaps = [abs(r["stage_val_acc"] - other[r["step"]]) for r in a if r["step"] in other]
    return len(gaps), max(gaps, default=0.0)


def patience_replay(rows: list[dict], patience: int) -> tuple[int | None, int]:
    """Where the loop's patience rule would have stopped this run's metrics, and k_reached there. ``None``: it would not
    have stopped. A stage's pass shows in the next row's stage; a pass of the last row is not visible."""
    progress, stage = 0, rows[0]["stage"] - 1
    for r, after in zip(rows, rows[1:] + [None]):
        passed = after is not None and after["stage"] > r["stage"]
        if passed:
            stage = r["stage"]
        if r["best"] or passed:
            progress = r["step"]
        if r["step"] - progress >= patience:
            return r["step"], stage
    return None, stage


def _metrics(run_dir: Path) -> list[dict]:
    with open(run_dir / "metrics.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def smoke_table(manifests: list[dict], runs_dir: Path) -> str:
    """T1-D15 decision 6 (s): stage validation at 1K and 2K on each manifest's smoke runs."""
    lines = ["| corpus | arm | run | 1K | 2K |", "| --- | --- | --- | ---: | ---: |"]
    for m in manifests:
        for rid, x in m["runs"].items():
            if x["stage"] != "smoke":
                continue
            acc = {r["step"]: r["stage_val_acc"] for r in _metrics(runs_dir / rid)}
            lines.append(f"| `{x['config']['corpus']}` | {x['config']['arm']} | `{rid}` | {acc[1000]:.3f} | "
                         f"{acc[2000]:.3f} |")
    return "\n".join(lines)


def stage_rows(rows: list[dict]) -> list[dict]:
    """Per stage: its steps, its peak `stage_val_acc`, its last, and the longest wait for a new peak."""
    out = {}
    for r in rows:
        s = out.setdefault(r["stage"], {"stage": r["stage"], "first": r["step"], "peak": -1.0, "peak_step": r["step"],
                                        "gap": 0})
        s["last_step"], s["last"], s["lr"], s["loss"] = r["step"], r["stage_val_acc"], r.get("lr"), r.get("train_loss")
        if r["stage_val_acc"] > s["peak"]:
            s["peak"], s["peak_step"] = r["stage_val_acc"], r["step"]
        s["gap"] = max(s["gap"], r["step"] - s["peak_step"])
    return list(out.values())


def stage_table(runs: list[dict]) -> str:
    lines = ["| arm | seed | run | stage | steps | peak | at step | last | train loss at the end | rate at the end | "
             "longest wait for a new peak |",
             "| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in sorted(runs, key=lambda r: (r["cfg"]["arm"], r["cfg"]["seed"])):
        for s in stage_rows(_metrics(Path(r["dir"]))):
            lines.append(f"| {r['cfg']['arm']} | {r['cfg']['seed']} | `{r['id']}` | {s['stage']} | "
                         f"{s['first']:,}–{s['last_step']:,} | {s['peak']:.3f} | {s['peak_step']:,} | {s['last']:.3f} | "
                         f"{s['loss']:.4f} | {s['lr']:.1e} | {s['gap']:,} |")
    return "\n".join(lines)


def parity_line(path: Path) -> str:
    if not path.exists():
        return f"`{path.name}` has not been generated."
    return next((x for x in path.read_text(encoding="utf-8").splitlines() if x.startswith("**Parity reading")),
                f"`{path.name}` holds no parity reading.")


def fixed_sections(cur: list[dict], rep_z2: list[dict], manifests: list[dict], runs_dir: Path, results: Path,
                   full: bool = False, x4: bool = False) -> list[str]:
    """T1-D15 decision 6's readings, in its order; with ``full``, T1-D16 decision 3's; with ``x4``, T1-D17's."""
    prefix = "z2-fixed-x4" if x4 else "z2-fixed-full" if full else "z2-fixed"
    reached = {r["id"]: k_reached(r["done"]) for r in cur}
    rows = sorted(cur, key=lambda r: (r["cfg"]["arm"], r["cfg"]["seed"]))
    others = sorted(rep_z2, key=lambda r: (r["cfg"]["arm"], r["cfg"]["seed"]))
    other_run = ("3,000-pair run, same arm and seed, not paired" if x4 else "patience 20,000 run" if full
                 else "`compose_x5` run")
    table = "\n".join([f"| arm | seed | run | k_reached | {other_run} | k_reached |", "| --- | ---: | --- | ---: | --- | ---: |"]
                      + [f"| {a['cfg']['arm']} | {a['cfg']['seed']} | `{a['id']}` | {reached[a['id']]} | `{b['id']}` | "
                         f"{k_reached(b['done'])} |" for a, b in zip(rows, others)])
    deep = [x for x in primary_reading(cur)["rows"] if reached[x["run"]] == 8]
    extra = []
    if full:
        replay = [(a, *patience_replay(_metrics(Path(a["dir"])), 20_000)) for a in rows]
        replay_table = "\n".join(["| arm | seed | run | would stop at | k_reached there | k_reached at 200,000 |",
                                  "| --- | ---: | --- | ---: | ---: | ---: |"]
                                 + [f"| {a['cfg']['arm']} | {a['cfg']['seed']} | `{a['id']}` | "
                                    f"{'no stop' if s is None else f'{s:,}'} | {k} | {reached[a['id']]} |"
                                    for a, s, k in replay])
    if x4:
        best_before = max(k_reached(b["done"]) for b in others)
        trained3 = [a for a in rows if reached[a["id"]] >= 2]
        k3 = [a["done"]["test"]["by"]["k"]["3"]["acc"] for a in trained3]
        gap_table = "\n".join(["| arm | seed | run | k_reached | test k = 3 | final train loss |",
                               "| --- | ---: | --- | ---: | ---: | ---: |"]
                              + [f"| {a['cfg']['arm']} | {a['cfg']['seed']} | `{a['id']}` | {reached[a['id']]} | "
                                 f"{x:.3f} | {RR.loss_end(a):.4f} |" for a, x in zip(trained3, k3)])
        extra = [
            f"## (ii) Does more data help?\n\n**Reading: {data_reading([reached[a['id']] for a in rows], best_before)}.** "
            f"Each run's k_reached against the best of the 3,000-pair runs ({best_before}), since same-seed runs are "
            "not paired (T1-D16): helps if every run is above it, does not help if none is.\n",
            f"## (iii) The gap at k = 3\n\n**Reading: {gap_reading(k3)}.** Test accuracy at k = 3 on the runs that "
            "trained on it (passed stage 2), against 0.82–0.86 on the 3,000-pair runs: closed if ≥ 0.95 on every such "
            "run, narrower if above 0.86 on every one, unchanged otherwise; does not apply if no run trained on k = 3."
            "\n\n" + (gap_table if trained3 else "No run trained on k = 3.") + "\n",
            "## Patience 20,000 replayed, not pre-registered\n\nThe loop's rule on each run's own metrics.\n\n"
            + replay_table + "\n",
        ]
    elif full:
        gaps = [(a, *trajectory_gap(_metrics(Path(a["dir"])), _metrics(Path(b["dir"])))) for a, b in zip(rows, others)]
        arm1 = [reached[a["id"]] for a in rows if a["cfg"]["arm"] == "fixed"]
        first = [abs(_metrics(Path(a["dir"]))[0]["train_loss"] - _metrics(Path(b["dir"]))[0]["train_loss"])
                 for a, b in zip(rows, others)]
        extra = [
            f"## (ii) Did the stops hide progress?\n\n**Reading: "
            f"{stops_reading([reached[a['id']] for a in rows], [k_reached(b['done']) for b in others])}.** Each run "
            "against the patience 20,000 run in the table above: hid progress if k_reached is higher on all 4, hid "
            "nothing if on none.\n\nDecision 4's check, stage validation over the steps both runs share, not a gate: "
            + "; ".join(f"`{a['id']}` at most {g:.3f} over {n}" for a, n, g in gaps) + ". The runs do not repeat. Train "
            f"loss over the first 1,000 steps differs by at most {max(first):.1e} and the differences grow from there, "
            "with the same config apart from `patience`, so the comparison above mixes the stops with run-to-run "
            "noise.\n\nNot pre-registered: the loop's patience 20,000 rule replayed on each of these runs' own metrics, "
            "which has no noise between the two figures.\n\n" + replay_table + "\n",
            f"## (iii) Does arm 1 leave stage 1?\n\n**Reading: {arm1_reading(arm1)}.** Leaves if both seeds pass stage 1, "
            "stays if neither does.\n",
        ]
    head = ["## (s) Smoke, a hint only\n\n`stage_val_acc` at 1K and 2K. The plan cites 0.844 and 0.909, which are the "
            "unpadded EX diagnostic's; the same-split `compose_x5` smoke runs are in this table.\n\n"
            + smoke_table(manifests, runs_dir) + "\n"] if not full else []
    arms_label, parity_label = ("(iv)", "(v)") if full else ("(ii)", "(iii)")
    return head + [
        f"## (i) Does Z2 learn without the cue?\n\n**Reading: {fixed_reading(list(reached.values()))}.** Pre-registered "
        f"(decision {3 if full else 6} (i)): learns if at least 3 of 4 runs reach stage 8; does not learn past k = 1 if every run stops at "
        "k_reached ≤ 1; mixed otherwise.\n\n" + table + "\n",
        *extra,
        f"## {arms_label} The arms, for runs that reach stage 8\n\n" + (depth_readings(deep) if deep else
                                                                         "No run reached stage 8, so this reading does not apply.")
        + f" Exit by k for every looped run: [{prefix}-exit-by-k.md]({prefix}-exit-by-k.md).\n",
        f"## {parity_label} Is the parity pattern gone?\n\n" + parity_line(results / f"{prefix}-layout-parity.md") + " Tables: "
        f"[{prefix}-layout-parity.md]({prefix}-layout-parity.md); T1-D13 decision 10's offsets, read separately, "
        f"[{prefix}-layout-check.md]({prefix}-layout-check.md).\n",
        "## Stage validation, not pre-registered\n\n`stage_val_acc` per stage. `best val acc` in the regime table is "
        "over all k, so it barely moves while a stage is open; patience counts from that figure's new bests.\n\n"
        + stage_table(cur) + "\n",
    ]


def timeline_table(runs: list[dict]) -> str:
    rows = []
    for r in sorted(runs, key=lambda r: (r["cfg"]["arm"], r["cfg"]["seed"])):
        d = r["done"]
        by = {s["k"]: s for s in d["curriculum"]["stages"]}
        cells = []
        for k in KS:
            s = by.get(k)
            cells.append("–" if s is None else f"{s['entered']:,} → {s['passed']:,}" if s["passed"] is not None
                         else f"{s['entered']:,} → not passed")
        rows.append([R.cell(r), f"`{r['id']}`"] + cells + [str(k_reached(d)), f"{d['steps']:,}",
                                                           d.get("stop_reason", "–")])
    return R.table(["cell", "run"] + [f"k={k}" for k in KS] + ["k_reached", "steps", "stop"], rows,
                   "ll" + "r" * 8 + "rrl")


def render(cur: list[dict], rep_z2: list[dict], pairs: tuple[str, str] | None, manifest: dict,
           source: str = "docs/results/z2-curriculum-runs.json", other_manifest: dict | None = None) -> str:
    prim = primary_reading(cur)
    corpora = {r["cfg"].get("corpus") for r in cur}
    fixed = bool(corpora & {"compose_fixed", "compose_fixed_x4"})
    x4 = "compose_fixed_x4" in corpora  # T1-D17
    full = fixed and (manifest.get("schedule") or {}).get("patience") == 0  # T1-D16
    other = ("3,000-pair" if x4 else "patience 20,000" if full else "`compose_x5` curriculum" if fixed
             else "re-pilot")  # what the runs are compared with
    other_cap = ("3,000-pair" if x4 else "Patience 20,000" if full else "`compose_x5` curriculum" if fixed
                 else "Re-pilot")
    plan = ("[2026-11-02-more-data.md](../plans/2026-11-02-more-data.md); owner decision T1-D17" if x4 else
            "[2026-11-02-no-early-stop.md](../plans/2026-11-02-no-early-stop.md); owner decision T1-D16" if full else
            "[2026-11-01-fixed-width-literals.md](../plans/2026-11-01-fixed-width-literals.md); owner decision T1-D15"
            if fixed else "[2026-10-31-z2-curriculum.md](../plans/2026-10-31-z2-curriculum.md); owner decision T1-D11")
    corpus = sorted({r["cfg"].get("corpus") or "compose" for r in cur}) or ["compose_x5"]
    stage1 = "\n".join(
        f"- {arm_label(x['arm']).capitalize()} s{x['seed']} (`{x['run']}`): "
        + (f"passed at step {x['stage1_passed']:,}." if x["stage1_passed"] is not None else "**not passed.**")
        for x in prim["rows"])
    passing_runs = [x["r"] for x in prim["passing"]]
    title = (" (fixed-width literals, four times the pairs, no early stop)" if x4 else
             " (fixed-width literals, no early stop)" if full else " (fixed-width literals)" if fixed else "")
    stopping = ("to 200,000 steps with early stopping off" if full else "up to 200,000 steps with patience "
                "20,000 (counted from the last new best or stage passed)")
    head = (f"# Z2 curriculum report{title}\n\nGenerated by "
            f"`scripts/curriculum_report.py` on {dt.date.today().isoformat()} "
            f"from the {len(cur)} curriculum runs in `{source}` (commit "
            f"{(manifest.get('commit') or '')[:7]}, code fingerprint {manifest.get('code_fingerprint')}) and the "
            f"{len(rep_z2)} {other} Z2 runs. Plan: {plan}.\n\n"
            f"Z2 `id` on {', '.join(f'`{c}`' for c in corpus)} at 107K, lr 1e-3, {stopping}. "
            "Stage s trains on every item with k ≤ s and "
            "opens stage s + 1 when validation on k ≤ s reaches 0.95. Every reading here is " + CAVEAT + ", at 2 "
            "seeds; nothing passes or kills a prediction.\n")
    parts = [head] + (fixed_sections(cur, rep_z2, [manifest, other_manifest], ROOT / "runs", ROOT / "docs" / "results",
                                     full, x4)
                      if fixed else [
        "## (i) Primary: stage 1 passed\n\nPre-registered condition (plan decision 7 (i)): every run passes stage 1 "
        f"(k = 1 validation ≥ 0.95). **Condition (i) {'holds' if prim['holds'] else 'does not hold'}"
        + ("" if prim["holds"] else f" on {len(prim['failing'])} of {len(prim['rows'])} runs") + ".**\n\n" + stage1 + "\n",
        "## (ii) Depth readings\n\nRuns that passed stage 1 only.\n\n" + depth_readings(prim["passing"]) + "\n",
    ])
    if passing_runs and not fixed:
        parts.append("### Accuracy by k (runs that passed stage 1)\n\n" + R.COMPOSE_NOTE + "\n\n"
                     + R.compose_table(passing_runs) + "\n")
    parts += [
        f"## {'Every run' if fixed else '(iii) Every run'}\n\n### Stage timeline\n\nSteps at which each stage was entered → passed.\n\n"
        + timeline_table(cur) + "\n",
        "### Regime\n\nA run fits its training set when its final train loss (mean over the last 1K steps, on the "
        f"last stage's mix) is < {RR.FIT_LOSS}; it memorises when it fits but its best validation accuracy is < "
        f"{RR.GENERALISES}.\n\nThese runs:\n\n" + RR.regime_table(cur) + f"\n\n{other_cap} Z2:\n\n"
        + RR.regime_table(rep_z2) + "\n",
        "### Accuracy by k, every run\n\nThese runs:\n\n" + R.compose_table(cur) + f"\n\n{other_cap} Z2:\n\n"
        + R.compose_table(rep_z2) + "\n",
    ]
    if pairs:
        parts.append("### Minimal pairs\n\nShare of pairs whose two members get different answers, with the share split "
                     "correctly in brackets, by k (a pair split at random is correct half the time).\n\nThese runs:\n\n"
                     + pairs[0] + f"\n\n{other_cap} Z2:\n\n" + pairs[1] + "\n")
    parts += [R.t_params(cur), R.t_gate(cur)]
    if not prim["passing"] and not full:  # T1-D16 and T1-D17 have their own (iv), and their next lever is in the ledger
        parts.append("## (iv) No run passed stage 1\n\nThe single Z2 step is not learned at this scale and data under "
                     "this recipe. Which lever comes next (more k = 1 data, lr, or the architecture) is an owner "
                     "decision; it is recorded in the Tier 1 ledger.\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--repilot-manifest", type=Path, default=REPILOT_MANIFEST)
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-pairs", action="store_true")
    args = ap.parse_args(argv)
    runs_dir = ROOT / "runs"
    cur = R.load_runs(R.manifest_run_dirs(args.manifest, runs_dir)[0])
    rep_z2 = [r for r in R.load_runs(R.manifest_run_dirs(args.repilot_manifest, runs_dir)[0])
              if r["cfg"].get("rung") == "Z2"]
    pairs = None
    if not args.no_pairs:
        digs = _load("tier1_digs")
        pairs = (digs.pair_splits(R, cur, args.device), digs.pair_splits(R, rep_z2, args.device))
    source = args.manifest.resolve()
    source = source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else source.as_posix()
    text = render(cur, rep_z2, pairs, json.loads(args.manifest.read_text(encoding="utf-8")), source,
                  json.loads(args.repilot_manifest.read_text(encoding="utf-8")))
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
