"""EX report (docs/plans/2026-11-01-z2-extrapolation.md task 3): ``docs/results/z2-extrapolation.md``.

    .venv\\Scripts\\python scripts/ex_report.py            # needs the EX manifest; CUDA for pairs and exit by k
    .venv\\Scripts\\python scripts/ex_report.py --no-pairs --no-exit  # no model loads
    .venv\\Scripts\\python scripts/ex_report.py --manifest docs/results/z2-ex-shift-runs.json --output docs/results/z2-ex-shift.md

Reads the EX runs from ``docs/results/z2-ex-runs.json`` (or ``--manifest``) and the ID curriculum runs from
``docs/results/z2-curriculum-runs.json``, and states the plan's pre-registered reading (decision 6) in its order:

* (0) control: R0 is >= 0.95 at every k = 5..8 on both arms and both seeds; if not, Z2 is reported, not read for depth;
* (i) primary: every run passes stage 4 (validation on k <= 4 >= 0.95); a run that does not gets no EX reading;
* (ii) for the Z2 runs that pass (i), with the control holding: EX accuracy at k = 5..8 against H4 at k = 8 (arm 1
  <= 0.60, arm 2 >= 0.85), EXP-2 line 136 for arm 1, accuracy at the exit and at T_max for arm 2;
* (iii) always: exit by k for the looped runs (ID and EX), stage timeline, regime, minimal pairs;
* (iv) if (i) fails on every run: debug before reading anything.

Everything comes from ``done.json``, ``metrics.jsonl``, ``config.yaml`` and the runs' ``best.pt``; nothing is typed
by hand. Every reading is under a curriculum, at 2 seeds, and under the batch's variant, read from its configs:
random position offsets (T1-D12, corpus ``compose_x5``) or stage shift and length padding (T1-D13, corpus
``compose_shift``).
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


CR = _load("curriculum_report")
RR, R = CR.RR, CR.R

OUT = ROOT / "docs" / "results" / "z2-extrapolation.md"
MANIFEST = ROOT / "docs" / "results" / "z2-ex-runs.json"
ID_MANIFEST = ROOT / "docs" / "results" / "z2-curriculum-runs.json"
EX_KS = (5, 6, 7, 8)
STOP = 4  # the curriculum's last stage on EX: training holds k <= 4
H4 = {"fixed": ("≤", 0.60), "looped": ("≥", 0.85)}  # EXP-2 H4, Z2 EX accuracy at k = 8
CAVEAT = ("under a curriculum (EXP-2 trains EX on k ≤ 4 jointly) and with random position offsets in training "
          "(T1-D12)")
# per variant: plan link and decision, caveat, what training does to positions and stages
VARIANTS = {
    "offset": ("[2026-11-01-z2-extrapolation.md](../plans/2026-11-01-z2-extrapolation.md); owner decision T1-D12",
               CAVEAT, "Training rows start at a random position in the table; validation and test at position 0."),
    "shift": ("[2026-11-01-ex-stage-shift.md](../plans/2026-11-01-ex-stage-shift.md); owner decision T1-D13",
              "under a curriculum (EXP-2 trains EX on k ≤ 4 jointly), with each chain starting at a random stage and "
              "padded with distractors to the test lengths (T1-D13)",
              "Each chain starts at a random stage, so every stage token occurs at k ≤ 4, and is padded with "
              "distractors to a length drawn up to the k = 8 worst case, so training reaches every test length; no "
              "position offsets."),
}


def variant(runs: list[dict]) -> str:
    return "shift" if any(r["cfg"].get("corpus") == "compose_shift" for r in runs) else "offset"


def _key(r: dict) -> tuple:
    return r["cfg"]["rung"], r["cfg"]["arm"], r["cfg"]["seed"]


def _acc(r: dict) -> dict[int, float]:
    return RR.acc_by_k(r)


def control_reading(runs: list[dict]) -> dict:
    """Decision 6 (0): every R0 run, both arms and both seeds present, is >= ``RR.FLAT`` at every k = 5..8."""
    r0 = sorted((r for r in runs if r["cfg"]["rung"] == "R0"), key=_key)
    rows = [{"run": r["id"], "arm": r["cfg"]["arm"], "seed": r["cfg"]["seed"], "acc": _acc(r),
             "holds": all(_acc(r).get(k, 0.0) >= RR.FLAT for k in EX_KS)} for r in r0]
    complete = {(x["arm"], x["seed"]) for x in rows} >= {(a, s) for a in ("fixed", "looped") for s in RR.SEEDS}
    failing = [x for x in rows if not x["holds"]]
    return {"holds": complete and not failing, "complete": complete, "rows": rows, "failing": failing}


def _stage4_step(done: dict) -> int | None:
    return next((s["passed"] for s in done["curriculum"]["stages"] if s["k"] == STOP), None)


def primary_reading(runs: list[dict]) -> dict:
    """Decision 6 (i): every run passes stage 4. Runs that do not are named and get no EX reading."""
    rows = [{"run": r["id"], "rung": r["cfg"]["rung"], "arm": r["cfg"]["arm"], "seed": r["cfg"]["seed"],
             "passed": _stage4_step(r["done"]), "k_reached": CR.k_reached(r["done"]), "r": r}
            for r in sorted(runs, key=_key)]
    failing = [x for x in rows if x["passed"] is None]
    return {"holds": not failing, "rows": rows, "passing": [x for x in rows if x["passed"] is not None],
            "failing": failing}


def ex_readings(z2: list[dict], caveat: str = CAVEAT) -> str:
    """Decision 6 (ii), for the Z2 runs that passed stage 4."""
    if not z2:
        return "No Z2 run passed stage 4, so nothing is read from EX."
    lines = []
    for r in sorted(z2, key=_key):
        c, acc = r["cfg"], _acc(r)
        op, bound = H4[c["arm"]]
        a8 = acc.get(8, float("nan"))
        met = (a8 <= bound) if op == "≤" else (a8 >= bound)
        accs = ", ".join(f"k{k} {acc.get(k, float('nan')):.3f}" for k in EX_KS)
        line = (f"- {CR.arm_label(c['arm']).capitalize()} s{c['seed']} (`{r['id']}`): EX test accuracy {accs}. "
                f"H4 at k = 8 ({op} {bound:.2f}): {a8:.3f}, {'as predicted' if met else 'not as predicted'}.")
        if c["arm"] == "fixed":
            line += (" EXP-2 line 136 (arm 1 flat on ID, EX collapses: a shortcut, so k* from EX only): "
                     + ("EX falls below 0.95, so this reading applies." if min(acc.get(k, 0.0) for k in EX_KS)
                        < RR.FLAT else "EX stays ≥ 0.95, so it does not."))
        else:
            t = r["done"]["test"]
            line += f" Accuracy over k = 5…8 at the exit {t['acc']:.3f}, at T_max {t['acc_tmax']:.3f}."
        lines.append(line)
    lines.append(f"- Readings at 2 seeds, {caveat}; not passes or kills.")
    return "\n".join(lines)


def _control_table(ctrl: dict) -> str:
    rows = [[f"{CR.arm_label(x['arm'])} s{x['seed']}", f"`{x['run']}`"]
            + [f"{x['acc'][k]:.3f}" if k in x["acc"] else "–" for k in EX_KS] + ["yes" if x["holds"] else "**no**"]
            for x in ctrl["rows"]]
    return R.table(["R0 run", "id"] + [f"k={k}" for k in EX_KS] + [f"≥ {RR.FLAT} at every k"], rows, "ll" + "r" * 5)


def render(ex: list[dict], cur: list[dict], exit_parts: str | None, pairs: str | None, manifest: dict,
           source: str = "docs/results/z2-ex-runs.json") -> str:
    ctrl, prim = control_reading(ex), primary_reading(ex)
    z2_pass = [x["r"] for x in prim["passing"] if x["rung"] == "Z2"]
    v = variant(ex)
    plan, caveat, training = VARIANTS[v]
    corpus = sorted({r["cfg"].get("corpus") or "compose" for r in ex})
    head = (f"# Z2 extrapolation report{' (stage shift)' if v == 'shift' else ''}\n\nGenerated by "
            f"`scripts/ex_report.py` on {dt.date.today().isoformat()} from the {len(ex)} EX runs in `{source}` "
            f"(commit {(manifest.get('commit') or '')[:7]}, code fingerprint {manifest.get('code_fingerprint')}) and "
            f"the {len(cur)} ID curriculum runs. Plan: {plan}.\n\n"
            f"R0 and Z2 `ex` on {', '.join(f'`{c}`' for c in corpus)} at 107K: train on k ≤ 4 with the curriculum "
            "(stages 1…4, threshold 0.95), test on k = 5…8, lr 1e-3, up to 200,000 steps with patience 20,000. "
            + training + " Every reading here is " + caveat + ", at 2 seeds; nothing passes or kills a prediction.\n")
    control = ("**The control holds.**" if ctrl["holds"] else
               "**The control does not hold" + ("" if ctrl["complete"] else " (an R0 arm or seed is missing)")
               + f": {len(ctrl['failing'])} of {len(ctrl['rows'])} R0 runs fall below {RR.FLAT} at some k = 5…8.** "
               "Z2's EX accuracy is reported below but not read for depth; the next lever is an owner decision.")
    stage4 = "\n".join(f"- {x['rung']} {CR.arm_label(x['arm'])} s{x['seed']} (`{x['run']}`): "
                       + (f"passed at step {x['passed']:,}." if x["passed"] is not None
                          else f"**not passed** (k_reached {x['k_reached']}).") for x in prim["rows"])
    parts = [
        head,
        "## (0) Control: R0 extrapolates\n\nPre-registered (plan decision 6 (0)): R0 ≥ 0.95 at every k = 5…8 on "
        "both arms and both seeds. " + control + "\n\n" + _control_table(ctrl) + "\n",
        "## (i) Primary: stage 4 passed\n\nRequired of every run: pass stage 4 (validation on k ≤ 4 ≥ 0.95). **Condition (i) "
        + ("holds" if prim["holds"] else f"does not hold on {len(prim['failing'])} of {len(prim['rows'])} runs")
        + ".**\n\n" + stage4 + "\n",
        "## (ii) Z2 on EX\n\n" + ("Not read for depth: the control does not hold. The figures are in (iii).\n"
                                  if not ctrl["holds"] else ex_readings(z2_pass, caveat) + "\n"),
        "## (iii) Every run\n\n### Accuracy by k\n\nEX:\n\n" + R.compose_table(ex) + "\n\nID curriculum (trained on "
        "k = 1…8; `z2-curriculum.md`):\n\n" + R.compose_table(cur) + "\n",
    ]
    if exit_parts:
        parts.append("### Exit iteration by k (looped runs)\n\nAgainst EXP-2 H3 (Z2 0.5–1.0 iterations per link) and "
                     "CLAUDE.md (0.7–1.3 per `depth_parallel` level). On EX, k = 5…8 are all `depth_parallel` 4 "
                     "(training covered 1–3) and `steps_sequential` 5–8 (training covered 1–4).\n\n" + exit_parts)
    parts += [
        "### Stage timeline\n\nSteps at which each stage was entered → passed.\n\n" + CR.timeline_table(ex) + "\n",
        "### Regime\n\nFinal train loss is on the k ≤ 4 mix; best validation is on k ≤ 4 (EX validation holds no "
        f"test length).\n\n" + RR.regime_table(ex) + "\n",
    ]
    if pairs:
        parts.append("### Minimal pairs\n\nShare of pairs whose two members get different answers, with the share split "
                     "correctly in brackets, by k.\n\n" + pairs + "\n")
    parts += [R.t_params(ex), R.t_gate(ex)]
    if not prim["passing"]:
        parts.append("## (iv) No run passed stage 4\n\nThe ID curriculum runs passed k ≤ 4 on 3 of 4 runs, so this "
                     "contradicts them; debug before reading anything.\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--id-manifest", type=Path, default=ID_MANIFEST)
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-pairs", action="store_true")
    ap.add_argument("--no-exit", action="store_true")
    args = ap.parse_args(argv)
    runs_dir = ROOT / "runs"
    ex = R.load_runs(R.manifest_run_dirs(args.manifest, runs_dir)[0])
    cur = R.load_runs(R.manifest_run_dirs(args.id_manifest, runs_dir)[0])
    exit_parts = pairs = None
    if not args.no_exit:
        EK = _load("exit_by_k")
        looped = sorted((r for r in cur + ex if r["cfg"]["arm"] == "looped"),
                        key=lambda r: (r["cfg"]["split"] != "id", r["cfg"]["rung"], r["cfg"]["seed"]))
        exit_parts = EK.render([(f"{r['cfg']['rung']} `{r['cfg']['split']}` · looped · s{r['cfg']['seed']} "
                                 f"(`{r['id']}`)", EK.score_run(r, args.device)) for r in looped])
    if not args.no_pairs:
        pairs = _load("tier1_digs").pair_splits(R, ex, args.device, split="ex")
    source = args.manifest.resolve()
    source = source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else source.as_posix()
    text = render(ex, cur, exit_parts, pairs, json.loads(args.manifest.read_text(encoding="utf-8")), source)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
