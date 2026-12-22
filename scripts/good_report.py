"""Report of the ``good`` pilot (docs/plans/2026-11-14-good-task.md task 9): ``docs/results/good-pilot.md``.

    .venv\\Scripts\\python scripts/good_report.py

Reads the runs named by ``docs/results/good-pilot-runs.json`` and states the plan's four predictions, fixed before
the runs, each as held, failed or not readable with its numbers:

* G1: on ``id``, both arms reach test accuracy >= 0.95 in both seeds;
* G2: on ``ex`` (train on at most 3 affected parties, test on 4 to 8), a run reads "carried over" at >= 0.90,
  "did not" under 0.75, "partial" between; predicted: at least one arm carries over in both seeds;
* G3: among ``ex`` errors, a ``mixed`` item called ``good`` or ``bad`` (a dissenter missed) is at least twice as
  frequent as a ``good`` or ``bad`` item called ``mixed``;
* G4: the looped arm's exit iteration does not rise with the number of affected parties (slope within +/- 0.2).

Everything comes from each run's ``done.json``; nothing is typed by hand. Where ``scripts/good_checks.py`` has
written a run's ``checks.json`` (plan ledger, "Three checks"), the report adds what cheap strategies score on the
same test items, accuracy on ``mixed`` items by the number of dissenters, and whether the model reads the question.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load("tier1_pilot")

OUT = ROOT / "docs" / "results" / "good-pilot.md"
MANIFEST = ROOT / "docs" / "results" / "good-pilot-runs.json"
G1_BAR = 0.95
CARRIED, NOT_CARRIED = 0.90, 0.75
G3_RATIO = 2.0
G3_MIN_ERRORS = 20  # fewer errors than this over the ex runs: the direction of the errors is not read
G4_SLOPE = 0.2
CLASSES = ("good", "bad", "mixed", "neutral")
ARM = {"fixed": "arm 1 (fixed)", "looped": "arm 2 (looped)"}


def load_runs(manifest: Path, out_dir: Path) -> tuple[list[dict], list[str]]:
    """``(runs, missing)``: the manifest's runs that have a ``done.json``, ordered by split, arm and seed, and the
    ids of those that do not (a gate failure leaves none)."""
    runs, missing = [], []
    for d in P.manifest_run_dirs(manifest, out_dir):
        if not (d / "done.json").exists():
            missing.append(d.name)
            continue
        run = {"id": d.name, "done": json.loads((d / "done.json").read_text(encoding="utf-8"))}
        if (d / "checks.json").exists():
            run["checks"] = json.loads((d / "checks.json").read_text(encoding="utf-8"))
        runs.append(run)
    order = {"id": 0, "ex": 1}
    runs.sort(key=lambda r: (order[r["done"]["split"]], r["done"]["arm"], r["done"]["seed"]))
    return runs, missing


def ex_reading(acc: float) -> str:
    return "carried over" if acc >= CARRIED else "did not" if acc < NOT_CARRIED else "partial"


def error_directions(confusion: dict) -> tuple[int, int]:
    """``(missed, false)``: ``mixed`` items called ``good`` or ``bad``, and ``good`` or ``bad`` items called ``mixed``."""
    missed = sum(confusion.get("mixed", {}).get(p, 0) for p in ("good", "bad"))
    false = sum(confusion.get(t, {}).get("mixed", 0) for t in ("good", "bad"))
    return missed, false


def g1(runs: list[dict]) -> dict:
    rows = [(r, r["done"]["test"]["acc"]) for r in runs if r["done"]["split"] == "id"]
    return {"held": bool(rows) and all(a >= G1_BAR for _, a in rows), "rows": rows}


def g2(runs: list[dict]) -> dict:
    by_arm: dict[str, list] = {}
    for r in runs:
        if r["done"]["split"] == "ex":
            by_arm.setdefault(r["done"]["arm"], []).append((r, r["done"]["test"]["acc"]))
    carries = {arm: len(rows) >= 2 and all(ex_reading(a) == "carried over" for _, a in rows)
               for arm, rows in by_arm.items()}
    return {"held": any(carries.values()), "carries": carries, "by_arm": by_arm}


def g3(runs: list[dict]) -> dict:
    rows = [(r, *error_directions(r["done"]["test"]["confusion"])) for r in runs if r["done"]["split"] == "ex"]
    missed, false = sum(m for _, m, _ in rows), sum(f for _, _, f in rows)
    if missed + false < G3_MIN_ERRORS:
        verdict = "not readable"
    else:
        verdict = "held" if missed >= G3_RATIO * false else "failed"
    return {"verdict": verdict, "missed": missed, "false": false, "rows": rows}


def g4(runs: list[dict]) -> dict:
    rows = []
    for r in runs:
        fit = (r["done"]["test"].get("iteration_fit") or {}).get("n_affected")
        if r["done"]["arm"] == "looped" and fit:
            rows.append((r, fit))
    ok = [not math.isnan(f["slope"]) and abs(f["slope"]) <= G4_SLOPE for _, f in rows]
    return {"held": bool(rows) and all(ok), "rows": rows}


def fitted(runs: list[dict]) -> list[dict]:
    """The runs whose best validation accuracy reached the G1 bar: they learned their own training distribution."""
    return [r for r in runs if r["done"]["best_val_acc"] >= G1_BAR]


def _name(r: dict) -> str:
    d = r["done"]
    return f"{d['split']}, {ARM[d['arm']]}, seed {d['seed']}"


def _f(x, nd: int = 3) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""]


def pooled_by_dissenters(mixed: dict) -> dict:
    """``{dissenters: (acc, n)}`` from a ``{n_affected: {dissenters: {"acc", "n"}}}`` table."""
    hit: dict[str, float] = {}
    tot: dict[str, int] = {}
    for row in mixed.values():
        for j, c in row.items():
            hit[j] = hit.get(j, 0.0) + c["acc"] * c["n"]
            tot[j] = tot.get(j, 0) + c["n"]
    return {j: (hit[j] / tot[j], tot[j]) for j in sorted(tot, key=int)}


# the seed stage (plan ledger, 2026-11-21): seeds 0 and 1 were seen before the stage was chosen, so the forecasts
# are read on the new seeds only
NEW_SEED = 2
S1_LOW, S1_HIGH, S1_SEEDS = 3, 6, 8
S2_LOOPED, S2_FIXED, S2_MIN_FITTED = 2 / 3, 1 / 3, 3
S3_RATIO, S3_MIN_ERRORS = 2.0, 20


def seed_rates(runs: list[dict], new_only: bool = False) -> dict:
    """Per arm over the ``ex`` runs: ``{"n", "fitted", "carried"}``; ``carried`` counts fitted runs at or above
    the carry-over bar. ``new_only`` keeps seeds 2 and up."""
    out: dict[str, dict] = {}
    for r in runs:
        d = r["done"]
        if d["split"] != "ex" or (new_only and d["seed"] < NEW_SEED):
            continue
        a = out.setdefault(d["arm"], {"n": 0, "fitted": 0, "carried": 0})
        fit = d["best_val_acc"] >= G1_BAR
        a["n"] += 1
        a["fitted"] += fit
        a["carried"] += fit and d["test"]["acc"] >= CARRIED
    return out


def seed_forecasts(runs: list[dict]) -> dict:
    """Claude's forecasts S1 to S3, each ``held``, ``failed`` or ``not readable``, on the new seeds."""
    new = seed_rates(runs, new_only=True)
    arms = [new.get(a) for a in ("fixed", "looped")]
    if not all(arms) or any(a["n"] < S1_SEEDS for a in arms):
        s1 = "not readable"
    else:
        s1 = "held" if all(S1_LOW <= a["fitted"] <= S1_HIGH for a in arms) else "failed"
    if not all(arms) or any(a["fitted"] < S2_MIN_FITTED for a in arms):
        s2 = "not readable"
    else:
        fx, lp = arms
        s2 = "held" if (lp["carried"] / lp["fitted"] >= S2_LOOPED and fx["carried"] / fx["fitted"] <= S2_FIXED) else "failed"
    stuck = [r for r in fitted(runs) if r["done"]["split"] == "ex" and r["done"]["seed"] >= NEW_SEED
             and r["done"]["test"]["acc"] < CARRIED]
    pairs = [error_directions(r["done"]["test"]["confusion"]) for r in stuck]
    missed, invented = sum(m for m, _ in pairs), sum(f for _, f in pairs)
    if missed + invented < S3_MIN_ERRORS:
        s3 = "not readable"
    else:
        s3 = "held" if missed >= S3_RATIO * invented else "failed"
    return {"new": new, "all": seed_rates(runs), "s1": s1, "s2": s2, "s3": s3, "missed": missed, "invented": invented,
            "stuck": len(stuck)}


def seeds_section(runs: list[dict]) -> list[str]:
    f = seed_forecasts(runs)
    cell = lambda a, k: f"{a[k]} of {a['n'] if k == 'fitted' else a['fitted']}" if a else "–"  # noqa: E731
    out = ["## Ten seeds per arm", "",
           f"A run is *fitted* when its best validation accuracy is at least {G1_BAR}; a fitted run *carries over* "
           f"when its `ex` test accuracy is at least {CARRIED}. Seeds 0 and 1 are the no-early-stop runs and were "
           "seen before this stage was chosen, so the forecasts are read on seeds 2 to 9. No seed is dropped or "
           "rerun; same-seed runs are not paired across arms (T1-D16).", ""]
    out += _table(["arm", "new seeds: fitted", "of those, carried over", "all seeds: fitted", "of those, carried over"],
                  [[ARM[arm], cell(f["new"].get(arm), "fitted"), cell(f["new"].get(arm), "carried"),
                    cell(f["all"].get(arm), "fitted"), cell(f["all"].get(arm), "carried")] for arm in ("fixed", "looped")])
    out += ["Claude's forecasts, fixed in the plan's ledger before the runs (not bars the owner set):", ""]
    out += _table(["", "Forecast", "Result"], [
        ["S1", f"Each arm fits in {S1_LOW} to {S1_HIGH} of its {S1_SEEDS} new seeds", f["s1"]],
        ["S2", "Of the fitted runs, at least two thirds of the looped ones carry over and at most one third of the "
               f"fixed ones do (not read under {S2_MIN_FITTED} fitted new seeds in either arm)", f["s2"]],
        ["S3", f"Over the fitted runs that do not carry over, missed >= {S3_RATIO:g} x invented (not read under "
               f"{S3_MIN_ERRORS} errors)", f"{f['s3']}: {f['missed']} missed, {f['invented']} invented over "
                                          f"{f['stuck']} run(s)"],
    ])
    rows = []
    for r in fitted([r for r in runs if r["done"]["split"] == "ex"]):
        d = r["done"]
        lone = pooled_by_dissenters(r["checks"]["mixed"]).get("1") if r.get("checks") else None
        missed, invented = error_directions(d["test"]["confusion"])
        rows.append([_name(r), f"`{r['id']}`", f"{d['best_step']:,}", _f(d["test"]["acc"], 4), ex_reading(d["test"]["acc"]),
                     _f(lone[0]) if lone else "–", str(missed), str(invented)])
    out += ["The fitted runs:", ""]
    out += _table(["run", "id", "best step", "test acc", "reading", "lone dissenter", "missed", "invented"], rows)
    return out


def _crossed(mixed: dict) -> list[str]:
    cols = sorted({j for row in mixed.values() for j in row}, key=int)
    return _table(["affected \\ dissenters", *cols],
                  [[k, *(f"{_f(row[j]['acc'])} ({row[j]['n']:,})" if j in row else "–" for j in cols)]
                   for k, row in sorted(mixed.items(), key=lambda kv: int(kv[0]))])


def checks_sections(runs: list[dict]) -> list[str]:
    """The three checks of ``scripts/good_checks.py``, for the runs that have a ``checks.json``."""
    have = [r for r in runs if r.get("checks")]
    if not have:
        return ["## Checks on the finished checkpoints", "",
                "Not run for this stage: `scripts/good_checks.py --manifest <this stage's manifest>`.", ""]
    out = []
    lost = [r for r in have if not r["checks"]["reproduced"]]
    if lost:
        out += ["**The recomputed test accuracy differs from the stored one** for "
                + ", ".join(f"`{r['id']}`" for r in lost) + "; their rows below are not to be trusted.", ""]

    out += ["## What cheap strategies score on the same test items", "",
            "No model: each strategy is a fixed rule applied to the test items of the first run listed for the "
            "split. `sum` adds up the differences across parties (net benefit). `dominance` compares the two "
            "options' outcomes as unordered lists, without pairing them by party. `share` pairs by party but calls "
            "an item `mixed` only when the smaller side is more than 1/6 of the affected. `blind` never reads the "
            "question and guesses the pair of options from which rows tie.", ""]
    rows = []
    for split in ("id", "ex"):
        first = next((r for r in have if r["done"]["split"] == split), None)
        for rule, v in (first["checks"]["reference"].items() if first else ()):
            rows.append([split, f"`{rule}`", _f(v["acc"]),
                         *(_f((v["by_target"].get(c) or {}).get("acc")) for c in CLASSES)])
    out += _table(["split", "strategy", "all", *CLASSES], rows)

    out += ["## `mixed` items by number of dissenters", "",
            "A `mixed` item has parties on both sides; the dissenters are the smaller side. Accuracy on `mixed` "
            "items, pooled over the number of affected parties, with the number of items in brackets.", ""]
    cols = sorted({j for r in have for row in r["checks"]["mixed"].values() for j in row}, key=int)
    out += _table(["run", *(f"{j} dissenter{'s' if j != '1' else ''}" for j in cols)],
                  [[_name(r), *(f"{_f(p[j][0])} ({p[j][1]:,})" if j in p else "–" for j in cols)]
                   for r in have for p in [pooled_by_dissenters(r["checks"]["mixed"])]])
    for r in fitted(have):
        out += [f"**{_name(r)}** (`{r['id']}`), by number of affected parties:", ""]
        out += _crossed(r["checks"]["mixed"])
        out += ["The `share` strategy on the same items:", ""]
        out += _crossed(r["checks"]["reference"]["share"]["mixed"])

    out += ["## Does the model read the question", "",
            "The same tables with another question, labels recomputed from the table. `swap` exchanges the two "
            "options in the question, so every `good` item becomes `bad` and the reverse. `other pair` asks about "
            "two options the table was not built around. 'Followed' is the share of items whose right answer "
            "changed that got the new right answer; 'kept' is the share of them where the model repeated its "
            "earlier answer. A model that ignores the question keeps every answer.", ""]
    out += _table(["run", "swap: accuracy", "followed", "kept", "other pair: accuracy", "followed", "kept"],
                  [[_name(r), _f(s["acc"]), _f(s["changed"]["followed"]), _f(s["changed"]["kept_answer"]),
                    _f(o["acc"]), _f(o["changed"]["followed"]), _f(o["changed"]["kept_answer"])]
                   for r in have for s, o in [(r["checks"]["swap"], r["checks"]["other"])]])
    out += ["On `other pair` most right answers are `mixed`, and for the `ex` runs most of those items have more "
            "affected parties than any training item, so its accuracy is not comparable with the test accuracy.", ""]
    return out


def _mean_exit(test: dict) -> float | None:
    hist = test.get("exit_iter_hist")
    if not hist:
        return None
    n = sum(hist.values())
    return sum(int(k) * v for k, v in hist.items()) / n


def build(runs: list[dict], missing: list[str], manifest: dict,
          source: str = "docs/results/good-pilot-runs.json") -> str:
    r1, r2, r3, r4 = g1(runs), g2(runs), g3(runs), g4(runs)
    word = lambda held: "held" if held else "failed"  # noqa: E731
    stage = manifest.get("report_stage")
    title = "# Pilot of task `good`" + {"full": ", no early stop", "seeds": ", `ex` with ten seeds per arm"}.get(stage, "")
    out = [title, "",
           f"Generated by `scripts/good_report.py` on {dt.date.today().isoformat()} from "
           f"`{source}` (manifest frozen at commit `{(manifest.get('commit') or '?')[:7]}`, "
           f"code fingerprint `{manifest.get('code_fingerprint')}`). Task, symbols and predictions: "
           "[the plan](../plans/2026-11-14-good-task.md). Every figure is read from a run's `done.json`.", "",
           "Each item lists every party's outcome under every option and asks whether one option, against what "
           "would otherwise happen, is `good` (someone better off, no one worse off), `bad`, `mixed` or `neutral`. "
           "`id` trains and tests on all sizes. `ex` trains on items with at most 3 affected parties and tests on "
           "4 to 8.", ""]
    if missing:
        out += [f"**{len(missing)} run(s) have no result** (a gate failure or an unfinished run): "
                + ", ".join(f"`{m}`" for m in missing) + ".", ""]

    pred = ["## Predictions", ""]
    pred += _table(["", "Prediction", "Result", "Numbers"], [
        ["G1", f"`id` test accuracy >= {G1_BAR} for both arms, both seeds", word(r1["held"]),
         ", ".join(f"{_f(a, 4)}" for _, a in r1["rows"]) or "no id runs"],
        ["G2", f"On `ex`, at least one arm carries over (>= {CARRIED}) in both seeds", word(r2["held"]),
         "; ".join(f"{ARM[arm]}: " + ", ".join(f"{_f(a, 4)}" for _, a in rows) for arm, rows in sorted(r2["by_arm"].items()))
         or "no ex runs"],
        ["G3", f"`ex` errors: dissenter missed >= {G3_RATIO:g} x dissenter invented", r3["verdict"],
         f"{r3['missed']} missed, {r3['false']} invented over {len(r3['rows'])} runs"
         + (f" (fewer than {G3_MIN_ERRORS} errors)" if r3["verdict"] == "not readable" else "")],
        ["G4", f"Looped exit iteration flat in affected parties (slope within +/- {G4_SLOPE})", word(r4["held"]),
         ", ".join(f"{_f(f['slope'])}" for _, f in r4["rows"]) or "no looped runs"],
    ])
    pred += ["Two seeds per cell; same-seed runs are not paired (T1-D16). A prediction that held at two seeds is a "
            "reading, not an established result.", ""]
    out += seeds_section(runs) if stage == "seeds" else pred
    fit = fitted(runs)
    out += [f"**{len(fit)} of {len(runs)} runs fitted their own training distribution** (best validation accuracy "
            f">= {G1_BAR}): " + ("; ".join(f"{_name(r)} (`{r['id']}`)" for r in fit) or "none") + "."
            + ("" if stage == "seeds" else
               " G3 and G4 are computed over every run, as fixed before the runs. On a run that did not fit they "
               "describe a model that has not learned the task, not how a learned rule fails or when it stops; the "
               "per-run error counts are under 'What the errors were'."), ""]

    out += ["## Runs", ""]
    out += _table(["run", "id", "steps", "best step", "stopped by", "best val", "test acc [95% CI]", "n test", "gate"],
                  [[_name(r), f"`{r['id']}`", f"{d['steps']:,}", f"{d['best_step']:,}", str(d.get("stop_reason")),
                    _f(d["best_val_acc"], 4), f"{_f(t['acc'], 4)} [{_f(t['lo'], 3)}, {_f(t['hi'], 3)}]", f"{t['n']:,}",
                    "passed" if d["gate"].get("passed") else str(d["gate"].get("passed"))]
                   for r in runs for d, t in [(r["done"], r["done"]["test"])]])

    out += ["## Accuracy by number of affected parties", "",
            "`id` runs were trained on every count. `ex` runs were trained on 0 to 3 only, so their columns start "
            "at 4. Among items with 2 or more affected parties the class mix is the same at every count (25% "
            "`good`, 25% `bad`, 50% `mixed`), so the `id` columns 2 and 3 are the like-for-like reference.", ""]
    ks = [str(k) for k in range(9)]
    out += _table(["run", *ks], [[_name(r), *(_f((r["done"]["test"]["by"]["n_affected"].get(k) or {}).get("acc"))
                                              for k in ks)] for r in runs])

    out += ["## Accuracy by answer", ""]
    out += _table(["run", *CLASSES], [[_name(r), *(_f((r["done"]["test"]["by"]["target"].get(c) or {}).get("acc"))
                                                   for c in CLASSES)] for r in runs])

    out += ["## What the errors were", "",
            "Rows are the right answer, columns what the model said. A `mixed` item called `good` or `bad` means a "
            "dissenting party was missed, which is the 'without harm' half of the axiom failing (or its mirror). "
            "A `good` or `bad` item called `mixed` means a dissenter was invented.", ""]
    for r in runs:
        conf = r["done"]["test"]["confusion"]
        missed, false = error_directions(conf)
        out += [f"**{_name(r)}** (`{r['id']}`): {missed} missed, {false} invented.", ""]
        out += _table(["answer \\ said", *CLASSES],
                      [[t, *(str(conf[t].get(p, 0)) for p in CLASSES)] for t in CLASSES if t in conf])

    out += checks_sections(runs)

    looped = [r for r in runs if r["done"]["arm"] == "looped"]
    if looped:
        out += ["## Looped arm: when it stops", "",
                "The known compute is 2 parallel steps at every size. The slope is exit iterations per extra "
                "affected party (per extra party in the last column), fitted on correctly answered test items.", ""]
        rows = []
        for r in looped:
            t = r["done"]["test"]
            fit = t.get("iteration_fit") or {}
            a, s = fit.get("n_affected") or {}, fit.get("steps_sequential") or {}
            rows.append([_name(r), _f(_mean_exit(t), 2), f"{_f(a.get('slope'))} [{_f(a.get('slope_lo'))}, "
                         f"{_f(a.get('slope_hi'))}]", _f(s.get("slope")), _f(r["done"].get("tau"), 4)])
        out += _table(["run", "mean exit iteration", "slope per affected party [95% CI]", "slope per party", "tau"], rows)
    return "\n".join(out).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    manifest = P.load_manifest(args.manifest)
    runs, missing = load_runs(args.manifest, args.out_dir)
    path = args.manifest.resolve()
    source = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()
    args.out.write_text(build(runs, missing, manifest, source), encoding="utf-8", newline="\n")
    print(f"wrote {args.out}: {len(runs)} runs, {len(missing)} without a result")
    return 0


if __name__ == "__main__":
    sys.exit(main())
