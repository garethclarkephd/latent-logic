"""Tier 1 end-to-end check (plan, "End-to-end check" item 2): test predictions to read by hand.

    .venv\\Scripts\\python scripts/tier1_handread.py            # writes runs/_pilot/handread.md

Prints, as Markdown:

* 20 test predictions of the best arm 2 ``evaluate`` model (highest test accuracy among the pilot's looped
  ``evaluate`` runs): 10 drawn at random and 10 drawn from its errors (seed 0), each with formula, assignment,
  label, prediction, exit iteration (under the run's tuned tau), ``depth_parallel`` and ``eval_depth``;
  then every depth-0 test item of that run (the stratum the report shows below chance on every model).
* 10 compose Z2 ``id`` test items at k 6-8 (seed 0, drawn at random), scored by the arm 1 and arm 2 seed-0
  runs (same split, so the same items), with the pair partner's label and ``broken_at``.

The reading itself goes into the Tier 1 ledger by hand.
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from latent_logic.data.shortcut import eval_depth  # noqa: E402
from latent_logic.models.halting import kl_exit  # noqa: E402
from latent_logic.train import data as D  # noqa: E402
from latent_logic.train.loop import load_run, probs_by_iter  # noqa: E402

OUT = ROOT / "runs" / "_pilot" / "handread.md"


def _report_module():
    spec = importlib.util.spec_from_file_location("tier1_report", ROOT / "scripts" / "tier1_report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tier1_report"] = mod
    spec.loader.exec_module(mod)
    return mod


def predict(run: dict, records: list[dict], device: str) -> list[tuple[str, int]]:
    """``(prediction, exit iteration)`` per record, as the run's own test scoring does it."""
    _, vocab, model = load_run(run["dir"], device)
    enc = D.encode_records(records, vocab, model.cfg.max_len)
    probs = probs_by_iter(model, enc, torch.tensor(vocab.answer_ids), device)
    if run["cfg"]["arm"] == "looped":
        exit_iter, final, _ = kl_exit(probs, run["done"]["tau"])
    else:
        exit_iter, final = torch.ones(len(records), dtype=torch.long), probs[-1]
    return [(vocab.answers[p], int(t)) for p, t in zip(final.argmax(-1).tolist(), exit_iter.tolist())]


def split_input(r: dict) -> tuple[str, str]:
    left, _, right = r["input"].partition(" ; ")
    return left, right


def md_table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
                     + ["| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |" for row in rows])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    R = _report_module()
    runs = R.load_runs(R.pilot_run_dirs(ROOT / "runs")[0])
    out = ["# Tier 1 hand-read (raw)", ""]

    looped_ev = [r for r in runs if r["cfg"]["task"] == "evaluate" and r["cfg"]["arm"] == "looped"]
    best = max(looped_ev, key=lambda r: r["done"]["test"]["acc"])
    c = best["cfg"]
    _, _, test, _ = D.load_records("evaluate", c["split"], c["seed"])
    preds = predict(best, test, args.device)
    wrong = [i for i, (p, _) in enumerate(preds) if p != test[i]["target"]]
    rng = random.Random(0)
    pick = sorted(rng.sample(range(len(test)), 10)) + sorted(rng.sample(wrong, min(10, len(wrong))))

    def row(i, tag):
        r, (p, t) = test[i], preds[i]
        f, asg = split_input(r)
        return [tag, f, asg, r["target"], p, t, r["meta"]["depth_parallel"], eval_depth(r)]

    head = ["draw", "formula", "assignment", "label", "pred", "exit", "depth_parallel", "eval_depth"]
    out += [f"## Best arm 2 `evaluate` model: {R.cell(best)} `{best['id']}` (test acc {best['done']['test']['acc']:.4f}, "
            f"tau {best['done']['tau']}, {len(wrong):,} errors of {len(test):,})", "",
            md_table(head, [row(i, "random") for i in pick[:10]] + [row(i, "error") for i in pick[10:]]), ""]
    d0 = [i for i, r in enumerate(test) if eval_depth(r) == 0]
    out += [f"### Every depth-0 test item ({len(d0)})", "", md_table(head, [row(i, "depth 0") for i in d0]), ""]

    z2 = {r["cfg"]["arm"]: r for r in runs if r["cfg"]["task"] == "compose" and r["cfg"].get("rung") == "Z2"
          and r["cfg"]["split"] == "id" and r["cfg"]["seed"] == 0}
    _, _, ctest, _ = D.load_records("compose", "id", 0, rung="Z2")
    by_pair: dict = {}
    for r in ctest:
        by_pair.setdefault(r["meta"]["pair_id"], []).append(r)
    cand = [i for i, r in enumerate(ctest) if 6 <= r["meta"]["k"] <= 8]
    cpick = sorted(random.Random(0).sample(cand, 10))
    sub = [ctest[i] for i in cpick]
    cp = {arm: predict(run, sub, args.device) for arm, run in sorted(z2.items())}
    crows = []
    for j, r in enumerate(sub):
        partner = [x for x in by_pair[r["meta"]["pair_id"]] if x["id"] != r["id"]]
        crows.append([r["meta"]["k"], r["input"], r["target"], cp["fixed"][j][0], cp["looped"][j][0],
                      cp["looped"][j][1], r["meta"].get("broken_at", "–"),
                      partner[0]["target"] if partner else "–"])
    out += [f"## Compose Z2 `id`, k 6-8, seed 0: fixed `{z2['fixed']['id']}` and looped `{z2['looped']['id']}`", "",
            md_table(["k", "input", "label", "fixed", "looped", "looped exit", "broken_at", "partner label"], crows), ""]

    args.out.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
