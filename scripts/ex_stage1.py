"""Where stage 1 stops on the padded corpus (docs/plans/2026-11-01-ex-stage-shift.md, reading of the Z2 EX runs).

    .venv\\Scripts\\python scripts/ex_stage1.py

For the Z2 EX runs on ``compose_shift`` and, for comparison, the ID curriculum runs that passed stage 1: accuracy at the
exit on k = 1 items the run did not train on (validation for ``ex``, test for ``id``), by order and, for shuffled
items, by distractor count; and accuracy on training items at k = 1. No training and no ``done.json`` field, so no run
id changes. Writes ``docs/results/z2-stage1-breakdown.md``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from exit_by_k import MANIFEST, _report  # noqa: E402
from latent_logic.models.halting import kl_exit  # noqa: E402
from latent_logic.train import data as D  # noqa: E402
from latent_logic.train.loop import load_run, probs_by_iter  # noqa: E402

OUT = ROOT / "docs" / "results" / "z2-stage1-breakdown.md"
EX_MANIFEST = ROOT / "docs" / "results" / "z2-ex-shift-runs.json"
BUCKETS = ("1", "2", "3", "4–6", "7–10", "11+")


def bucket(n: int) -> str:
    return str(n) if n <= 3 else "4–6" if n <= 6 else "7–10" if n <= 10 else "11+"


def breakdown(items: list[dict], right: list[bool]) -> dict:
    """``acc``, accuracy by ``order``, and (n, accuracy) by distractor bucket on the shuffled items."""
    orders, shuffled = defaultdict(list), defaultdict(list)
    for r, y in zip(items, right):
        orders[r["meta"]["order"]].append(y)
        if r["meta"]["order"] == "shuffled":
            shuffled[bucket(r["meta"]["n_distractors"])].append(y)
    return {"acc": sum(right) / len(right), "order": {o: sum(v) / len(v) for o, v in orders.items()},
            "shuffled": {b: (len(shuffled[b]), sum(shuffled[b]) / len(shuffled[b])) for b in BUCKETS if shuffled[b]}}


def score(model, vocab, records: list[dict], tau: float | None, device: str) -> list[bool]:
    enc = D.encode_records(records, vocab, model.cfg.max_len)
    with torch.no_grad():
        probs = probs_by_iter(model, enc, torch.tensor(vocab.answer_ids), device)
    _, final, _ = kl_exit(probs, 0.0 if tau is None else tau)
    return (final.argmax(-1) == torch.tensor([vocab.label(r) for r in records])).tolist()


def render(results: list[tuple[str, dict, dict]]) -> str:
    head = (["run", "train k = 1", "train sorted", "train shuffled", "unseen k = 1", "sorted", "shuffled"]
            + [f"{b} (n)" for b in BUCKETS])
    lines = ["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
    for label, res, tr in results:
        cells = [f"{res['shuffled'][b][1]:.3f} ({res['shuffled'][b][0]})" if b in res["shuffled"] else "–"
                 for b in BUCKETS]
        lines.append("| " + " | ".join([label, f"{tr['acc']:.3f}", f"{tr['order']['sorted']:.3f}",
                                        f"{tr['order']['shuffled']:.3f}", f"{res['acc']:.3f}",
                                        f"{res['order']['sorted']:.3f}", f"{res['order']['shuffled']:.3f}"]
                                       + cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--manifest", type=Path, default=None, help="every Z2 run of this manifest, instead of the default")
    args = ap.parse_args(argv)
    R = _report()
    runs = (R.load_runs(R.manifest_run_dirs(args.manifest, ROOT / "runs")[0]) if args.manifest else
            R.load_runs(R.manifest_run_dirs(EX_MANIFEST, ROOT / "runs")[0])
            + R.load_runs(R.manifest_run_dirs(MANIFEST, ROOT / "runs")[0]))
    results = []
    for run in runs:
        c = run["cfg"]
        if c["rung"] != "Z2" or not (args.manifest or c["split"] == "ex" or run["done"]["curriculum"]["k_reached"] >= 1):
            continue
        seed = c["seed"] if c.get("split_seed") is None else c["split_seed"]
        train, val, test, _ = D.load_records(c["task"], c["split"], seed, rung=c["rung"], corpus=c["corpus"])
        _, vocab, model = load_run(run["dir"], args.device)
        unseen = [r for r in (val if c["split"] == "ex" else test) if r["meta"]["k"] == 1]
        seen = [r for r in train if r["meta"]["k"] == 1]  # all of them: the split lists sorted items first
        tau = run["done"].get("tau")
        right = score(model, vocab, unseen, tau, args.device)
        train_right = score(model, vocab, seen, tau, args.device)
        results.append((f"{c['split']} {c['corpus']} {c['arm']} s{c['seed']} `{run['id']}`", breakdown(unseen, right),
                        breakdown(seen, train_right)))
        print(results[-1][0], f"{results[-1][1]['acc']:.3f}", flush=True)
    text = (f"# Stage 1 breakdown\n\nGenerated by `scripts/ex_stage1.py` on {dt.date.today().isoformat()}. "
            "Accuracy at the exit at k = 1: on every training item, and on unseen items (validation for `ex`, test for "
            "`id`), by order and, for shuffled items, by distractor count (n in brackets). In sorted order the chain "
            "link comes before the distractors of its stage.\n\n" + render(results))
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
