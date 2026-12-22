"""Tier 1 follow-up measurements behind docs/results/tier1-observations.md, written to docs/results/tier1-digs.md.

    .venv\\Scripts\\python scripts/tier1_digs.py            # ~10 min on CUDA (corpus reads dominate)

Everything is read from the pilot's run directories and the gate's corpora; nothing is typed by hand.

1. Training curves per pilot run: train loss at 1K / 5K / 10K steps and at the end, validation accuracy at 1K,
   its best and where, and whether the best step sits within 1K of ``max_steps`` (still improving at the cap).
2. The lr stage: best validation and test accuracy per (arm, budget, lr).
3. Input lengths (with ``<bos>``/``<sep>``) by split: how much of each extrapolation test lies beyond the longest
   training input, where the learned position table was never trained.
4. ``evaluate`` ``de`` accuracy by (input within the trained length, depth) for the fh 50K seed-0 runs.
5. Compose ``ex`` accuracy by (k, input within the trained length).
6. Compose ``id`` minimal pairs: share of pairs whose two members get different answers, and share split
   correctly, by k (members share token multisets on Z2, so a model that does not compute the chain cannot
   split them).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

import tier1_handread as H  # noqa: E402
from latent_logic.data.shortcut import eval_depth  # noqa: E402
from latent_logic.train import data as D  # noqa: E402

OUT = ROOT / "docs" / "results" / "tier1-digs.md"


def length(r: dict) -> int:
    return len(r["input"].split(" ")) + 2  # <bos> input <sep>


def f3(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def curves(R, runs) -> str:
    rows = []
    for r in runs:
        m = [json.loads(line) for line in open(r["dir"] / "metrics.jsonl", encoding="utf-8")]
        at = {x["step"]: x for x in m}
        best = max(m, key=lambda x: x["val_acc"])
        cap = r["cfg"]["max_steps"]
        rows.append([R.cell(r), f"`{r['id']}`"] + [f3(at[s]["train_loss"]) if s in at else "–" for s in (1000, 5000, 10000)]
                    + [f"{m[-1]['train_loss']:.4f}", f3(m[0]["val_acc"]), f3(best["val_acc"]), f"{best['step']:,}",
                       f"{m[-1]['step']:,}", "yes" if best["step"] >= cap - 1000 else "no"])
    return R.table(["cell", "run", "loss 1K", "loss 5K", "loss 10K", "loss end", "val 1K", "val best", "best step",
                    "last step", "best within 1K of cap"], rows, "llrrrrrrrrl")


def lr_stage(R) -> str:
    rows = []
    for p in sorted((ROOT / "runs").iterdir()):
        if not (p / "done.json").exists() or not (p / "config.yaml").exists():
            continue
        c = yaml.safe_load((p / "config.yaml").read_text(encoding="utf-8"))
        if c.get("name") != "tier1-lr":
            continue
        d = json.loads((p / "done.json").read_text(encoding="utf-8"))
        rows.append((c["arm"], R.BUDGETS[c["budget"]], c["budget"], c["lr"], d["best_val_acc"], d["test"]["acc"], p.name))
    rows.sort()
    return R.table(["arm", "budget", "lr", "best val acc", "test acc", "run"],
                   [[a, b, f"{lr:g}", f"{v:.4f}", f"{t:.4f}", f"`{rid}`"] for a, _, b, lr, v, t, rid in rows], "lllrrl")


def lengths() -> tuple[str, dict]:
    rows, train_max = [], {}
    tr, _, te, _ = D.load_records("evaluate", "fh", 0)
    _, _, de, _ = D.load_records("evaluate", "de", 0)
    m = max(length(r) for r in tr)
    train_max["evaluate"] = m
    rows.append(["evaluate fh → de", f"{len(tr):,}", m, f"{min(length(r) for r in de)}–{max(length(r) for r in de)}",
                 f"{sum(length(r) > m for r in de) / len(de):.3f}"])
    for rung in ("R0", "Z2"):
        tr, _, te, _ = D.load_records("compose", "ex", 0, rung=rung)
        m = max(length(r) for r in tr)
        train_max[rung] = m
        rows.append([f"compose {rung} ex (train k ≤ 4 → test k 5–8)", f"{len(tr):,}", m,
                     f"{min(length(r) for r in te)}–{max(length(r) for r in te)}",
                     f"{sum(length(r) > m for r in te) / len(te):.3f}"])
    import tier1_report as R
    return R.table(["split", "train n", "longest train input", "test input range", "share of test beyond it"], rows,
                   "lrrrr"), train_max


def de_by_length(R, runs, m: int, device: str) -> str:
    _, _, de, _ = D.load_records("evaluate", "de", 0)
    rows = []
    for r in runs:
        c = r["cfg"]
        if (c["task"], c["split"], c["budget"], c["seed"]) != ("evaluate", "fh", "50K", 0):
            continue
        preds = H.predict(r, de, device)
        b = collections.defaultdict(lambda: [0, 0])
        for x, (p, _) in zip(de, preds):
            key = ("≤ " if length(x) <= m else "> ") + str(m), eval_depth(x)
            b[key][0] += p == x["target"]
            b[key][1] += 1
        for (w, dpt), (k, n) in sorted(b.items()):
            rows.append([R.cell(r), f"`{r['id']}`", w, dpt, f"{n:,}", f"{k / n:.3f}"])
    return R.table(["run", "id", "input length", "depth", "n", "acc"], rows, "llllrr")


def ex_by_length(R, runs, train_max: dict, device: str) -> str:
    rows = []
    for rung in ("R0", "Z2"):
        _, _, te, _ = D.load_records("compose", "ex", 0, rung=rung)
        m = train_max[rung]
        for r in runs:
            c = r["cfg"]
            if c["task"] != "compose" or c["split"] != "ex" or c["rung"] != rung:
                continue
            preds = H.predict(r, te, device)
            b = collections.defaultdict(lambda: [0, 0])
            for x, (p, _) in zip(te, preds):
                b[(x["meta"]["k"], length(x) <= m)][0] += p == x["target"]
                b[(x["meta"]["k"], length(x) <= m)][1] += 1
            for k in sorted({k for k, _ in b}):
                cells = []
                for inside in (True, False):
                    a, n = b.get((k, inside), (0, 0))
                    cells.append(f"{a / n:.3f} (n = {n:,})" if n else "n = 0")
                rows.append([R.cell(r), f"`{r['id']}`", m, k] + cells)
    return R.table(["run", "id", "longest train input", "k", f"acc, input ≤ longest train", "acc, input longer"], rows,
                   "llrrrr")


def pair_splits(R, runs, device: str, split: str = "id") -> str:
    rows = []

    def key(c: dict) -> tuple:  # a run's test side: its corpus (None = the task's own), rung and split seed
        return c.get("corpus") or "compose", c.get("rung"), c["seed"]

    compose = [r for r in runs if (r["cfg"]["task"], r["cfg"]["split"]) == ("compose", split)]
    for corpus, rung, seed in sorted({key(r["cfg"]) for r in compose}, key=lambda t: (t[0], t[1], t[2])):
        _, _, te, _ = D.load_records("compose", split, seed, rung=rung, corpus=corpus)
        for r in (r for r in compose if key(r["cfg"]) == (corpus, rung, seed)):
            c = r["cfg"]
            preds = H.predict(r, te, device)
            pairs = collections.defaultdict(list)
            for x, (p, _) in zip(te, preds):
                pairs[x["meta"]["pair_id"]].append((x["meta"]["k"], p, x["target"]))
            by_k = collections.defaultdict(lambda: [0, 0, 0])
            for v in pairs.values():
                if len(v) != 2:
                    continue
                differ = v[0][1] != v[1][1]
                by_k[v[0][0]][0] += differ
                by_k[v[0][0]][1] += differ and all(p == t for _, p, t in v)
                by_k[v[0][0]][2] += 1
            rows.append([rung, c["arm"], f"s{seed}", f"`{r['id']}`"]
                        + [f"{by_k[k][0] / by_k[k][2]:.2f} ({by_k[k][1] / by_k[k][2]:.2f})" if k in by_k else "–"
                           for k in range(1, 9)])
    return R.table(["rung", "arm", "seed", "run"] + [f"k={k}" for k in range(1, 9)], rows, "llll" + "r" * 8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    R = H._report_module()
    runs = R.load_runs(R.pilot_run_dirs(ROOT / "runs")[0])
    len_table, train_max = lengths()
    parts = [
        "# Tier 1 follow-up measurements\n\nGenerated by `scripts/tier1_digs.py` from the 28 pilot run directories and "
        "the gate's corpora (split seed 0 unless a seed is named). Cited by "
        "[tier1-observations.md](tier1-observations.md). Pilot readings at 2 seeds (1 on compose `ex`).\n",
        "## 1. Training curves\n\nTrain loss is the mean over the last 1K steps (cross-entropy over two answers; 0.693 is "
        "chance). Validation is in-distribution (`ex`: k ≤ 4). Early stopping uses patience 11K on validation accuracy; "
        "max_steps 44,000.\n\n" + curves(R, runs) + "\n",
        "## 2. Learning-rate stage\n\n`evaluate` fh seed 0, 44K steps; the pick is the best validation accuracy, ties to "
        "the smaller lr, and EXP-2 runs at its arm's 107K pick.\n\n" + lr_stage(R) + "\n",
        "## 3. Input lengths against the trained positions\n\nLengths count `<bos>` and `<sep>`. Position-table entries "
        "past the longest training input get no gradient except weight decay.\n\n" + len_table + "\n",
        "## 4. `de` accuracy by input length and depth\n\n`evaluate` fh 50K seed 0, both arms, on the `de` test side "
        "(split seed 0).\n\n" + de_by_length(R, runs, train_max["evaluate"], args.device) + "\n",
        "## 5. Compose `ex` accuracy by k and input length\n\n" + ex_by_length(R, runs, train_max, args.device) + "\n",
        "## 6. Compose `id` minimal pairs\n\nShare of pairs whose two members get different answers, with the share split "
        "correctly in brackets, by k. A pair split at random is correct half the time.\n\n"
        + pair_splits(R, runs, args.device) + "\n",
    ]
    args.out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
