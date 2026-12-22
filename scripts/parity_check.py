"""Does position parity carry a Z2 cue? (docs/plans/2026-11-01-parity-cue.md, T1-D14)

    .venv\\Scripts\\python scripts/parity_check.py
    .venv\\Scripts\\python scripts/parity_check.py --no-baselines                 # the checkpoint intervention only

Three parts, each without training: (1) on sorted Z2 items, the parity of the ``¬`` count in a link's first-listed
implication against ``meta.flips``; (2) two position-aware logistic regressions, which the gate's order-free and
position-blind baselines cannot stand in for; (3) the ID runs that reached stage 8, scored with every token at position
i (baseline), i + n_i (parity removed) and i + 2 n_i (parity kept), where n_i counts the ``¬`` before token i. Replaces
``model.embed`` on the loaded instance and edits nothing under ``data/``, ``models/``, ``train/`` or ``eval/``, so no
run id or corpus fingerprint changes. Writes ``docs/results/z2-parity-check.md``.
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
from latent_logic.data.shortcut import _fit_lr_baseline, tokens  # noqa: E402
from latent_logic.logic.composition import CHAIN_LETTER  # noqa: E402
from latent_logic.models.halting import kl_exit  # noqa: E402
from latent_logic.train import data as D  # noqa: E402
from latent_logic.train.loop import EVAL_BS, answer_probs, load_run  # noqa: E402

OUT = ROOT / "docs" / "results" / "z2-parity-check.md"
NEG = "¬"
CORPUS = "compose_x5"
SPLIT_SEEDS = (0, 1)
MAX_TRAIN = 20000
BAR = 0.55  # the gate's bar at majority 0.5
KS = (1, 2, 3, 4)
CONDITIONS = {"baseline": 0, "R": 1, "K": 2}  # the factor on n_i
STAGE_REACHED = 8
NOT_READABLE, CUE, NO_CUE, PARTIAL = "not readable", "cue used", "no cue", "partial"


def link_flips(record: dict) -> list[int]:
    """Per link of a sorted item, the parity of the ``¬`` count in its first-listed implication."""
    toks = tokens(record)
    clauses, cur = [], []
    for t in toks[: toks.index("⊢")]:
        if t == ",":
            clauses.append(cur)
            cur = []
        else:
            cur.append(t)
    clauses.append(cur)
    chain = [c for c in clauses if CHAIN_LETTER in c and "→" in c]
    return [chain[i].count(NEG) % 2 for i in range(0, len(chain), 2)]


def features_parity_bigram(r: dict) -> dict[str, float]:
    toks = tokens(r)
    f: dict[str, float] = {}
    for i, (a, b) in enumerate(zip(toks, toks[1:])):
        key = f"pb={a}\x1f{b}\x1f{i % 2}"
        f[key] = f.get(key, 0.0) + 1.0
    return f


def features_abspos_token(r: dict) -> dict[str, float]:
    return {f"pt={t}\x1f{i}": 1.0 for i, t in enumerate(tokens(r))}


def baseline_rows(train: list[dict], test: list[dict], featurise, seed: int) -> dict:
    """Per (k, order): (n, best of acc and 1 - acc)."""
    predict = _fit_lr_baseline(featurise, train, seed, MAX_TRAIN)
    groups = defaultdict(list)
    for r in test:
        groups[(r["meta"]["k"], r["meta"]["order"])].append(predict(r) == r["target"])
    return {key: (len(v), max(sum(v) / len(v), 1 - sum(v) / len(v))) for key, v in sorted(groups.items())}


def baseline_reading(by_seed: list[dict]) -> str:
    """Decision 2: above the bar on any row, in every split seed."""
    keys = set.intersection(*(set(rows) for rows in by_seed))
    return "visible" if any(all(rows[key][1] > BAR for rows in by_seed) for key in keys) else "not visible"


def positions(ids: torch.Tensor, neg_id: int, factor: int) -> torch.Tensor:
    """[B, L] positions: i + factor * (number of ``¬`` before token i)."""
    before = torch.cumsum(ids == neg_id, dim=1) - (ids == neg_id).long()
    return torch.arange(ids.shape[1], device=ids.device)[None] + factor * before


def cell_reading(r: float, k: float) -> str:
    """Decision 4 for one run and k: accuracy under parity removed and parity kept."""
    if k <= 0.60:
        return NOT_READABLE
    if k - r >= 0.15 and r <= 0.65:
        return CUE
    if k - r <= 0.05:
        return NO_CUE
    return PARTIAL


def overall(readings: list[str]) -> str:
    return readings[0] if readings and len(set(readings)) == 1 else PARTIAL


@torch.no_grad()
def right_under(model, enc: D.Encoded, answer_ids: torch.Tensor, labels: torch.Tensor, tau: float | None) -> torch.Tensor:
    chunks = []
    for batch in D.iter_batches(enc, answer_ids, EVAL_BS):
        batch = batch.to(next(model.parameters()).device)
        out = model(batch.ids, batch.pad_mask, batch.sep)
        logits = out.iter_logits if out.iter_logits is not None else out.logits[None]
        chunks.append(answer_probs(logits, batch.answer_ids).cpu())
    _, final, _ = kl_exit(torch.cat(chunks, dim=1), 0.0 if tau is None else tau)
    return final.argmax(-1) == labels


def score_run(run: dict, device: str) -> dict:
    c = run["cfg"]
    seed = c["seed"] if c.get("split_seed") is None else c["split_seed"]
    _, _, test, _ = D.load_records(c["task"], c["split"], seed, rung=c["rung"], corpus=c["corpus"])
    cfg, vocab, model = load_run(run["dir"], device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg.tf32  # as train() scored it
    answer_ids = torch.tensor(vocab.answer_ids)
    neg_id, max_len = vocab.index[NEG], model.cfg.max_len
    rows = {}
    for k in KS:
        items = [r for r in test if r["meta"]["k"] == k]
        row = {"acc": {}, "n": {}, "base": {}}
        right0 = None
        for name, factor in CONDITIONS.items():
            def embed(ids, pos_offset=None, factor=factor):
                return model.tok(ids) + model.pos(positions(ids, neg_id, factor).clamp_max(max_len - 1))
            model.embed = embed
            keep = [i for i, r in enumerate(items)
                    if len(vocab.encode(r)[0]) + factor * tokens(r).count(NEG) <= max_len]
            enc = D.encode_records([items[i] for i in keep], vocab, max_len)
            labels = torch.tensor([vocab.label(items[i]) for i in keep])
            right = right_under(model, enc, answer_ids, labels, run["done"].get("tau"))
            if right0 is None:
                right0 = right
            row["acc"][name], row["n"][name] = right.float().mean().item(), len(keep)
            row["base"][name] = right0[keep].float().mean().item()
        row["reading"] = cell_reading(row["acc"]["R"], row["acc"]["K"])
        rows[k] = row
    return rows


def render_interventions(results: list[tuple[str, dict]]) -> str:
    lines = ["| run | k | n | baseline | R (parity removed) | K (parity kept) | K − R | reading |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    cells = []
    for label, rows in results:
        for k, row in rows.items():
            a = row["acc"]
            cells.append(row["reading"])
            lines.append(f"| {label} | {k} | {row['n']['K']:,} | {a['baseline']:.3f} | {a['R']:.3f} | {a['K']:.3f} | "
                         f"{a['K'] - a['R']:+.3f} | {row['reading']} |")
    counts = ", ".join(f"{cells.count(x)} {x}" for x in (CUE, NO_CUE, PARTIAL, NOT_READABLE) if cells.count(x))
    return (f"**Reading: {overall(cells)}**, over {len(cells)} cells ({counts}).\n\n"
            "Every token at i + factor · n_i, n_i the `¬` before it: factor 0 baseline, 1 parity removed (R), 2 parity "
            "kept (K). Pre-registered per cell: **not readable** K ≤ 0.60; **cue used** K − R ≥ 0.15 and R ≤ 0.65; "
            "**no cue** K − R ≤ 0.05; **partial** otherwise.\n\n" + "\n".join(lines) + "\n")


def render_baselines(tables: dict[str, list[dict]]) -> str:
    parts = []
    for name, by_seed in tables.items():
        keys = sorted(set().union(*by_seed), key=str)
        lines = ["| k | order | " + " | ".join(f"split seed {s}" for s in SPLIT_SEEDS) + " |",
                 "| ---: | --- |" + " ---: |" * len(by_seed)]
        for key in keys:
            lines.append(f"| {key[0]} | {key[1]} | " + " | ".join(f"{rows[key][1]:.3f}" for rows in by_seed) + " |")
        parts.append(f"### `{name}`: {baseline_reading(by_seed)}\n\n" + "\n".join(lines) + "\n")
    return (f"Best of accuracy and its mirror, per (k, order). **Visible:** above {BAR} on any row in both split seeds."
            "\n\n" + "\n".join(parts))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-baselines", action="store_true")
    args = ap.parse_args(argv)
    splits = [D.load_records("compose", "id", s, rung="Z2", corpus=CORPUS) for s in SPLIT_SEEDS]

    sorted_items = [r for train, _, test, _ in splits[:1] for r in train + test if r["meta"]["order"] == "sorted"]
    links = bad = 0
    for r in sorted_items:
        got = link_flips(r)
        links += len(got)
        bad += sum(a != b for a, b in zip(got, r["meta"]["flips"])) + abs(len(got) - len(r["meta"]["flips"]))
    print(f"generator fact: {bad} of {links:,} links disagree", flush=True)
    if bad:
        raise SystemExit("decision 1: the premise does not hold; stopping")

    tables = {}
    if not args.no_baselines:
        for name, feat in (("parity_bigram", features_parity_bigram), ("abspos_token", features_abspos_token)):
            tables[name] = [baseline_rows(train, test, feat, s) for s, (train, _, test, _) in zip(SPLIT_SEEDS, splits)]
            print(f"{name}: {baseline_reading(tables[name])}", flush=True)

    R = _report()
    results = []
    for run in R.load_runs(R.manifest_run_dirs(MANIFEST, ROOT / "runs")[0]):
        if run["done"]["curriculum"]["k_reached"] < STAGE_REACHED:
            continue
        rows = score_run(run, args.device)
        for k, row in rows.items():
            stored = run["done"]["test"]["by"]["k"][str(k)]["acc"]
            if abs(row["acc"]["baseline"] - stored) > 1e-6:
                raise SystemExit(f"{run['id']} k={k}: baseline {row['acc']['baseline']:.6f} != done.json {stored:.6f}")
        c = run["cfg"]
        results.append((f"{c['arm']} s{c['seed']} `{run['id']}`", rows))
        print(run["id"], {k: (round(row["acc"]["R"], 3), round(row["acc"]["K"], 3)) for k, row in rows.items()}, flush=True)

    text = (f"# Position parity and Z2\n\nGenerated by `scripts/parity_check.py` on {dt.date.today().isoformat()}. Plan: "
            "[2026-11-01-parity-cue.md](../plans/2026-11-01-parity-cue.md).\n\n"
            f"## Generator fact\n\nOn {len(sorted_items):,} sorted Z2 items (`{CORPUS}`, split seed {SPLIT_SEEDS[0]}), the "
            f"`¬` parity of a link's first-listed implication equals its flip on {links - bad:,} of {links:,} links.\n\n"
            "## Checkpoints\n\n" + render_interventions(results) + "\n")
    if tables:
        text += "## Position-aware baselines\n\n" + render_baselines(tables)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
