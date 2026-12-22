"""Layout test on the finished ID checkpoints (docs/plans/2026-11-01-ex-stage-shift.md decision 10, task 6).

    .venv\\Scripts\\python scripts/layout_check.py
    .venv\\Scripts\\python scripts/layout_check.py --device cpu --limit 200 --output <scratch file>  # a quick look
    .venv\\Scripts\\python scripts/layout_check.py --offsets 0 1 2 3 4 5 6 7 9 11 13 --output docs/results/z2-layout-parity.md

For every Z2 ID curriculum run in the manifest: its own ``id`` test items at k = 1..4, scored with every position
shifted by d = 0, 1, 2, 4, 8, 16, 32 through ``pos_offset`` (accuracy at the exit under the run's tau, as its own test
scoring does). Only items that still fit in the position table are scored, and each d is compared with d = 0 on the
same items. No training and no ``done.json`` field, so no run id changes. Without ``--limit``, d = 0 must reproduce
the accuracy per k in ``done.json`` to within one item (``agrees``), and any difference is stated in the report. Writes ``docs/results/z2-layout-check.md``.

A collapse shows dependence on absolute position. It does not say which feature the model reads there.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from exit_by_k import MANIFEST, _report  # noqa: E402
from latent_logic.models.halting import kl_exit  # noqa: E402
from latent_logic.train import data as D  # noqa: E402
from latent_logic.train.loop import EVAL_BS, answer_probs, load_run  # noqa: E402

OUT = ROOT / "docs" / "results" / "z2-layout-check.md"
PARITY_OFFSETS, PARITY_BAR = (1, 3, 5), 0.45
OFFSETS = (0, 1, 2, 4, 8, 16, 32)
KS = (1, 2, 3, 4)
WITHIN = 0.02  # "within 0.02 of d = 0"
COLLAPSED = 0.60  # "at or below 0.60 at d = 32"
LAYOUT, NOT_LAYOUT, PARTIAL = "layout-dependent", "not layout-dependent", "partial"
NO_CELL = "no readable cell"


def reading(acc: dict[int, float], base: dict[int, float]) -> str:
    """Decision 10 for one run and k: ``acc[d]``, and ``base[d]``, accuracy at d = 0 on the items that fit at d."""
    near = {d: abs(acc[d] - base[d]) <= WITHIN + 1e-9 for d in acc}
    if all(near.values()):
        return NOT_LAYOUT
    if not any(near[d] for d in acc if d >= 4) and 32 in acc and acc[32] <= COLLAPSED:
        return LAYOUT
    return PARTIAL


def overall(readings: list[str]) -> str:
    """One reading when every readable cell agrees, otherwise ``PARTIAL``, reported as measured; ``NO_CELL`` when no
    run passed a stage, so nothing can be read (T1-D17)."""
    if not readings:
        return NO_CELL
    return readings[0] if len(set(readings)) == 1 else PARTIAL


@torch.no_grad()
def right_at_offset(model, enc: D.Encoded, answer_ids: torch.Tensor, labels: torch.Tensor, tau: float | None, d: int,
                    device) -> torch.Tensor:
    """Per item, is the answer at the exit right with every position shifted by ``d``. ``probs_by_iter`` with a
    ``pos_offset``; ``train/loop.py`` is left alone so that no run id moves."""
    chunks = []
    for batch in D.iter_batches(enc, answer_ids, EVAL_BS):
        batch = batch.to(device)
        offset = torch.full((batch.ids.shape[0],), d, dtype=torch.long, device=device)
        out = model(batch.ids, batch.pad_mask, batch.sep, pos_offset=offset)
        logits = out.iter_logits if out.iter_logits is not None else out.logits[None]
        chunks.append(answer_probs(logits, batch.answer_ids).cpu())
    probs = torch.cat(chunks, dim=1)
    _, final, _ = kl_exit(probs, 0.0 if tau is None else tau)
    return final.argmax(-1) == labels


def agrees(acc: float, stored: float, n: int) -> bool:
    """d = 0 against ``done.json``. Batches here hold one k and pad differently from the run's own scoring, so a near
    tie can flip (T1-D16: one item at 0.5002 there, 0.4993 here). More than one item is an error."""
    return abs(acc - stored) * n <= 1 + 1e-3  # acc is a float32 mean


def score_run(run: dict, device: str, limit: int | None = None) -> dict:
    """Per k: ``n`` {d: items}, ``acc`` {d: accuracy}, ``base`` {d: accuracy at d = 0 on those items}, and ``reach``
    {d: longest shifted item}. ``trained_len``: the longest input in the stages the run trained on."""
    c = run["cfg"]
    seed = c["seed"] if c.get("split_seed") is None else c["split_seed"]
    train, _, test, _ = D.load_records(c["task"], c["split"], seed, rung=c.get("rung"), corpus=c.get("corpus"))
    cfg, vocab, model = load_run(run["dir"], device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg.tf32  # as train() scored it
    answer_ids = torch.tensor(vocab.answer_ids)
    cur = run["done"]["curriculum"]
    trained_len = max(len(vocab.encode(r)[0]) for r in train if r["meta"]["k"] <= cur["final_stage"])
    rows = {}
    for k in KS:
        items = [r for r in test if r["meta"]["k"] == k][:limit]
        lengths = [len(vocab.encode(r)[0]) for r in items]
        labels = torch.tensor([vocab.label(r) for r in items])
        right = {}
        n, acc, base, reach = {}, {}, {}, {}
        for d in OFFSETS:
            keep = [i for i, length in enumerate(lengths) if length + d <= model.cfg.max_len]
            if not keep:
                continue
            enc = D.encode_records([items[i] for i in keep], vocab, model.cfg.max_len)
            right[d] = right_at_offset(model, enc, answer_ids, labels[keep], run["done"].get("tau"), d, device)
            if d == 0:
                right0 = right[0]
            n[d] = len(keep)
            acc[d] = right[d].float().mean().item()
            base[d] = right0[keep].float().mean().item()
            reach[d] = max(lengths[i] for i in keep) + d
        rows[k] = {"n": n, "acc": acc, "base": base, "reach": reach, "passed": k <= cur["k_reached"],
                   "reading": reading(acc, base)}
    return {"trained_len": trained_len, "max_len": model.cfg.max_len, "rows": rows}


def readable(res: dict, k: int) -> bool:
    """The run passed stage k, and every shifted item of that k stays on positions the run trained."""
    row = res["rows"][k]
    return row["passed"] and all(r <= res["trained_len"] for r in row["reach"].values())


def parity_reading(results: list[tuple[str, dict]]) -> dict:
    """T1-D15 decision 6 (iii), over the readable cells at d = 1, 3, 5. The bar is 0.45."""
    accs = [row["acc"][d] for _, res in results for row in res["rows"].values() for d in PARITY_OFFSETS
            if row["passed"] and d in row["acc"] and row["reach"][d] <= res["trained_len"]]
    if not accs:
        return {"reading": "no readable cell", "n": 0, "lo": None, "hi": None}
    reading_ = "gone" if min(accs) >= PARITY_BAR else "persists" if max(accs) < PARITY_BAR else "partial"
    return {"reading": reading_, "n": len(accs), "lo": min(accs), "hi": max(accs)}


def render(results: list[tuple[str, dict]]) -> str:
    parts, cells = [], []
    for label, res in results:
        head = ["k", "n", "stage passed"] + [f"d={d}" for d in OFFSETS] + ["reading"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---:|" * len(head)]
        for k, row in res["rows"].items():
            ok = readable(res, k)
            if ok:
                cells.append(row["reading"])
            accs = [(f"{row['acc'][d]:.3f}" + ("†" if row["reach"][d] > res["trained_len"] else ""))
                    if d in row["acc"] else "–" for d in OFFSETS]
            lines.append("| " + " | ".join([str(k), f"{row['n'][0]:,}", "yes" if row["passed"] else "no"] + accs
                                           + [row["reading"] if ok else "not read"]) + " |")
        parts.append(f"### {label}\n\nLongest input in the stages it trained on: {res['trained_len']} tokens; position "
                     f"table: {res['max_len']}.\n\n" + "\n".join(lines) + "\n")
    if 32 not in OFFSETS:  # the pre-registered reading needs d = 32
        par = parity_reading(results) if set(PARITY_OFFSETS) <= set(OFFSETS) else None
        line = (f"**Parity reading (T1-D15 decision 6 (iii)): {par['reading']}**, over {par['n']} readable cells at "
                f"d = 1, 3, 5" + (f" ({par['lo']:.3f}–{par['hi']:.3f}; gone means all ≥ {PARITY_BAR}, persists all "
                                  f"below it).\n\n" if par["n"] else ".\n\n")) if par else ""
        return (line + "Diagnostic offsets: not a reading of T1-D13 decision 10, which uses the default `--offsets`.\n\n"
                + "\n".join(parts).replace(PARTIAL, "–"))
    summary = overall(cells)
    counts = ", ".join(f"{cells.count(x)} {x}" for x in (LAYOUT, NOT_LAYOUT, PARTIAL) if cells.count(x))
    return (f"**Reading: {summary}**, over {len(cells)} readable cells" + (f" ({counts})" if counts else "") + ".\n\n"
            "Pre-registered, per run and k, on the runs that passed the matching stage. **Layout-dependent:** accuracy "
            f"within {WITHIN} of d = 0 at no d ≥ 4, and at or below {COLLAPSED:.2f} at d = 32. **Not layout-dependent:** "
            f"within {WITHIN} at every d. **Partial:** anything else. A cell marked † reaches positions the run never "
            "trained on, so it is shown but not read, and neither is a k whose stage the run did not pass. A collapse "
            "shows dependence on absolute position. It does not say which feature the model reads there.\n\n"
            + "\n".join(parts))


def main(argv: list[str] | None = None) -> int:
    global OFFSETS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--offsets", type=int, nargs="+", default=list(OFFSETS), help="must start at 0")
    ap.add_argument("--limit", type=int, default=None, help="items per k; skips the check against done.json")
    args = ap.parse_args(argv)
    OFFSETS = tuple(args.offsets)
    R = _report()
    results, flips = [], []
    for run in R.load_runs(R.manifest_run_dirs(args.manifest, ROOT / "runs")[0]):
        res = score_run(run, args.device, args.limit)
        for k, row in res["rows"].items():
            stored = run["done"]["test"]["by"]["k"][str(k)]["acc"]
            if args.limit is None and not agrees(row["acc"][0], stored, row["n"][0]):  # the run's own scoring and this
                raise SystemExit(f"{run['id']} k={k}: accuracy at d=0 {row['acc'][0]:.6f} != done.json {stored:.6f}")
            if args.limit is None and abs(row["acc"][0] - stored) > 1e-6:
                flips.append(f"`{run['id']}` k = {k}: {row['acc'][0]:.4f} here, {stored:.4f} in `done.json`")
        c = run["cfg"]
        results.append((f"{c['rung']} `{c['split']}` · {c['arm']} {c['budget']} · s{c['seed']} (`{run['id']}`)", res))
        print(f"{run['id']}: " + "; ".join(f"k={k} {row['reading']}" for k, row in res["rows"].items()), flush=True)
    text = (f"# Layout test on the ID curriculum runs\n\nGenerated by `scripts/layout_check.py` on "
            f"{dt.date.today().isoformat()} from `{args.manifest.resolve().relative_to(ROOT).as_posix()}`"
            + (f", limited to {args.limit} items per k" if args.limit else "")
            + ". Plan: [2026-11-01-ex-stage-shift.md](../plans/2026-11-01-ex-stage-shift.md), decision 10. Accuracy at "
              "the exit, on each run's `id` test items at k = 1…4, with every position shifted by d.\n\n"
            + render(results)
            + (f"\n\nOne item differs from the run's own scoring at d = 0, a near tie under different padding: "
               f"{'; '.join(flips)}.\n" if flips else ""))
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
