"""Exit iteration by k for looped compose runs (docs/plans/2026-11-01-z2-extrapolation.md task 1, decision 5).

    .venv\\Scripts\\python scripts/exit_by_k.py                                   # the curriculum manifest
    .venv\\Scripts\\python scripts/exit_by_k.py --manifest docs/results/z2-ex-runs.json --manifest ...

For every looped run in the manifests, on its own test items and under its tuned tau: per k, the number of items,
the mean exit iteration and its histogram, accuracy at the exit and accuracy at every fixed T = 1..T_max; and, over
the items solved at their exit, ``iteration_fit`` against ``depth_parallel`` and ``steps_sequential`` (as the
run's own test scoring does). Fixed-T accuracy shows whether a longer chain needs, or could use, more iterations
than its exit gives it. Writes ``docs/results/z2-exit-by-k.md``. Loads ``best.pt``; no ``done.json`` field is
added, so no run id changes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from latent_logic.eval.metrics import iteration_fit  # noqa: E402
from latent_logic.models.halting import kl_exit  # noqa: E402
from latent_logic.train import data as D  # noqa: E402
from latent_logic.train.loop import FIT_BOOT, FIT_MAX_ITEMS, load_run, probs_by_iter  # noqa: E402

OUT = ROOT / "docs" / "results" / "z2-exit-by-k.md"
MANIFEST = ROOT / "docs" / "results" / "z2-curriculum-runs.json"
FITS = ("depth_parallel", "steps_sequential")
SHOW_T = (1, 2, 3, 4, 6, 8, 16)  # fixed-T columns in the Markdown table (all of them are in the dict)


def exit_by_k(probs: torch.Tensor, labels: torch.Tensor, records: list[dict], tau: float, key: str = "k",
              n_boot: int = FIT_BOOT) -> dict:
    """``probs`` [T, N, C] per iteration (``probs_by_iter``), ``labels`` [N] answer indices. Per value of
    ``meta[key]``: ``n``, ``mean_exit``, ``hist`` {iteration: count}, ``acc_exit`` and ``acc_T`` (accuracy at each
    fixed T = 1..T). ``fit``: ``iteration_fit`` of exit iteration on each of ``FITS`` over the items solved at their
    exit; the slope uses every such item, the bootstrap CI a seeded subsample of ``FIT_MAX_ITEMS`` (as ``score``)."""
    T = probs.shape[0]
    exit_iter, final, _ = kl_exit(probs, tau)
    its = exit_iter.tolist()
    right_exit = (final.argmax(-1) == labels).tolist()
    right_T = (probs.argmax(-1) == labels[None]).tolist()  # [T][N]
    groups: dict = defaultdict(list)
    for i, r in enumerate(records):
        groups[r["meta"][key]].append(i)
    rows = {}
    for k, idx in sorted(groups.items()):
        n = len(idx)
        rows[k] = {"n": n, "mean_exit": sum(its[i] for i in idx) / n,
                   "hist": dict(sorted(Counter(its[i] for i in idx).items())),
                   "acc_exit": sum(right_exit[i] for i in idx) / n,
                   "acc_T": [sum(right_T[t][i] for i in idx) / n for t in range(T)]}
    ok = [i for i, y in enumerate(right_exit) if y]
    sub = sorted(random.Random(0).sample(ok, FIT_MAX_ITEMS)) if len(ok) > FIT_MAX_ITEMS else ok
    fit = {}
    for name in FITS:
        depth = lambda idx: [records[i]["meta"].get(name) for i in idx]  # noqa: E731
        fit[name] = iteration_fit([its[i] for i in ok], depth(ok), n_boot=0 if sub is not ok else n_boot)
        if sub is not ok and n_boot:
            ci = iteration_fit([its[i] for i in sub], depth(sub), n_boot=n_boot)
            fit[name].update(slope_lo=ci["slope_lo"], slope_hi=ci["slope_hi"])
    return {"tau": tau, "T_max": T, "key": key, "n": len(records), "acc_exit": sum(right_exit) / len(records),
            "rows": rows, "fit": fit}


def _f(x: float, nd: int = 3) -> str:
    return "–" if x != x else f"{x:.{nd}f}"


def render(results: list[tuple[str, dict]]) -> str:
    """One table per run: per k, n, mean exit, histogram, accuracy at the exit and at fixed T (``SHOW_T``)."""
    parts = []
    for label, res in results:
        ts = [t for t in SHOW_T if t <= res["T_max"]]
        head = ["k", "n", "mean exit", "exit histogram", "acc at exit"] + [f"T={t}" for t in ts]
        lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---:"] * 5 + ["---:"] * len(ts)) + " |"]
        for k, r in res["rows"].items():
            hist = ", ".join(f"{it}: {c:,}" for it, c in r["hist"].items())
            lines.append("| " + " | ".join([str(k), f"{r['n']:,}", f"{r['mean_exit']:.2f}", hist, _f(r["acc_exit"])]
                                           + [_f(r["acc_T"][t - 1]) for t in ts]) + " |")
        fits = []
        for name in FITS:
            f = res["fit"][name]
            ci = f" [{_f(f['slope_lo'])}, {_f(f['slope_hi'])}]" if f["slope_lo"] == f["slope_lo"] else ""  # NaN: none
            fits.append(f"`{name}`: slope {_f(f['slope'])}{ci}, ρ {_f(f['rho'])}, n {f['n']:,}")
        parts.append(f"### {label}\n\nτ = {res['tau']:g}, T_max = {res['T_max']}, accuracy at exit "
                     f"{_f(res['acc_exit'])} (n = {res['n']:,}).\n\n" + "\n".join(lines)
                     + "\n\nExit iteration against depth, items solved at their exit: " + "; ".join(fits) + ".\n")
    return "\n".join(parts)


def _report():
    spec = importlib.util.spec_from_file_location("tier1_report", ROOT / "scripts" / "tier1_report.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("tier1_report", mod)
    spec.loader.exec_module(mod)
    return mod


def score_run(run: dict, device: str) -> dict:
    """``exit_by_k`` for one looped run on its own test items (the gate's partition at the run's split seed)."""
    c = run["cfg"]
    seed = c["seed"] if c.get("split_seed") is None else c["split_seed"]
    _, _, test, _ = D.load_records(c["task"], c["split"], seed, rung=c.get("rung"), corpus=c.get("corpus"))
    cfg, vocab, model = load_run(run["dir"], device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg.tf32  # as train() scored it
    enc = D.encode_records(test, vocab, model.cfg.max_len)
    probs = probs_by_iter(model, enc, torch.tensor(vocab.answer_ids), device)
    labels = torch.tensor([vocab.label(r) for r in test])
    return exit_by_k(probs, labels, test, run["done"]["tau"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, action="append")
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    R = _report()
    results = []
    for m in args.manifest or [MANIFEST]:
        runs = R.load_runs(R.manifest_run_dirs(m, ROOT / "runs")[0])
        for run in sorted((r for r in runs if r["cfg"]["arm"] == "looped"),
                          key=lambda r: (r["cfg"]["split"], r["cfg"]["seed"])):
            res = score_run(run, args.device)
            stored = run["done"]["test"]["acc"]
            if abs(res["acc_exit"] - stored) > 1e-6:  # the run's own scoring and this one must agree
                raise SystemExit(f"{run['id']}: accuracy at exit {res['acc_exit']:.6f} != done.json {stored:.6f}")
            c = run["cfg"]
            results.append((f"{c['rung']} `{c['split']}` · looped {c['budget']} · s{c['seed']} (`{run['id']}`)", res))
            print(f"{run['id']}: acc at exit {res['acc_exit']:.4f}, slope/depth_parallel "
                  f"{res['fit']['depth_parallel']['slope']:.3f}", flush=True)
    text = (f"# Exit iteration by k\n\nGenerated by `scripts/exit_by_k.py` on {dt.date.today().isoformat()} from "
            + ", ".join(f"`{m.relative_to(ROOT).as_posix() if m.is_absolute() else m.as_posix()}`"
                        for m in args.manifest or [MANIFEST])
            + ". Plan: [2026-11-01-z2-extrapolation.md](../plans/2026-11-01-z2-extrapolation.md), decision 5. "
              "Spec references: EXP-2 H3, Z2 slope 0.5–1.0 iterations per link (`steps_sequential` = k); "
              "CLAUDE.md, 0.7–1.3 iterations per `depth_parallel` level.\n\n" + render(results))
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
