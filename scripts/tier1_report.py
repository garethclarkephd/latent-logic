"""Tier 1 task 10: the pilot report, ``docs/results/tier1-pilot.md``, from the run directories alone.

    .venv\\Scripts\\python scripts/tier1_report.py              # every table; probes on CUDA, cached
    .venv\\Scripts\\python scripts/tier1_report.py --no-probes  # tables (a)-(f), (h) only

Tables (plan task 10): (a) parameters, (b) gate re-check, (c) test accuracy by depth and the ``de`` bonus,
(d) arm 2 exit and tau, (e) exit iteration against ``depth_parallel`` / ``steps_sequential``, (f) compose
accuracy against k with ``critical_k``, (g) H3 trained cross-seed cosine against its mismatched-formula control (T1-D7), random-init rows as context,
(h) steps and early stopping, (i) H4 for arm 2 under T1-D6. (a)-(f) and (h) read ``done.json``,
``gate.json`` and ``config.yaml``; (g) and (i) capture residuals of the trained models on a probe set of
500 test-side formulas x 32 assignments at ``<sep>`` (``positions="sep"``, spec issue 4) and are cached in
``runs/_pilot/probes.json`` keyed by the run ids, so the report rebuilds without a GPU. Nothing is typed
by hand: every number comes from those files.

The pilot runs are the queue's own (``tier1_pilot.plan``'s stage ``pilot``: 28 runs, EXP-1 16 (4 of them the lr runs
at the chosen lr) and EXP-2 12). The report states readings at 2 seeds beside the spec thresholds they are compared
against and claims no prediction passed or failed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from latent_logic.eval.metrics import critical_k, iteration_fit  # noqa: E402
from latent_logic.models.build import BUDGETS  # noqa: E402

OUT = ROOT / "docs" / "results" / "tier1-pilot.md"
N_PROBE = 500
PROBE_SEED = 0
CLIMB = 1.0  # T1-D6: climbing stratum = target centroid c_f > 1.0 (tolerance 1e-9)
CLIMB_TOL = 1e-9
MONO_TOL = 1e-6  # c_t non-decreasing up to float noise
T_STAR_DIST = 0.10  # EXP-1 H4: first iteration with ||s_t - s_T||_1 < 0.10
EVAL_DEPTHS = {"test": (0, 1, 2), "de": (3, 4)}  # the fh/fn test side holds depth <= 2, de depth 3-4
KS = tuple(range(1, 9))
H4_ITERS = (1, 2, 3, 4, 6, 8, 12, 16)
TABLE_HEADERS = (
    "(a) Parameters",
    "(b) Gate re-check per run",
    "(c) Test accuracy",
    "(d) Arm 2 exit and tau",
    "(e) Exit iteration against depth",
    "(f) Compose accuracy against k",
    "(g) H3: random-init floor and cross-seed cosine",
    "(h) Steps and early stopping",
    "(i) H4: degree centroid by iteration (arm 2)",
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_runs(run_dirs) -> list[dict]:
    """One dict per finished run: ``id``, ``dir``, ``cfg`` (config.yaml), ``done``, ``gate``; sorted by cell."""
    runs = []
    for d in map(Path, run_dirs):
        done = _read_json(d / "done.json")
        if done is None:
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        runs.append({"id": d.name, "dir": d, "cfg": cfg, "done": done,
                     "gate": _read_json(d / "gate.json") or done.get("gate") or {}})
    runs.sort(key=_order)
    return runs


def _order(r: dict):
    c = r["cfg"]
    return (c["task"] != "evaluate", c["split"], c.get("rung") or "", c["arm"], BUDGETS[c["budget"]], c["seed"])


MANIFEST = ROOT / "docs" / "results" / "tier1-pilot-runs.json"


def manifest_run_dirs(manifest: Path, out_dir: Path) -> tuple[list[Path], dict | None]:
    """The report stage's run directories and the lr picks, from a frozen manifest (run ids hash the code, so
    they are read, not recomputed)."""
    P = _load_module("tier1_pilot", ROOT / "scripts" / "tier1_pilot.py")
    return P.manifest_run_dirs(manifest, out_dir), P.load_manifest(manifest).get("lr")


def pilot_run_dirs(out_dir: Path, manifest: Path = MANIFEST) -> tuple[list[Path], dict | None]:
    """The pilot stage's run directories and the lr picks: from the manifest once frozen, else from the queue."""
    if Path(manifest).exists():
        return manifest_run_dirs(manifest, out_dir)
    P = _load_module("tier1_pilot", ROOT / "scripts" / "tier1_pilot.py")
    st = P.plan(out_dir)
    if st["stage"] != "done":
        raise SystemExit(f"pilot not finished: stage {st['stage']}, {len(st['pending'])} pending")
    ids = [rid for rid, v in st["runs"].items() if v["stage"] == "pilot"]
    return [out_dir / rid for rid in ids], st["lr"]


def cell(r: dict, seed: bool = True) -> str:
    c = r["cfg"]
    s = f"{c['task']} {c['split']}" + (f" {c['rung']}" if c.get("rung") else "") + f" · {c['arm']} {c['budget']}"
    return s + (f" · s{c['seed']}" if seed else "")


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------

def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def f3(x, nd: int = 3) -> str:
    if _nan(x):
        return "–"
    if isinstance(x, float) and math.isinf(x):
        return "∞"
    return f"{x:.{nd}f}"


def acc_ci(d: dict | None, nd: int = 4) -> str:
    if not d or not d.get("n"):
        return "n = 0"
    return f"{f3(d['acc'], nd)} [{f3(d['lo'], nd)}, {f3(d['hi'], nd)}]"


def acc_n(d: dict | None) -> str:
    if not d or not d.get("n"):
        return "n = 0"
    return f"{f3(d['acc'])} (n = {d['n']:,})"


def table(head: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(head) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


def section(title: str, note: str, body: str) -> str:
    assert title in TABLE_HEADERS, title
    return f"## {title}\n\n{note}\n\n{body}\n"


# ---------------------------------------------------------------------------
# tables (a)-(f), (h): done.json, gate.json, config.yaml
# ---------------------------------------------------------------------------

def t_params(runs) -> str:
    seen = {}
    for r in runs:
        c, d = r["cfg"], r["done"]
        corpus = c["task"] + (f"_{c['rung']}" if c.get("rung") else "")
        seen.setdefault((c["arm"], BUDGETS[c["budget"]], corpus), (c["budget"], d.get("params"), d.get("d")))
    rows = []
    for (arm, target, corpus), (budget, params, dd) in sorted(seen.items()):
        off = (params - target) / target * 100 if params else None
        rows.append([arm, budget, corpus, f"{target:,}", f"{params:,}" if params else "–",
                     "–" if off is None else f"{off:+.2f}", dd if dd is not None else "–"])
    return section(TABLE_HEADERS[0], "Exact parameter counts of the trained models (`done.json`), every parameter "
                   "including the position table (T1-D2). Budgets are matched within ±2%.",
                   table(["arm", "budget", "corpus", "target", "actual", "% off", "d"], rows, "lllrrrr"))


def t_gate(runs) -> str:
    rows = []
    for r in runs:
        g = r["gate"]
        verdict = "skipped" if g.get("skipped") else ("pass" if g.get("passed") else "FAIL")
        rows.append([cell(r), f"`{r['id']}`", verdict, "yes" if g.get("cached") else "no",
                     f3(g.get("seconds"), 1), g.get("reason") or ""])
    return section(TABLE_HEADERS[1], "Decision 8: each run re-checks its own split with the five shortcut baselines "
                   "before training (D4: normalised gain over majority ≤ 0.10). A failing run stops before training.",
                   table(["cell", "run", "gate", "cached", "seconds", "reason"], rows, "lllrrl"))


def _by(side: dict | None, field: str, key) -> dict | None:
    return ((side or {}).get("by") or {}).get(field, {}).get(str(key))


def t_accuracy(runs) -> str:
    ev = [r for r in runs if r["cfg"]["task"] == "evaluate"]
    head = (["cell", "run", "test acc [95% CI]"] + [f"depth {k}" for k in EVAL_DEPTHS["test"]]
            + ["`de` acc [95% CI]"] + [f"`de` depth {k}" for k in EVAL_DEPTHS["de"]])
    rows = []
    for r in ev:
        t, de = r["done"].get("test"), (r["done"].get("extra_tests") or {}).get("de")
        rows.append([cell(r), f"`{r['id']}`", acc_ci(t)] + [acc_n(_by(t, "eval_depth", k)) for k in EVAL_DEPTHS["test"]]
                    + [acc_ci(de) if de else "–"] + [acc_n(_by(de, "eval_depth", k)) if de else "–"
                                                     for k in EVAL_DEPTHS["de"]])
    co = [r for r in runs if r["cfg"]["task"] == "compose"]
    crow = [[cell(r), f"`{r['id']}`", acc_ci(r["done"].get("test"))] for r in co]
    body = (f"`evaluate` (arm 2 under the tuned exit; at T_max in (d)). Depth is `eval_depth` (`meta.pair_depth`).\n\n"
            f"{table(head, rows, 'll' + 'r' * (len(head) - 2))}\n\n"
            f"Compose, overall (by k in (f)).\n\n{table(['cell', 'run', 'test acc [95% CI]'], crow, 'llr')}")
    return section(TABLE_HEADERS[2], "Wilson 95% CIs over test items within one run; seeds are separate rows (2 seeds "
                   "per cell, so no between-seed interval is given). `fh` and `fn` train and test on depth ≤ 2 formulas; "
                   "`de` (scored by every `evaluate` run as a bonus) holds depth 3–4. Accuracy 0.5 is chance on every "
                   "side (labels are balanced).", body)


def t_exit(runs) -> str:
    rows = []
    for r in runs:
        if r["cfg"]["arm"] != "looped":
            continue
        d = r["done"]
        t = d.get("test") or {}
        de = (d.get("extra_tests") or {}).get("de") or {}
        ex, dex = t.get("exit") or {}, de.get("exit") or {}
        rows.append([cell(r), f"`{r['id']}`", f3(d.get("tau"), 4) + (" (fallback)" if d.get("tau_fallback") else ""),
                     acc_ci({"n": ex.get("n"), "acc": ex.get("rate"), "lo": ex.get("lo"), "hi": ex.get("hi")}, 3),
                     f3(ex.get("mean_iter"), 2), f3(t.get("acc"), 4), f3(t.get("acc_tmax"), 4),
                     acc_ci({"n": dex.get("n"), "acc": dex.get("rate"), "lo": dex.get("lo"), "hi": dex.get("hi")}, 3)
                     if dex else "–", f3(dex.get("mean_iter"), 2) if dex else "–"])
    return section(TABLE_HEADERS[3], "Decision 6: exit at the first t ≥ 2 with KL(p_t ‖ p_{t−1}) < τ, else T_max = 16; τ "
                   "is the largest grid value whose validation accuracy is within 0.5 points of T_max's. Spec reference: "
                   "design review acceptance 7 / EXP-1 7.8, exit before T_max on ≥ 95% of test items (arm 2, 50K, `evaluate` "
                   "fh; `tests/test_acceptance_tier1.py::test_exit_fires_before_t_max`).",
                   table(["cell", "run", "τ", "test exit rate [CI]", "mean exit iter", "acc (exit)", "acc (T_max)",
                          "`de` exit rate [CI]", "`de` mean exit iter"], rows, "llrrrrrrr"))


def _fit_cells(fit: dict | None) -> list[str]:
    if not fit or not fit.get("n"):
        return ["n = 0", "–", "–"]
    return [f3(fit.get("rho")), f"{f3(fit.get('slope'))} [{f3(fit.get('slope_lo'))}, {f3(fit.get('slope_hi'))}]",
            f"{fit['n']:,}"]


def t_fit(runs) -> str:
    rows = []
    for r in runs:
        if r["cfg"]["arm"] != "looped":
            continue
        sides = [("test", r["done"].get("test"))] + [(k, v) for k, v in (r["done"].get("extra_tests") or {}).items()]
        for name, side in sides:
            f = (side or {}).get("iteration_fit") or {}
            dp, ss = f.get("depth_parallel"), f.get("steps_sequential")
            dp_cells = ["–", "–", "–"] if dp and _nan(dp.get("slope")) and _nan(dp.get("rho")) else _fit_cells(dp)
            rows.append([cell(r), f"`{r['id']}`", name] + dp_cells + _fit_cells(ss))
    return section(TABLE_HEADERS[4], "Exit iteration (under the tuned τ) against the ground-truth compute fields on "
                   "correctly solved test items (design review §4.5, M6): Spearman ρ, OLS slope in iterations per level with "
                   "a bootstrap CI, n. ρ and the slope use every solved item; the CI is bootstrapped on a seeded subsample of 5,000 of them (`train.loop.FIT_MAX_ITEMS`), so on a skewed fit the point slope can sit outside it. Compose has no `depth_parallel` (–). Spec reference: P4, ρ(iterations, "
                   "`depth_parallel`) ≥ 0.6 with slope 0.7–1.3 on held-out `evaluate` formulas; kill ρ < 0.3 or slope "
                   "indistinguishable from 0. The `fh`/`fn` test sides hold depth ≤ 2 only, so their depth range is narrow.",
                   table(["cell", "run", "side", "ρ dp", "slope dp [CI]", "n", "ρ ss", "slope ss [CI]", "n"], rows,
                         "lllrrrrrr"))


def _k_counts(r: dict) -> dict[int, tuple[int, int]]:
    by = ((r["done"].get("test") or {}).get("by") or {}).get("k") or {}
    return {int(k): (v["k"], v["n"]) for k, v in by.items()}


def t_compose(runs) -> str:
    return section(TABLE_HEADERS[5], COMPOSE_NOTE, compose_table(runs))


def compose_table(runs) -> str:
    """Compose test accuracy by k pooled over seeds, with ``critical_k``, one row per (rung, split, arm, budget)."""
    groups: dict = {}
    for r in runs:
        c = r["cfg"]
        if c["task"] == "compose":
            groups.setdefault((c["rung"], c["split"], c["arm"], c["budget"]), []).append(r)
    rows = []
    for (rung, split, arm, budget), rs in sorted(groups.items()):
        per_seed = [_k_counts(r) for r in rs]
        pooled: dict[int, list[int]] = {}
        for ps in per_seed:
            for k, (c_, n) in ps.items():
                p = pooled.setdefault(k, [0, 0])
                p[0] += c_
                p[1] += n
        ks = critical_k({k: tuple(v) for k, v in pooled.items()}, per_seed=per_seed if len(per_seed) > 1 else None) \
            if pooled else {}
        cells = [f"{f3(pooled[k][0] / pooled[k][1])}" if k in pooled and pooled[k][1] else "n = 0" for k in KS]
        star = ks.get("k_star")
        star_s = "none" if pooled and star is None else f3(None if star is None else float(star), 0)
        if not _nan(ks.get("k_star_lo")):
            star_s += f" [{f3(ks['k_star_lo'], 0)}, {f3(ks['k_star_hi'], 0)}]"
        interp = f3(ks.get("k_interp"), 2)
        if not _nan(ks.get("k_interp_lo")):
            interp += f" [{f3(ks['k_interp_lo'], 2)}, {f3(ks['k_interp_hi'], 2)}]"
        n_items = sum(v[1] for v in pooled.values())
        rows.append([rung, split, arm, budget, len(rs), f"{n_items:,}"] + cells
                    + [star_s, f3(ks.get("k_run"), 0), interp])
    return table(["rung", "split", "arm", "budget", "seeds", "n"] + [f"k={k}" for k in KS]
                 + ["k*", "k_run", "k_interp"], rows, "llll" + "r" * (len(KS) + 5))


COMPOSE_NOTE = ("Test accuracy by chain length k, counts pooled over seeds (n = pooled items; `ex` trains on k ≤ 4 and "
                "tests k 5–8 (one seed). `critical_k` per EXP-2 §2 at 0.9: k* = largest k whose Wilson lower bound is "
                "≥ 0.9 (`none` if no k passes), k_run = largest k with every k' ≤ k passing, k_interp = logistic crossing "
                "inside the measured range; CIs bootstrap over seeds (needs 2). Spec references: P7, arm 1 falls to "
                "chance on Z2 by k ≈ L + 2 = 6 while arm 2 stays flat to k = 8; EXP-2 H1, R0 k* = 8 and Z2 k* ∈ [4, 7] "
                "for arm 1; H2, arm 2 flat (≥ 0.95 at every k ≤ 8).")


def t_steps(runs) -> str:
    rows = []
    for r in runs:
        c, d = r["cfg"], r["done"]
        rows.append([cell(r), f"`{r['id']}`", f"{c['max_steps']:,}", f"{d.get('steps', 0):,}",
                     f"{d.get('best_step', 0):,}", d.get("stop_reason", "–"), f3(d.get("best_val_acc"), 4),
                     f"{d.get('wall_s', 0):,.0f}", f3(d.get("steps_per_s"), 1)])
    return section(TABLE_HEADERS[7], "Steps actually used against the pilot's max_steps (task 9 arithmetic), the best "
                   "validation step, and whether early stopping (patience on validation accuracy) fired. Steps/s were "
                   "measured with three runs sharing the GPU (task 9 ledger), so they are not single-run throughput.",
                   table(["cell", "run", "max steps", "steps", "best step", "stop", "best val acc", "wall s", "steps/s"],
                         rows, "llrrrlrrr"))


# ---------------------------------------------------------------------------
# probes: H3 and H4 (tables (g), (i))
# ---------------------------------------------------------------------------

def _popcount(n_assign: int):
    import torch
    return torch.tensor([bin(m).count("1") for m in range(n_assign)])


def degree_centroid(W):
    """c = sum_k k W^k / sum_k W^k over axis 1 of ``W`` ``[F, n + 1, ...]`` (zero energy gives 0)."""
    import torch
    k = torch.arange(W.shape[1], dtype=W.dtype).view(1, -1, *([1] * (W.ndim - 2)))
    return (k * W).sum(1) / W.sum(1).clamp_min(1e-30)


def _stratum(t_star, depth, mono, mono_ex, c, c_ex, sel) -> dict:
    import torch
    idx = [i for i, s in enumerate(sel) if s]
    n = len(idx)
    out = {"n": n}
    if n == 0:
        out.update(mono=math.nan, mono_excl_empty=math.nan, c_mean=[], c_excl_empty_mean=[], t_star_mean=math.nan,
                   fit={"rho": math.nan, "slope": math.nan, "slope_lo": math.nan, "slope_hi": math.nan, "n": 0})
        return out
    ii = torch.tensor(idx)
    out.update(mono=float(mono[ii].double().mean()), mono_excl_empty=float(mono_ex[ii].double().mean()),
               c_mean=c[ii].mean(0).tolist(), c_excl_empty_mean=c_ex[ii].mean(0).tolist(),
               t_star_mean=sum(t_star[i] for i in idx) / n,
               fit=iteration_fit([t_star[i] for i in idx], [depth[i] for i in idx]) if n >= 3 else
               {"rho": math.nan, "slope": math.nan, "slope_lo": math.nan, "slope_hi": math.nan, "n": n})
    return out


def h4_reading(coeffs, depth, target_centroid) -> dict:
    """EXP-1 H4 under T1-D6 for one looped model.

    ``coeffs`` ``[F, 2^n, T, d]``: Walsh coefficients of the ``<sep>`` residual at iterations 1..T (no exit).
    ``depth``: ``depth_parallel`` per formula; ``target_centroid``: c_f of the target function.
    c_t = sum_k k W^k / sum_k W^k as specified (S = {} in the denominator), and also with S = {} excluded;
    t*_f = first iteration with ||s_f^t - s_f^T||_1 < 0.10 on the normalised energy spectrum (1-based).
    Returns per stratum (``all``, ``climbing`` c_f > 1.0, ``rest``): n, share with c_t non-decreasing,
    mean c_t by iteration, mean t*_f and the fit of t*_f on depth; plus ``t_star`` per formula.
    """
    import torch
    s = coeffs.double().pow(2).sum(-1)  # [F, 2^n, T]
    deg = _popcount(s.shape[1])
    n = int(deg.max())
    W = torch.stack([s[:, deg == k].sum(1) for k in range(n + 1)], dim=1)  # [F, n + 1, T]
    c = degree_centroid(W)  # [F, T]
    W_ex = W.clone()
    W_ex[:, 0] = 0.0
    c_ex = degree_centroid(W_ex)
    mono = (c[:, 1:] >= c[:, :-1] - MONO_TOL).all(-1)
    mono_ex = (c_ex[:, 1:] >= c_ex[:, :-1] - MONO_TOL).all(-1)
    p = s / s.sum(1, keepdim=True).clamp_min(1e-30)
    dist = (p - p[..., -1:]).abs().sum(1)  # [F, T]
    t_star = ((dist < T_STAR_DIST).double().argmax(-1) + 1).tolist()  # the last iteration always qualifies
    climbing = [cf > CLIMB + CLIMB_TOL for cf in target_centroid]
    out = {"t_star": t_star, "T": s.shape[2]}
    for name, sel in (("all", [True] * len(climbing)), ("climbing", climbing), ("rest", [not x for x in climbing])):
        out[name] = _stratum(t_star, list(depth), mono, mono_ex, c, c_ex, sel)
    return out


def target_centroid(formula: str) -> float:
    from latent_logic.data.tasks import EVALUATE_ATOMS
    from latent_logic.logic.formula import parse
    from latent_logic.logic.walsh import degree_energies, formula_spectrum
    e = degree_energies(formula_spectrum(parse(formula.split()), EVALUATE_ATOMS))
    return sum(k * w for k, w in enumerate(e)) / sum(e)


def probe_set(records: list[dict], split: str, seeds=(0, 1)) -> dict:
    """500 formulas on the test side of every seed's split (the trained models of all seeds hold them out),
    with ``depth_parallel`` per formula (constant over its assignments)."""
    from latent_logic.train import data as D
    common, depth = None, {}
    for seed in seeds:
        _, test = D.split_corpus("evaluate", split, records, seed, quick=False)
        fs = set()
        for r in test:
            f = r["meta"]["formula"]
            fs.add(f)
            dp = r["meta"]["depth_parallel"]
            if depth.setdefault(f, dp) != dp:
                raise ValueError(f"depth_parallel varies over the assignments of {f!r}")
        common = fs if common is None else common & fs
    pool = sorted(common)
    chosen = sorted(random.Random(PROBE_SEED).sample(pool, min(N_PROBE, len(pool))))
    return {"n": len(chosen), "n_common": len(pool), "formulas": chosen,
            "depth_parallel": [depth[f] for f in chosen], "target_centroid": [target_centroid(f) for f in chosen]}


def compute_probes(runs: list[dict], device: str) -> dict:
    import torch

    from latent_logic.probes.activations import capture_residuals
    from latent_logic.probes.walsh import (bootstrap_mean_ci, degree_profile, per_formula_cosine,
                                           random_init_cosine_floor, walsh_residuals)
    from latent_logic.train import data as D
    from latent_logic.train.loop import load_run

    ev = [r for r in runs if r["cfg"]["task"] == "evaluate"]
    splits = sorted({r["cfg"]["split"] for r in ev})
    print("reading the evaluate corpus", flush=True)
    records, _ = D.read_corpus("evaluate")
    sets = {}
    for split in splits:
        seeds = sorted({r["cfg"]["seed"] for r in ev if r["cfg"]["split"] == split})
        sets[split] = probe_set(records, split, seeds)
        print(f"probe set {split}: {sets[split]['n']} of {sets[split]['n_common']} common test formulas", flush=True)
    del records

    final: dict = {}
    h4_rows, floor = [], {}
    for r in ev:
        c = r["cfg"]
        ps = sets[c["split"]]
        _, vocab, model = load_run(r["dir"], device)
        res = capture_residuals(model, ps["formulas"], vocab.encode, tuple(vocab.answer_ids), positions="sep",
                                post_norm=False, pad_id=vocab.pad_id, device=device)
        coeffs = walsh_residuals(res.H[:, :, :, 0])  # [F, 32, S, d]
        probe_acc = float(((res.logits[:, :, -1] > 0).float() * 2 - 1 == res.truth).float().mean())
        final[r["id"]] = (coeffs[:, :, -1], probe_acc)
        if c["arm"] == "looped":
            h4 = h4_reading(coeffs, ps["depth_parallel"], ps["target_centroid"])
            h4.pop("t_star")
            h4_rows.append({"run_id": r["id"], "split": c["split"], "arm": c["arm"], "budget": c["budget"],
                            "seed": c["seed"], **h4})
        key = (c["split"], c["budget"])
        if key not in floor:
            floor[key] = random_init_cosine_floor(ps["formulas"], vocab.encode, tuple(vocab.answer_ids),
                                                  vocab_size=len(vocab), max_len=model.cfg.max_len, budget=c["budget"],
                                                  device=device, pad_id=vocab.pad_id)
        print(f"captured {cell(r)} ({r['id']}), probe acc {probe_acc:.4f}", flush=True)

    h3_rows = []
    groups: dict = {}
    for r in ev:
        c = r["cfg"]
        groups.setdefault((c["split"], c["arm"], c["budget"]), []).append(r)
    for (split, arm, budget), rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        a, b = sorted(rs, key=lambda r: r["cfg"]["seed"])[:2]
        (ca, acc_a), (cb, acc_b) = final[a["id"]], final[b["id"]]
        row = {"split": split, "arm": arm, "budget": budget, "runs": [a["id"], b["id"]], "probe_acc": [acc_a, acc_b],
               "n_formulas": ca.shape[0]}
        for tag, excl in (("", False), ("_excl_empty", True)):
            mean, ci = bootstrap_mean_ci(per_formula_cosine(ca, cb, excl))
            row["mean" + tag], row["ci" + tag] = mean, list(ci)
        shift = torch.roll(torch.arange(ca.shape[0]), 1)
        row["mean_mismatched_excl_empty"] = float(per_formula_cosine(ca, cb[shift], True).mean())
        pa, pb = degree_profile(ca, exclude_empty=True), degree_profile(cb, exclude_empty=True)
        row["mean_degree_profile"] = float(((pa * pb).sum(-1) / (pa.norm(dim=-1) * pb.norm(dim=-1)).clamp_min(1e-12)).mean())
        h3_rows.append(row)

    pop = _load_module("h4_target_centroid", ROOT / "scripts" / "h4_target_centroid.py")
    print("H4 population statistics", flush=True)
    return {"run_ids": sorted(r["id"] for r in runs), "device": device, "torch": torch.__version__,
            "probe_sets": {k: {kk: v for kk, v in s.items() if kk in ("n", "n_common")} for k, s in sets.items()},
            "floor": {split: {budget: v for (sp, budget), v in floor.items() if sp == split} for split in splits},
            "h3": h3_rows, "h4": h4_rows, "population": pop.stats(pop.population())}


def _diff(a, b):
    return None if _nan(a) or _nan(b) else a - b


def t_h3(probes: dict | None) -> str:
    note = ("EXP-1 H3: per formula, the normalised energy spectrum s_f of the final pre-norm residual at `<sep>`, "
            "uncentred cosine between two models averaged over the probe formulas (bootstrap 95% CI over formulas). "
            "Spec reference: cross-seed ≥ 0.90 at fixed budget, random-init pairs ≤ 0.40; kill: cross-seed ≤ 0.60 at "
            "two budgets with every seed ≥ 95% held-out accuracy. Reading rule T1-D7 (spec issue 9, replacing T1-D5's "
            "comparator; T1-D5's exclusion of S = ∅ stands): the trained cross-seed cosine with S = ∅ excluded is read "
            "against the same trained pair's mismatched-formula cosine (model B scored on formula f + 1), and their "
            "difference (matched − mismatched) measures how formula-specific the shared spectrum is. The random-init "
            "rows (as specified, S = ∅ excluded, mismatched; EXP-1 7.9) are context, printed first. EXP-1 names `fn` as "
            "the split for H1–H3; `fh` is printed beside it. The two seeds also differ in split, so the probe formulas "
            "are drawn from the test side of both.")
    if not probes:
        return section(TABLE_HEADERS[6], note, "Probes not computed (run without `--no-probes` on CUDA).")
    sets = "; ".join(f"`{k}` {v['n']} formulas of {v['n_common']:,} on both seeds' test side"
                     for k, v in probes.get("probe_sets", {}).items())
    frows = []
    for split, by_budget in sorted(probes.get("floor", {}).items()):
        for budget, by_arm in sorted(by_budget.items(), key=lambda kv: BUDGETS[kv[0]]):
            for arm, v in sorted(by_arm.items()):
                frows.append([split, arm, budget, v.get("n_models", "–"),
                              f"{f3(v.get('mean'))} [{f3((v.get('ci') or [None])[0])}, {f3((v.get('ci') or [None, None])[1])}]",
                              f"{f3(v.get('mean_excl_empty'))} [{f3((v.get('ci_excl_empty') or [None])[0])}, "
                              f"{f3((v.get('ci_excl_empty') or [None, None])[1])}]",
                              f3(v.get("mean_mismatched_excl_empty")),
                              f3(_diff(v.get("mean_excl_empty"), v.get("mean_mismatched_excl_empty"))),
                              f3(v.get("mean_degree_profile"))])
    trows = []
    for v in sorted(probes.get("h3", []), key=lambda v: (v["split"], v["arm"], BUDGETS[v["budget"]])):
        trows.append([v["split"], v["arm"], v["budget"], " / ".join(f"`{x}`" for x in v["runs"]),
                      " / ".join(f3(x, 4) for x in v["probe_acc"]), v["n_formulas"],
                      f"{f3(v['mean'])} [{f3(v['ci'][0])}, {f3(v['ci'][1])}]",
                      f"{f3(v['mean_excl_empty'])} [{f3(v['ci_excl_empty'][0])}, {f3(v['ci_excl_empty'][1])}]",
                      f3(v["mean_mismatched_excl_empty"]),
                      f3(_diff(v["mean_excl_empty"], v["mean_mismatched_excl_empty"])), f3(v["mean_degree_profile"])])
    body = (f"Probe sets: {sets}.\n\nRandom-init floor (5 untrained models per arm and budget, all pairs; EXP-1 7.9, "
            f"printed before any trained cosine).\n\n"
            + table(["split", "arm", "budget", "models", "as specified [CI]", "S = ∅ excluded [CI]",
                     "mismatched, ∅ excl.", "matched − mismatched", "degree profile"], frows or [["–"] * 9],
                    "lllrrrrrr")
            + "\n\nTrained, seed 0 against seed 1 (probe acc = sign of the final logit against the truth table, all 32 "
              "assignments of each probe formula).\n\n"
            + table(["split", "arm", "budget", "runs", "probe acc", "formulas", "as specified [CI]",
                     "S = ∅ excluded [CI]", "mismatched, ∅ excl.", "matched − mismatched", "degree profile"],
                    trows or [["–"] * 11], "llllrrrrrrr"))
    return section(TABLE_HEADERS[6], note, body)


def _iter_cells(c_mean: list, T: int) -> list[str]:
    return [f3(c_mean[t - 1]) if c_mean and t <= len(c_mean) else "–" for t in H4_ITERS if t <= T]


def t_h4(probes: dict | None) -> str:
    note = ("EXP-1 H4 for arm 2, iterations 1–16 without exit on the probe set of (g): degree centroid c_t = Σ_k k W^k "
            "/ Σ_k W^k of the `<sep>` residual (S = ∅ in the denominator, as specified), the share of formulas with c_t "
            "non-decreasing (tolerance 1e-6; also with S = ∅ excluded), and t*_f = first iteration with ‖s_f^t − "
            "s_f^16‖₁ < 0.10, fitted against `depth_parallel` (ρ, slope with bootstrap CI). Spec reference: c_t "
            "non-decreasing for ≥ 90% of formulas; ρ(t*_f, `depth_parallel`) ≥ 0.6 with slope 0.7–1.3; kill ρ < 0.3 or "
            "non-monotone on ≥ 30%. Reading rule T1-D6 (spec issue 8): read within the climbing stratum (target centroid "
            "c_f > 1.0), with the rest and its n beside it and the raw result over all formulas, and the population "
            "statistics of `scripts/h4_target_centroid.py` printed below. The probe formulas are depth ≤ 2 (`fh`/`fn` "
            "test side), so `depth_parallel` spans a narrow range.")
    if not probes:
        return section(TABLE_HEADERS[8], note, "Probes not computed (run without `--no-probes` on CUDA).")
    rows = []
    T = max((v.get("T", 16) for v in probes.get("h4", [])), default=16)
    for v in probes.get("h4", []):
        for name in ("all", "climbing", "rest"):
            s = v.get(name) or {"n": 0}
            fit = s.get("fit") or {}
            base = [v["split"], v["budget"], f"s{v['seed']}", f"`{v['run_id']}`", name]
            if not s.get("n"):
                rows.append(base + ["n = 0"] + ["–"] * (4 + len(_iter_cells([], T))))
                continue
            rows.append(base + [f"{s['n']:,}", f3(s["mono"]), f3(s["mono_excl_empty"])] + _iter_cells(s["c_mean"], T)
                        + [f3(s["t_star_mean"], 2), f"{f3(fit.get('rho'))}; {f3(fit.get('slope'))} "
                                                     f"[{f3(fit.get('slope_lo'))}, {f3(fit.get('slope_hi'))}]"])
    head = (["split", "budget", "seed", "run", "stratum", "n", "c_t non-decr.", "non-decr. ∅ excl."]
            + [f"c_{t}" for t in H4_ITERS if t <= T] + ["mean t*", "ρ(t*, dp); slope [CI]"])
    pop = probes.get("population") or {}
    prow = [[r["depth"], f"{r['n']:,}", f3(r["mean"]), f3(r["median"]), f3(r["share_le_1"]),
             f3(r["share_reached_below"])] for r in pop.get("by_depth", [])]
    body = (table(head, rows or [["–"] * len(head)], "lllll" + "r" * (len(head) - 5))
            + f"\n\nPopulation statistics of the targets (`scripts/h4_target_centroid.py`: every depth 1–2 formula over "
              f"p q r s t plus 2,000 random formulas at each of depth 3 and 4, before negation pairing and cell "
              f"balancing; n = {pop.get('n', 0):,}). Spearman(depth, target centroid) = {f3(pop.get('spearman_centroid'))}; "
              f"Spearman(depth, Fourier degree) = {f3(pop.get('spearman_degree'))}; Spearman(depth, settle level) = "
              f"{f3(pop.get('spearman_settle'))}.\n\n"
            + table(["depth", "n", "mean centroid", "median", "share c_f ≤ 1.0", "centroid reached below the root"],
                    prow or [["n = 0", "–", "–", "–", "–", "–"]]))
    return section(TABLE_HEADERS[8], note, body)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def render(runs: list[dict], probes: dict | None, lr: dict | None) -> str:
    n_seeds = sorted({r["cfg"]["seed"] for r in runs})
    lr_s = ", ".join(f"{k} {v:g}" for k, v in sorted((lr or {}).items())) or "–"
    head = (f"# Tier 1 pilot report\n\n"
            f"Generated by `scripts/tier1_report.py` on {dt.date.today().isoformat()} from {len(runs)} run directories "
            f"(`runs/<id>/done.json`, `gate.json`, `config.yaml`; probes cached in `runs/_pilot/probes.json`). Nothing "
            f"here is typed by hand. Plan: [2026-10-26-tier1.md](../plans/2026-10-26-tier1.md) task 10; ledger: "
            f"[2026-10-26-tier1-progress.md](../plans/2026-10-26-tier1-progress.md).\n\n"
            f"**Status of these numbers.** Every figure is a pilot reading: EXP-1 cells at 2 seeds (0 and 1; seed also "
            f"sets the split), EXP-2 `id` cells at 2 seeds and `ex` cells at 1 (seeds present: "
            f"{', '.join(map(str, n_seeds))}). Where a spec threshold is quoted it is the one the reading is compared "
            f"against later; the specs ask for 5 seeds with paired tests, so this report does not say that any "
            f"prediction passed or failed.\n\n"
            f"Learning rates (lr stage, best validation accuracy, ties to the smaller): {lr_s}. EXP-2 runs at its arm's "
            f"107K `evaluate` pick.\n")
    parts = [head, t_params(runs), t_gate(runs), t_accuracy(runs), t_exit(runs), t_fit(runs), t_compose(runs),
             t_h3(probes), t_steps(runs), t_h4(probes)]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--output", default=str(OUT))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-probes", action="store_true", help="skip tables (g) and (i)")
    ap.add_argument("--refresh-probes", action="store_true", help="recompute the probe cache")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    dirs, lr = pilot_run_dirs(out_dir)
    runs = load_runs(dirs)
    probes = None
    if not args.no_probes:
        cache = out_dir / "_pilot" / "probes.json"
        cached = _read_json(cache)
        if cached and cached.get("run_ids") == sorted(r["id"] for r in runs) and not args.refresh_probes:
            probes = cached
        else:
            probes = compute_probes(runs, args.device)
            cache.write_text(json.dumps(probes, indent=1), encoding="utf-8")
    Path(args.output).write_text(render(runs, probes, lr), encoding="utf-8")
    print(f"wrote {args.output} ({len(runs)} runs{'' if probes else ', no probes'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
