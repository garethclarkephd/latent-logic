"""Training loop and run directory for the Tier 1 pilot (plan task 6; decisions 3, 6, 8, 9, 10).

``train(cfg, device) -> run_dir`` does, in order:

1. skip if ``runs/<id>/done.json`` exists (the id is ``config.run_id``);
2. the per-run gate re-check (decision 8): the gate's own baselines, rule and stratification on this run's
   train/test records (the gate's formula-hash subsample), ``gate.json``; a failing gated row raises
   :class:`GateFailure` before any training. Results are cached under ``runs/_gate_cache/`` by
   (task, split, rung, split seed, corpus fingerprint, gate source);
3. the recipe of decision 10: AdamW (0.9, 0.98), weight decay on >= 2-D parameters only, linear warmup then
   cosine to 10%, loss = cross-entropy over the answer tokens only (decision 3), early stop on validation
   accuracy; ``metrics.jsonl`` gets one line per eval, ``best.pt`` is the best-validation checkpoint;
4. the best checkpoint on test; for the looped arm tau is tuned on the full validation side
   (``halting.tune_tau``, grid and tolerance of decision 6) and applied on test; ``done.json``.

Arm 2 accuracy: ``val_acc`` (early stopping, ``best.pt``) is accuracy at ``T_max``; ``test.acc`` is the
accuracy of the exit rule at the tuned tau (the arm's operating point) and ``test.acc_tmax`` that at ``T_max``.
Nothing here reads ``min_steps`` / ``depth_parallel`` / ``steps_sequential`` except the post hoc iteration fit
on correctly solved test items (EXP-2 section 2), and halting is never supervised by them.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from latent_logic.data.shortcut import eval_depth, run_baselines
from latent_logic.eval.metrics import accuracy_by, exit_rate, iteration_fit
from latent_logic.models.build import budget_config, build_model, param_breakdown
from latent_logic.models.halting import DEFAULT_GRID, answer_probs, kl_exit, tune_tau
from latent_logic.train import data as D
from latent_logic.train.config import RunConfig, run_id

ROOT = D.ROOT
EVAL_BS = 1024
TAU_TOL = 0.005
FIT_MAX_ITEMS = 5_000  # items entering the bootstrap of iteration_fit (pure Python; a seeded subsample)
FIT_BOOT = 500


class GateFailure(RuntimeError):
    """A gated baseline row failed on this run's split (decision 8): the run stops before training."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _clean(x):
    """JSON-safe copy: NaN/inf -> None, tuples -> lists, non-string keys -> str."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _dump(path: Path, obj) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # written whole, then renamed into place
    tmp.write_text(json.dumps(_clean(obj), indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def out_root(cfg: RunConfig) -> Path:
    p = Path(cfg.out_dir)
    return p if p.is_absolute() else ROOT / p


def lr_at(step: int, cfg: RunConfig) -> float:
    """Learning rate of the optimiser step with 0-based index ``step``: linear warmup over ``warmup`` steps,
    then cosine from ``lr`` to ``min_lr_frac * lr`` at ``max_steps`` (held there afterwards)."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    prog = min(1.0, (step - cfg.warmup) / max(1, cfg.max_steps - cfg.warmup))
    return cfg.lr * (cfg.min_lr_frac + (1.0 - cfg.min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def make_optimizer(model: torch.nn.Module, cfg: RunConfig, fused: bool = False) -> torch.optim.AdamW:
    """AdamW with weight decay on >= 2-D parameters only (decision 10)."""
    params = list(model.parameters())
    decay = [p for p in params if p.ndim >= 2]
    plain = [p for p in params if p.ndim < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": plain, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas, fused=fused or None)


# ---------------------------------------------------------------------------
# the gate re-check (decision 8)
# ---------------------------------------------------------------------------

_ROW_KEYS = ("baseline", "group", "partition", "n_train", "n_test", "acc", "chance", "normalised", "ci_lo", "ci_hi",
             "n_classes", "overlap", "verdict", "failed", "exempt", "exempt_reason")


def _gate_key(cfg: RunConfig, fp: str, split_name: str) -> str:
    """Cache key of a gate re-check: everything its verdict depends on. ``fp`` covers the generator and split
    sources; the gate script (baselines, rule, aggregation) and the re-check's own code (``train/data.py``
    and ``gate_check``) are hashed here, so an edit to any of them is a cache miss, never a stale pass."""
    h = hashlib.sha256()
    h.update((D.ROOT / "scripts" / "tier0_gate.py").read_bytes())
    h.update(Path(D.__file__).read_bytes())
    h.update(inspect.getsource(gate_check).encode("utf-8"))
    src = h.hexdigest()
    blob = json.dumps([cfg.task, cfg.split, split_name, cfg.rung, cfg.effective_split_seed, cfg.quick, fp, src]
                      + ([cfg.corpus] if cfg.corpus else []))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def gate_check(cfg: RunConfig, get_records: Callable[[], list] | None = None) -> dict:
    """Re-run the gate's baselines on this run's train/test (gate subsample), with the gate's own stratification
    (``Split.by`` / ``by_windowed_only``), aggregation (``aggregate``) and verdict rule; returns the ``gate.json``
    dict (``passed`` is False if any gated row failed). A single split seed (the run's), so the 'mean over seeds'
    of the gate is the one seed's value. Cached by (task, split, rung, split seed, corpus fingerprint, gate source)."""
    if cfg.skip_gate:
        return {"skipped": True, "passed": None, "cached": False,
                "reason": "skip_gate=true (explicit smoke-run flag; requires quick=True)"}
    g = D.gate()
    name = D.corpus_name(cfg.task, cfg.corpus)
    corpus = g.CORPORA[name]
    split = next(s for s in corpus.splits if s.build == D.SPLITS[cfg.task, cfg.split])
    fp = D.split_fingerprint(cfg.task, cfg.quick, cfg.corpus)
    cache = out_root(cfg) / "_gate_cache" / f"{_gate_key(cfg, fp, split.name)}.json"
    if cache.exists():
        try:
            res = json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:  # a torn write from a crashed run: recompute
            res = None
        if isinstance(res, dict) and "passed" in res:
            res["cached"] = True
            return res

    t0 = time.time()
    records = get_records() if get_records else D.read_corpus(cfg.task, cfg.quick, corpus=cfg.corpus)[0]
    seed = cfg.effective_split_seed
    train, test = D.split_corpus(cfg.task, cfg.split, records, seed, cfg.quick, cfg.rung)
    train_g = D.gate_subsample(cfg.task, train, cfg.quick, cfg.corpus)
    test_g = D.gate_subsample(cfg.task, test, cfg.quick, cfg.corpus)
    min_test = g.QUICK_MIN_TEST if cfg.quick else g.MIN_TEST
    results = []
    for b in g.BASELINES:
        by = () if split.by_windowed_only and b not in g.WINDOWED else split.by
        rows = run_baselines(train_g, test_g, seed=seed, exempt=not corpus.gated, by=by, min_test=min_test,
                             baselines=[b])
        for row in rows:
            row["partition"] = "" if "rung" in split.by else (f"rung {cfg.rung}" if cfg.rung else "")
        results.append({"corpus": name, "split": split.name, "baseline": b, "seed": seed, "rows": rows})
    agg = g.aggregate(results, min_test)[(name, split.name)]
    rows = []
    for r in agg:
        row = {k: r.get(k) for k in _ROW_KEYS}
        row["note"] = "; ".join(x for x in (g.row_note(corpus, split, r),
                                            "marginal: the interval reaches the gate" if g.marginal(r) else "") if x)
        rows.append(row)
    failing = [r for r in rows if r["failed"]]
    out = {"skipped": False, "passed": not failing, "task": cfg.task, "corpus": name, "split": cfg.split,
           "rung": cfg.rung,
           "gate_split": split.name, "split_seed": seed, "quick": cfg.quick, "corpus_fingerprint": fp,
           "min_test": min_test, "gate_gain": g.GATE_GAIN, "n_train": len(train), "n_test": len(test),
           "n_train_gate": len(train_g), "n_test_gate": len(test_g), "seconds": round(time.time() - t0, 1),
           "rows": rows, "failing": failing, "cached": False}
    out = _clean(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    _dump(cache, out)
    return out


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


def _subset(enc: D.Encoded, idx: torch.Tensor) -> D.Encoded:
    return D.Encoded(enc.ids[idx], enc.lengths[idx], enc.sep[idx], enc.labels[idx], enc.depth[idx],
                     [enc.record_ids[i] for i in idx.tolist()], None if enc.level is None else enc.level[idx])


def curriculum_stream(enc: D.Encoded, answer_ids: torch.Tensor, batch_size: int, seed: int, stage: int):
    """The training stream of a curriculum stage: endless shuffled batches of the rows with ``level <= stage``
    (cumulative, so earlier stages stay in the mix), seeded by the run seed and the stage."""
    rows = torch.nonzero(enc.level <= stage).flatten()
    if len(rows) < batch_size:
        raise ValueError(f"curriculum stage {stage} has {len(rows)} training items, fewer than batch_size={batch_size}")
    return D.batch_stream(_subset(enc, rows), answer_ids, batch_size, seed=seed * 1_009 + stage)


@torch.no_grad()
def probs_by_iter(model: torch.nn.Module, enc: D.Encoded, answer_ids: torch.Tensor, device) -> torch.Tensor:
    """Answer-token probabilities ``[T, N, C]`` on CPU (T = 1 for the fixed arm, ``T_max`` for the looped arm),
    from a softmax over the answer tokens only. Items are scored in order, padded per batch."""
    was_training = model.training
    model.eval()
    chunks = []
    for batch in D.iter_batches(enc, answer_ids, EVAL_BS):
        batch = batch.to(device)
        out = model(batch.ids, batch.pad_mask, batch.sep)
        logits = out.iter_logits if out.iter_logits is not None else out.logits[None]
        chunks.append(answer_probs(logits, batch.answer_ids).cpu())
    model.train(was_training)
    return torch.cat(chunks, dim=1)


def random_offsets(lengths: torch.Tensor, max_len: int, gen: torch.Generator) -> torch.Tensor:
    """T1-D12: a start position per row, uniform over the starts that keep the row's real tokens in the table."""
    room = (max_len - lengths).clamp_min(0) + 1
    return (torch.rand(len(room), generator=gen) * room).long().clamp_max(room - 1)


def _strata(task: str) -> dict:
    """Test strata per task: ``eval_depth`` for evaluate; ``k`` and ``rung`` for compose; the affected count, the
    party count, the twin kind and the answer for good."""
    if task == "evaluate":
        return {"eval_depth": eval_depth}
    if task == "good":
        return {"n_affected": "n_affected", "n_parties": "n_parties", "kind": "kind", "target": lambda r: r["target"]}
    return {"k": "k", "rung": "rung"}


FIT_FIELDS = ("depth_parallel", "steps_sequential")
TASK_FIT_FIELDS = {"good": ("n_affected",)}  # extra meta fields the looped arm's exit iteration is fitted against


def confusion(records: list[dict], preds: list[str]) -> dict:
    """``{answer: {prediction: count}}``, both in sorted order."""
    table: dict[str, dict[str, int]] = {}
    for r, p in zip(records, preds):
        row = table.setdefault(r["target"], {})
        row[p] = row.get(p, 0) + 1
    return {t: dict(sorted(row.items())) for t, row in sorted(table.items())}


def score(cfg: RunConfig, vocab: D.Vocab, probs: torch.Tensor, records: list[dict], tau: float | None,
          T_max: int) -> dict:
    """Test-style report for one side: accuracy with Wilson CI, by stratum, and for the looped arm the exit
    statistics and the iteration fits (exit iteration against ``depth_parallel`` and ``steps_sequential`` on the
    correctly solved items)."""
    labels = torch.tensor([vocab.label(r) for r in records])
    looped = cfg.arm == "looped"
    if looped:
        exit_iter, final, _ = kl_exit(probs, tau)
        pred = final.argmax(-1)
    else:
        pred = probs[-1].argmax(-1)
    preds = [vocab.answers[i] for i in pred.tolist()]
    overall = accuracy_by(records, preds, lambda r: "all")["all"]
    out = {"acc": overall["acc"], "n": overall["n"], "lo": overall["lo"], "hi": overall["hi"],
           "by": {name: accuracy_by(records, preds, f) for name, f in _strata(cfg.task).items()},
           "confusion": confusion(records, preds)}
    if looped:
        out["acc_tmax"] = (probs[-1].argmax(-1) == labels).float().mean().item()
        its = exit_iter.tolist()
        out["exit"] = exit_rate(its, T_max)
        out["exit_iter_hist"] = dict(sorted(Counter(its).items()))
        ok = [i for i, (p, y) in enumerate(zip(pred.tolist(), labels.tolist())) if p == y]
        # rho and the slope use every correctly solved item; only the bootstrap CI runs on a seeded subsample
        sub = sorted(random.Random(0).sample(ok, FIT_MAX_ITEMS)) if len(ok) > FIT_MAX_ITEMS else ok
        fit = {}
        for name in (*FIT_FIELDS, *TASK_FIT_FIELDS.get(cfg.task, ())):
            depth = lambda idx: [(records[i].get("meta") or {}).get(name) for i in idx]  # noqa: E731
            fit[name] = iteration_fit([its[i] for i in ok], depth(ok), n_boot=0 if sub is not ok else FIT_BOOT)
            if sub is not ok:
                ci = iteration_fit([its[i] for i in sub], depth(sub), n_boot=FIT_BOOT)
                fit[name].update(slope_lo=ci["slope_lo"], slope_hi=ci["slope_hi"])
        fit["n_correct"] = int((pred == labels).sum())
        fit["n_fit"] = len(ok)
        out["iteration_fit"] = fit
    return out


def _val_metrics(cfg, model, enc, answer_ids, device, stage: int | None = None) -> dict:
    probs = probs_by_iter(model, enc, answer_ids, device)
    correct = (probs[-1].argmax(-1) == enc.labels).float()
    m = {"val_acc": correct.mean().item(), "val_n": len(enc), "mean_exit_iter": None}
    if stage is not None:  # the curriculum's advance test: the same pass, items with level <= stage (T_max for arm 2)
        open_ = enc.level <= stage
        m.update(stage=stage, stage_val_acc=correct[open_].mean().item() if open_.any() else float("nan"))
    if cfg.arm == "looped":
        tau, table = tune_tau(probs, enc.labels, DEFAULT_GRID, TAU_TOL)
        row = next(r for r in table if r["tau"] == tau)
        m.update(tau=tau, val_acc_exit=row["accuracy"], mean_exit_iter=row["mean_exit_iter"],
                 exit_rate=row["exit_rate"])
    return m


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------


def train(cfg: RunConfig, device: str | torch.device = "cpu", log: Callable[[str], None] = print) -> Path:
    """Run ``cfg`` and return ``runs/<id>``; a run that already has ``done.json`` is skipped."""
    t_wall = time.time()
    fp = D.split_fingerprint(cfg.task, cfg.quick, cfg.corpus)
    rid = run_id(cfg, fp)
    run_dir = out_root(cfg) / rid
    if (run_dir / "done.json").exists():
        log(f"skipped: {run_dir} already has done.json")
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(f"# run_id: {rid}\n# corpus_fingerprint: {fp}\n" + cfg.to_yaml(),
                                         encoding="utf-8")
    for stale in ("done.json", "metrics.jsonl", "best.pt"):
        (run_dir / stale).unlink(missing_ok=True)
    device = torch.device(device)

    # the corpus is read once for the gate re-check (on a cache miss) and the splits, then dropped whole: only the
    # test sides' ids are kept while training, and their records are read back at the end (a full evaluate corpus
    # is ~1.9 GB of record dicts; keeping a third of them scattered pins most of the allocator's memory)
    records = D.read_corpus(cfg.task, cfg.quick, corpus=cfg.corpus)[0]
    gate = gate_check(cfg, lambda: records)
    _dump(run_dir / "gate.json", gate)
    if gate["skipped"]:
        log(f"gate re-check SKIPPED ({gate['reason']})")
    else:
        log(f"gate re-check: {'pass' if gate['passed'] else 'FAIL'} ({len(gate['rows'])} rows, "
            f"{gate['seconds']}s{', cached' if gate['cached'] else ''})")
        if not gate["passed"]:
            def f3(x):  # NaN rows (single-class or empty test sides) arrive as None
                return "n/a" if x is None else f"{x:.3f}"

            bad = "; ".join(f"{r['baseline']} [{r['group'] or 'all'}] acc={f3(r['acc'])} g={f3(r['normalised'])} "
                            f"{r['verdict']}" for r in gate["failing"][:6])
            raise GateFailure(f"{rid}: the split fails the gate, not training: {bad}")

    cur = cfg.curriculum
    data = D.load_task(cfg.task, cfg.split, cfg.effective_split_seed, cfg.quick, cfg.rung, corpus=cfg.corpus,
                       records=records, level_key=cur["key"] if cur else None)
    seed = cfg.effective_split_seed
    side_ids = {name: D.fresh_ids(D.split_corpus(cfg.task, name, records, seed, cfg.quick, cfg.rung)[1])
                for name in dict.fromkeys((cfg.split, *cfg.extra_tests))}
    del records
    gc.collect()
    if len(data.train) < cfg.batch_size:
        raise ValueError(f"train side has {len(data.train)} records, fewer than batch_size={cfg.batch_size}")
    torch.manual_seed(cfg.seed)
    mcfg = budget_config(cfg.arm, cfg.budget, len(data.vocab), data.max_len, T_max=cfg.T_max, **cfg.model)
    model = build_model(mcfg).to(device)
    counts = param_breakdown(model)
    _dump(run_dir / "params.json", {"arm": cfg.arm, "budget": cfg.budget, "total": counts["total"],
                                    "counts": counts, "model_config": asdict(mcfg)})
    data.vocab.save(run_dir / "vocab.json")
    log(f"{rid}: {cfg.arm} {cfg.budget} d={mcfg.d} params={counts['total']:,} on {cfg.task}/{cfg.split} "
        f"(train {len(data.train):,}, val {len(data.val):,}, test {len(data.test):,}, max_len {data.max_len}) "
        f"on {device}")

    torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
    torch.backends.cudnn.allow_tf32 = cfg.tf32
    opt = make_optimizer(model, cfg, fused=device.type == "cuda")
    answer_ids = data.answer_ids.to(device)
    stage = cur["start"] if cur else None
    stages = [{"k": stage, "entered": 0, "passed": None}] if cur else None

    def make_stream():
        if cur:
            return curriculum_stream(data.train, data.answer_ids, cfg.batch_size, cfg.seed, stage)
        return data.stream(cfg.batch_size, seed=cfg.seed)

    stream = make_stream()
    gen = torch.Generator().manual_seed(cfg.seed + 1)  # the looped arm's T draws
    off_gen = torch.Generator().manual_seed(cfg.seed + 2) if cfg.pos_offset else None  # T1-D12 start positions
    n_val = len(data.val)
    val_idx = (torch.randperm(n_val, generator=torch.Generator().manual_seed(cfg.seed))[:cfg.val_max].sort().values
               if n_val > cfg.val_max else torch.arange(n_val))
    val_enc = _subset(data.val, val_idx)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    best_acc, best_step, stop_reason = -1.0, 0, "max_steps"
    progress_step = 0  # the last eval with a new best, or (curriculum) a stage passed: patience counts from here
    loss_sum, loss_n, train_time, seg = torch.zeros((), device=device), 0, 0.0, time.perf_counter()
    metrics = (run_dir / "metrics.jsonl").open("w", encoding="utf-8")
    model.train()
    step = 0
    for step in range(1, cfg.max_steps + 1):
        lr = lr_at(step - 1, cfg)
        for grp in opt.param_groups:
            grp["lr"] = lr
        batch = next(stream)
        kw = {"generator": gen} if cfg.arm == "looped" else {}
        if off_gen is not None:
            kw["pos_offset"] = random_offsets(batch.sep + 1, model.cfg.max_len, off_gen).to(device)
        batch = batch.to(device)
        out = model(batch.ids, batch.pad_mask, batch.sep, **kw)
        loss = F.cross_entropy(out.logits[:, batch.answer_ids].float(), batch.labels)  # answer tokens only
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        loss_sum += loss.detach()
        loss_n += 1
        if step % cfg.eval_every and step != cfg.max_steps:
            continue
        sync()
        now = time.perf_counter()
        train_time += now - seg
        train_loss = loss_sum.item() / loss_n
        loss_sum.zero_()
        loss_n = 0
        diverged = not math.isfinite(train_loss)
        t_eval = time.perf_counter()
        m = _val_metrics(cfg, model, val_enc, answer_ids, device, stage)
        eval_s = time.perf_counter() - t_eval
        improved = not diverged and m["val_acc"] > best_acc
        passed = bool(cur) and not diverged and stages[-1]["passed"] is None and m["stage_val_acc"] >= cur["threshold"]
        if passed:  # at most one advance per eval (decision 3)
            stages[-1]["passed"] = step
            if stage < cur["stop"]:
                stage += 1
                stages.append({"k": stage, "entered": step, "passed": None})
                stream = make_stream()
        if improved or passed:
            progress_step = step
        if improved:
            best_acc, best_step = m["val_acc"], step
            tmp = run_dir / "best.pt.tmp"
            torch.save({"model": model.state_dict(), "step": step, "val_acc": best_acc, "model_config": asdict(mcfg),
                        "run_id": rid}, tmp)
            tmp.replace(run_dir / "best.pt")
        line = {"step": step, "lr": lr, "train_loss": train_loss, **m, "best": improved,
                "train_s": round(train_time, 2), "steps_per_s": round(step / max(train_time, 1e-9), 2),
                "eval_s": round(eval_s, 2)}  # this periodic eval's own time (task 9's max-steps arithmetic)
        metrics.write(json.dumps(_clean(line), ensure_ascii=False, allow_nan=False) + "\n")
        metrics.flush()
        log(f"step {step:>7} loss {train_loss:.4f} val {m['val_acc']:.4f}"
            + (f" exit@{m['tau']:g} {m['mean_exit_iter']:.2f}" if cfg.arm == "looped" else "")
            + f" lr {lr:.2e} {line['steps_per_s']} it/s" + (" *" if improved else ""))
        if diverged:
            stop_reason = "diverged"
            break
        if cfg.patience > 0 and step - progress_step >= cfg.patience:
            stop_reason = "early_stop"
            break
        seg = time.perf_counter()
    metrics.close()
    sync()
    if not (run_dir / "best.pt").exists():
        raise RuntimeError(f"{rid}: no valid checkpoint was saved (diverged before the first eval?)")

    # ---- best checkpoint on test
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    looped = cfg.arm == "looped"
    tau, table, fallback = None, None, None
    if looped:
        vp = probs_by_iter(model, data.val, answer_ids, device)
        tau, table = tune_tau(vp, data.val.labels, DEFAULT_GRID, TAU_TOL)
        fallback = not any(r["within_tol"] for r in table)  # no tau within tolerance: the smallest was returned
        log(f"tau = {tau:g}" + (" (FALLBACK: no tau within tolerance of the T_max accuracy)" if fallback else ""))

    def report(enc: D.Encoded, recs: list[dict]) -> dict:
        assert [r["id"] for r in recs] == enc.record_ids, "record order differs from the encoded side"
        return score(cfg, data.vocab, probs_by_iter(model, enc, answer_ids, device), recs, tau, cfg.T_max)

    by_id = D.read_records_by_id(cfg.task, cfg.quick, set().union(*side_ids.values()), corpus=cfg.corpus)
    test = report(data.test, [by_id[i] for i in side_ids[cfg.split]])
    extra = {}
    for name in cfg.extra_tests:
        recs = [by_id[i] for i in side_ids[name]]
        extra[name] = report(D.encode_records(recs, data.vocab, data.max_len), recs)
    log(f"test acc {test['acc']:.4f} (n={test['n']})" + "".join(f"; {k} {v['acc']:.4f}" for k, v in extra.items()))

    done = {"run_id": rid, "arm": cfg.arm, "budget": cfg.budget, "task": cfg.task, "corpus": cfg.corpus or cfg.task,
            "split": cfg.split,
            "rung": cfg.rung, "seed": cfg.seed, "split_seed": seed, "quick": cfg.quick,
            "corpus_fingerprint": fp, "params": counts["total"], "d": mcfg.d, "device": str(device),
            "torch": torch.__version__, "steps": step, "best_step": best_step, "best_val_acc": best_acc,
            "stop_reason": stop_reason, "early_stopped": stop_reason == "early_stop",
            "steps_per_s": step / max(train_time, 1e-9), "train_time_s": train_time,
            "wall_s": time.time() - t_wall,
            "n_train": len(data.train), "n_val": len(data.val), "n_test": len(data.test),
            "gate": {k: gate.get(k) for k in ("skipped", "passed", "cached", "seconds", "reason")},
            "test": test, "extra_tests": extra}
    if looped:
        done.update(T_max=cfg.T_max, tau=tau, tau_tol=TAU_TOL, tau_grid=list(DEFAULT_GRID), tau_table=table,
                    tau_fallback=fallback)
    if cur:
        done["curriculum"] = {**cur, "stages": stages, "final_stage": stage,
                              "k_reached": max((s["k"] for s in stages if s["passed"] is not None), default=0)}
    _dump(run_dir / "done.json", done)
    return run_dir


def load_run(run_dir: str | Path, device: str | torch.device = "cpu") -> tuple[RunConfig, D.Vocab, torch.nn.Module]:
    """``(cfg, vocab, model)`` of a run, rebuilt from ``config.yaml``, ``vocab.json`` and ``best.pt`` (the
    best-validation weights, in eval mode). For the report and ``probes.activations.capture_residuals``:
    ``encode_fn = vocab.encode``, ``answer_ids = (vocab.index["0"], vocab.index["1"])``, ``pad_id = vocab.pad_id``."""
    from latent_logic.models.config import ModelConfig

    run_dir = Path(run_dir)
    cfg = RunConfig.from_yaml(run_dir / "config.yaml")
    vocab = D.Vocab.load(run_dir / "vocab.json")
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model = build_model(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return cfg, vocab, model
