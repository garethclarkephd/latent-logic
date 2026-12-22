"""Tier 1 acceptance checks (plan task 7): design review acceptance 5 and 7, EXP-1 7.8, EXP-2 7.8.

``test_overfit_512_at_50k``: arms 1 and 2 at the 50K budget memorise 512 train records of ``evaluate`` fh and
of compose Z2 (100% train accuracy; Z2 stands in for EXP-2 7.8's S5, which is Tier 2). The loop is a small
in-test one over a 512-record subset of the real ``load_task`` data (the gate's corpus and split, the real
vocabulary and batches), using the production pieces of ``train.loop`` (``make_optimizer``, ``lr_at``,
``probs_by_iter``), the real ``build_model``/``budget_config``, and the production loss (cross-entropy over the
answer tokens only). ``train.loop.train`` cannot be pointed at a 512-record subset without a hook, so its
outer shell (gate check, checkpoints, early stopping) is not exercised here. Arm 2 is scored at ``T_max`` in
eval mode. The quick corpora are used (compose Z2 is still Z2); the threshold is exact, never loosened.

``test_exit_fires_before_t_max``: reads the pilot's arm 2, 50K, ``evaluate`` fh run directory written by plan
task 9 (``runs/*/config.yaml`` + ``done.json``) and asserts the convergence exit fired before ``T_max`` on at
least 95% of test items. It skips with a reason when no such run exists (the pilot runs on another machine).
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from latent_logic.models.build import budget_config, build_model  # noqa: E402
from latent_logic.train import data as D  # noqa: E402
from latent_logic.train import loop  # noqa: E402
from latent_logic.train.config import RunConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_TRAIN = 512
BUDGET = "50K"
LR = 2e-3
MAX_STEPS = 5_000
CHECK_EVERY = 100
EXIT_MIN_RATE = 0.95

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

CELLS = [
    pytest.param("evaluate", "fh", None, id="evaluate-fh"),
    pytest.param("compose", "id", "Z2", id="compose-Z2"),
]
ARMS = [pytest.param("fixed", id="arm1"), pytest.param("looped", id="arm2")]


def _subset(enc: D.Encoded, idx: list[int]) -> D.Encoded:
    t = torch.tensor(idx)
    return D.Encoded(enc.ids[t], enc.lengths[t], enc.sep[t], enc.labels[t], enc.depth[t],
                     [enc.record_ids[i] for i in idx])


def overfit(task: str, split: str, rung: str | None, arm: str, *, device: str = "cuda",
            max_steps: int = MAX_STEPS, seed: int = 0, log=None) -> dict:
    """Train on 512 train records until train accuracy (eval mode, ``T_max`` for arm 2) is 100%.

    Returns ``{"reached", "steps", "curve" [(step, loss, acc)], "wall_s", "final_loss", "params"}``.
    """
    data = D.load_task(task, split, seed=seed, quick=True, rung=rung)
    assert len(data.train) >= N_TRAIN, f"quick {task}/{rung or split} train side has only {len(data.train)} records"
    idx = sorted(random.Random(seed).sample(range(len(data.train)), N_TRAIN))
    train = _subset(data.train, idx)
    cfg = RunConfig(task=task, split=split, rung=rung, quick=True, arm=arm, budget=BUDGET, seed=seed, lr=LR,
                    max_steps=max_steps, batch_size=256, warmup=200)
    torch.manual_seed(seed)
    mcfg = budget_config(arm, BUDGET, len(data.vocab), data.max_len, T_max=cfg.T_max)
    dev = torch.device(device)
    model = build_model(mcfg).to(dev)
    opt = loop.make_optimizer(model, cfg, fused=dev.type == "cuda")
    answer_ids = data.answer_ids.to(dev)
    stream = D.batch_stream(train, data.answer_ids, cfg.batch_size, seed=seed)
    gen = torch.Generator().manual_seed(seed + 1)  # arm 2's T draws

    def sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize()

    curve, loss_sum, loss_n, reached, step = [], 0.0, 0, False, 0
    t0 = time.perf_counter()
    model.train()
    for step in range(1, max_steps + 1):
        for g in opt.param_groups:
            g["lr"] = loop.lr_at(step - 1, cfg)
        batch = next(stream).to(dev)
        kw = {"generator": gen} if arm == "looped" else {}
        out = model(batch.ids, batch.pad_mask, batch.sep, **kw)
        loss = torch.nn.functional.cross_entropy(out.logits[:, batch.answer_ids].float(), batch.labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss_sum += loss.item()
        loss_n += 1
        if step % CHECK_EVERY:
            continue
        probs = loop.probs_by_iter(model, train, answer_ids, dev)  # eval mode; arm 2: [T_max, N, C]
        acc = (probs[-1].argmax(-1) == train.labels).float().mean().item()
        curve.append((step, loss_sum / loss_n, acc))
        if log:
            log(f"  step {step:>5} loss {loss_sum / loss_n:.4f} train acc {acc:.4f}")
        loss_sum, loss_n = 0.0, 0
        if acc == 1.0:
            reached = True
            break
    sync()
    # loss on the full train set in eval mode (the training-time loss is a noisy per-batch, sampled-T average)
    probs = loop.probs_by_iter(model, train, answer_ids, dev)
    final_loss = -probs[-1].gather(1, train.labels[:, None]).clamp_min(1e-12).log().mean().item()
    return {"reached": reached, "steps": step, "curve": curve, "wall_s": time.perf_counter() - t0,
            "final_loss": final_loss, "params": sum(p.numel() for p in model.parameters()),
            "d": mcfg.d, "max_len": data.max_len}


@pytest.mark.gpu
@needs_cuda
@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("task,split,rung", CELLS)
def test_overfit_512_at_50k(task, split, rung, arm):
    res = overfit(task, split, rung, arm)
    summary = (f"{arm} {task}/{rung or split} at {BUDGET} (params {res['params']:,}, d={res['d']}): "
               f"{'100%' if res['reached'] else 'NOT 100%'} train accuracy after {res['steps']} steps, "
               f"{res['wall_s']:.0f}s, final eval-mode loss {res['final_loss']:.4f}")
    print(summary)
    assert res["reached"], summary + "; curve (step, train loss, train acc): " + str(res["curve"][-10:])


# ---------------------------------------------------------------------------
# convergence exit on the pilot run (task 9)
# ---------------------------------------------------------------------------


def _pilot_runs(root: Path) -> list[tuple[Path, dict]]:
    """Run directories of the pilot's arm 2, 50K, ``evaluate`` fh cells (seeds 0 and 1, at the learning rate the
    queue picked) that have ``done.json``, read from the frozen manifest ``docs/results/tier1-pilot-runs.json``
    (run ids hash the code, so they are not recomputed). Before the manifest exists, ``runs/_pilot/plan.json``'s
    lr pick selects them from ``runs/*/config.yaml``. The other lr-grid runs are selection runs, not the pilot's
    arm 2 run, so they are left out."""
    manifest = root / "docs" / "results" / "tier1-pilot-runs.json"
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        found = []
        for rid, v in sorted(m["runs"].items()):
            c = v["config"]
            if v["stage"] != "pilot" or (c["arm"], c["budget"], c["task"], c["split"]) != ("looped", BUDGET, "evaluate", "fh"):
                continue
            done_path = root / "runs" / rid / "done.json"
            if done_path.exists():
                found.append((done_path.parent, json.loads(done_path.read_text(encoding="utf-8"))))
        return found
    plan = root / "runs" / "_pilot" / "plan.json"
    lr = (json.loads(plan.read_text(encoding="utf-8")).get("lr") or {}).get(f"looped/{BUDGET}") if plan.exists() else None
    if lr is None:
        return []
    found = []
    for cfg_path in sorted(root.glob("runs/*/config.yaml")):
        done_path = cfg_path.with_name("done.json")
        if not done_path.exists():
            continue
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if (cfg.get("arm"), cfg.get("budget"), cfg.get("task"), cfg.get("split")) != ("looped", BUDGET, "evaluate", "fh"):
            continue
        if cfg.get("quick") or RunConfig.from_dict(cfg).lr != lr:
            continue
        found.append((cfg_path.parent, json.loads(done_path.read_text(encoding="utf-8"))))
    return found


@pytest.mark.gpu
def test_exit_fires_before_t_max():
    runs = _pilot_runs(ROOT)
    if not runs:
        pytest.skip("no finished pilot run (arm looped, 50K, evaluate fh, full corpus, the lr picked in "
                    "runs/_pilot/plan.json) under runs/*/ with config.yaml and done.json; plan task 9 writes it")
    bad = []
    for run_dir, done in runs:
        ex = done["test"]["exit"]
        assert ex["n"] == done["test"]["n"], f"{run_dir.name}: exit stats are not over the whole test side"
        if not ex["rate"] >= EXIT_MIN_RATE:
            bad.append(f"{run_dir.name}: exit rate {ex['rate']:.4f} ({ex['n_early']}/{ex['n']}) at tau "
                       f"{done.get('tau')}, T_max {done.get('T_max')}")
    assert not bad, f"convergence exit fires before T_max on < {EXIT_MIN_RATE:.0%} of test items: " + "; ".join(bad)
