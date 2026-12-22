"""Task ``good`` on pretrained models with written working: the run (docs/plans/2026-11-21-good-working.md task 3).

    .venv\\Scripts\\python scripts/good_probe_working.py --dry-run
    .venv\\Scripts\\python scripts/good_probe_working.py                 # the 12 cells, resumable
    .venv\\Scripts\\python scripts/good_probe_working.py --models qwen2.5-1.5b-base --limit 20 \\
        --out-dir runs/good_probe_working_smoke --min-free-gb 4          # the timing smoke

Two steps per item (``good_probe.working``): the model writes its party-by-party comparison (greedy, at most 320
new tokens), then the answer is read from the next-token probabilities after the first-pass answer cue
(``good_probe.score``). Items: the first 150 twin pairs of each kind in the first-pass sample, 1,200 items, plain
rendering. A cell is a checkpoint, an arm (``raw``: the text ends in ``Working:`` and the model continues;
``chat``: the tuned checkpoint gets the instruction as a user turn and writes the working as its own) and a
condition (``told``, ``asked``). Each cell writes ``<out-dir>/<cell>/scores.jsonl`` (with every working) and
``done.json`` and is skipped when ``done.json`` exists. The log lines give timing only, never a score.

Before a checkpoint is loaded the runner reads the GPU's free memory and waits while it is under ``--min-free-gb``
(8 by default): on 2026-11-14 a scoring run beside training over-filled the 12 GB and both crawled. ``--after JOB``
also waits for a ``scripts/detach.ps1`` job to end, since a training queue frees the GPU between runs. When every cell
is done the manifest ``docs/results/good-working-runs.json`` is written; ``scripts/good_probe_working_report.py``
reads it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from good_probe import prompts as PR  # noqa: E402
from good_probe import sample as S  # noqa: E402
from good_probe import score as SC  # noqa: E402
from good_probe import working as W  # noqa: E402
from good_probe.models import BY_KEY, MODELS  # noqa: E402


def _load(name: str, file: str):
    """A script as a module. ``scripts/good_probe.py`` shares its name with the package, so it gets another."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("good_probe_run", "good_probe.py")  # the first pass: its sample, its model loader, its token budget for the answer step

MANIFEST = ROOT / "docs" / "results" / "good-working-runs.json"
OUT = ROOT / "runs" / "good_probe_working"
PAIRS_PER_KIND = 150
MIN_FREE_GB = 8.0
BATCH = {"fp16": 16, "4bit": 8}  # prompts generated at once


def subsample(sample: list[dict], pairs_per_kind: int = PAIRS_PER_KIND) -> list[dict]:
    """The first ``pairs_per_kind`` twin pairs of each kind, in the sample's order, twins kept together."""
    count: dict[str, int] = {}
    keep: set[str] = set()
    for r in sample:
        pid, kind = r["meta"]["pair_id"], r["meta"]["kind"]
        if pid not in keep and count.get(kind, 0) < pairs_per_kind:
            keep.add(pid)
            count[kind] = count.get(kind, 0) + 1
    short = [k for k in S.KINDS if count.get(k, 0) < pairs_per_kind]
    if short:
        raise ValueError(f"the sample has fewer than {pairs_per_kind} pairs of kind(s) {short}")
    return [r for r in sample if r["meta"]["pair_id"] in keep]


def code_fingerprint() -> str:
    h = hashlib.sha256()
    for mod in (W, PR, SC):
        h.update(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def cells(cards: dict, sample_fp: str, models: list[str] | None = None, limit: int | None = None) -> list[dict]:
    """Every cell in run order: per checkpoint, ``raw`` then (tuned only) ``chat``, over ``told`` and ``asked``."""
    out, cfp = [], code_fingerprint()
    for m in MODELS:
        if models and m["key"] not in models:
            continue
        for arm in ("raw", "chat") if m["tuned"] else ("raw",):
            for condition in W.CONDITIONS:
                c = {"model": m["key"], "repo": m["repo"], "revision": cards[m["key"]]["revision"],
                     "precision": m["precision"], "tuned": m["tuned"], "size": m["size"], "family": m["family"],
                     "arm": arm, "condition": condition, "style": "plain", "sample": sample_fp, "code": cfp,
                     "max_new_tokens": W.MAX_NEW_TOKENS, "limit": limit}
                key = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10]
                out.append({**c, "key": key, "dir": f"{m['key']}-{arm}-{condition}-{key}"})
    return out


def prefixes(cell: dict, items: list[dict], tokenizer=None) -> list[str]:
    """The text each working is generated from."""
    if cell["arm"] == "raw":
        return [W.working_prompt(r, cell["condition"]) for r in items]
    return [tokenizer.apply_chat_template(
        [{"role": "user", "content": W.working_prompt(r, cell["condition"], chat=True)}],
        tokenize=False, add_generation_prompt=True) for r in items]


def free_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, check=True).stdout.decode("ascii", "replace").splitlines()[0]
    used, total = (float(x) for x in out.split(","))
    return (total - used) / 1024


def wait_for_gpu(min_free: float, log, poll: float = 120.0, free=free_gb, sleep=time.sleep) -> float:
    """Block while the GPU has less than ``min_free`` GB free; returns the free memory it went ahead with."""
    told = False
    while True:
        f = free()
        if f >= min_free:
            return f
        if not told:
            log(f"waiting: {f:.1f} GB of GPU memory free, {min_free:g} needed")
            told = True
        sleep(poll)


def job_running(name: str) -> bool:
    """Is the standalone job ``name`` (``scripts/detach.ps1``) still alive: its pid exists and is a ``cmd.exe``."""
    pid_file = ROOT / "runs" / "_detached" / f"{name}.pid"
    if not pid_file.exists():
        return False
    pid = pid_file.read_text(encoding="ascii", errors="replace").strip().lstrip("﻿")
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                         capture_output=True).stdout.decode("ascii", "replace").lower()
    return f'"{pid}"' in out and "cmd.exe" in out


def wait_for_job(name: str, log, poll: float = 120.0, running=job_running, sleep=time.sleep) -> None:
    """Block until the standalone job ``name`` has ended. A training queue leaves the GPU almost empty for a few
    minutes between two runs, so free memory alone would let a checkpoint load beside it."""
    told = False
    while running(name):
        if not told:
            log(f"waiting for the job {name} to end")
            told = True
        sleep(poll)


def run_cell(cell: dict, tok, model, items: list[dict], out: Path, device: str, log) -> dict:
    import torch
    import transformers

    items = items[: cell["limit"]] if cell["limit"] else items
    pre = prefixes(cell, items, tok)
    bs = BATCH[cell["precision"]]
    t0 = time.time()
    work = W.write_working(model, tok, pre, cell["max_new_tokens"], bs, device,
                           progress=lambda i, n: log(f"  {cell['dir']}: working {i}/{n}") if i % (bs * 10) < bs else None)
    t_work = time.time() - t0
    cut = [W.cut(w["text"]) for w in work]
    asks = [W.answer_prompt(p, c, cell["condition"]) for p, c in zip(pre, cut)]
    answer_bs = max(1, min(32, int(R.TOKEN_BUDGET[cell["precision"]] // (max(map(len, asks)) / R.CHARS_PER_TOKEN))))
    rows = SC.answer_probs(model, tok, asks, PR.answers_of(cell["condition"]), answer_bs, device)
    d = out / cell["dir"]
    d.mkdir(parents=True, exist_ok=True)
    with (d / "scores.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r, w, c, row in zip(items, work, cut, rows):
            f.write(json.dumps({"id": r["id"], "target": r["target"], "label": PR.label(r, cell["condition"]), **row,
                                "working": c, "working_raw": w["text"], "tokens": w["tokens"], "capped": w["capped"]},
                               ensure_ascii=False) + "\n")
    hit = sum(row["answer"] == PR.label(r, cell["condition"]) for r, row in zip(items, rows))
    tokens = sum(w["tokens"] for w in work)
    done = {**cell, "n": len(items), "acc": hit / len(items), "mass_mean": sum(r["mass"] for r in rows) / len(rows),
            "tokens_mean": tokens / len(items), "capped_share": sum(w["capped"] for w in work) / len(items),
            "tokens_per_s": round(tokens / t_work, 1) if t_work else None, "batch_size": bs,
            "seconds": round(time.time() - t0, 1), "example_prompt": pre[0], "example_answer_prompt": asks[0],
            "torch": torch.__version__, "transformers": transformers.__version__, "device": device}
    (d / "done.json").write_text(json.dumps(done, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return done


def freeze(plan: list[dict], manifest: Path, sample_meta: dict) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True).stdout.decode().strip()
    body = {"name": "good-working", "commit": commit, "sample": sample_meta, "code": code_fingerprint(),
            "cells": {c["dir"]: {k: v for k, v in c.items() if k != "dir"} for c in plan}}
    manifest.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", choices=sorted(BY_KEY))
    ap.add_argument("--limit", type=int, help="the first N items only (a smoke run; its cells have their own keys)")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--data-dir", type=Path, default=R.DATA)
    ap.add_argument("--cards", type=Path, default=R.CARDS)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    ap.add_argument("--after", metavar="JOB", help="start only when this scripts/detach.ps1 job has ended")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    def log(msg: str) -> None:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)

    sample, _, first = R.load_sample(args.data_dir)
    items = subsample(sample)
    meta = {"sample": S.fingerprint(items), "n": len(items), "pairs_per_kind": PAIRS_PER_KIND,
            "from": first["sample"]}
    plan = cells(json.loads(args.cards.read_text(encoding="utf-8")), meta["sample"], args.models, args.limit)
    pending = [c for c in plan if not (args.out_dir / c["dir"] / "done.json").exists()]
    log(f"{len(plan)} cells, {len(pending)} pending; sample {meta['sample']} ({meta['n']} items)")
    if args.dry_run:
        for c in pending:
            print(f"  {c['dir']}")
        return 0
    for key in dict.fromkeys(c["model"] for c in pending):
        mine = [c for c in pending if c["model"] == key]
        if args.after:
            wait_for_job(args.after, log)
        free = wait_for_gpu(args.min_free_gb, log)
        log(f"loading {mine[0]['repo']} ({mine[0]['precision']}); {free:.1f} GB of GPU memory free")
        tok, model = R.load_model(mine[0], args.device)
        for c in mine:
            done = run_cell(c, tok, model, items, args.out_dir, args.device, log)
            log(f"{c['dir']}: n={done['n']}, {done['tokens_mean']:.0f} tokens of working an item, "
                f"{done['tokens_per_s']} tokens/s, capped {done['capped_share']:.2f}, {done['seconds']:.0f}s")
        del model
        import torch

        torch.cuda.empty_cache()
    if not args.models and not args.limit:
        freeze(plan, args.manifest, meta)
        log(f"all cells done; manifest {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
