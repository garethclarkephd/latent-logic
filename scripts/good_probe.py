"""Task ``good`` on pretrained open-weights models: the run (docs/plans/2026-11-14-good-large-model.md task 5).

    .venv\\Scripts\\python scripts/good_probe.py --dry-run
    .venv\\Scripts\\python scripts/good_probe.py                       # every cell, resumable
    .venv\\Scripts\\python scripts/good_probe.py --models qwen2.5-1.5b-base --limit 40 --out-dir runs/good_probe_smoke

No training and no generated text: one forward pass per item, the answer read from the next-token probabilities
(``good_probe.score``). A cell is a checkpoint, an arm (``raw``: the plain prompt; ``chat``: the same prompt through
the tuned checkpoint's own chat template), a condition (``told``, ``shown``, ``asked``) and a rendering
(``symbolic``, ``plain``; ``asked`` is plain only). Each cell writes ``<out-dir>/<cell>/scores.jsonl`` and
``done.json`` and is skipped when ``done.json`` exists. The cell's directory name ends in a key over the pinned
revision, the precision, the sample, the examples and the prompt code, so a change in any of them is a new cell.

The sample (2,400 items, whole twin pairs) and the pool of prompt examples are drawn once from the gate corpus of
``good`` and written to ``data/good_probe/``. When every cell is done the manifest
``docs/results/good-large-runs.json`` is written; ``scripts/good_probe_report.py`` reads it. Checkpoints come from
``docs/results/good-large-models.json`` (``scripts/good_probe_models.py``), one loaded at a time.
"""

from __future__ import annotations

import argparse
import hashlib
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
from good_probe.models import BY_KEY, MODELS  # noqa: E402

CARDS = ROOT / "docs" / "results" / "good-large-models.json"
MANIFEST = ROOT / "docs" / "results" / "good-large-runs.json"
DATA = ROOT / "data" / "good_probe"
OUT = ROOT / "runs" / "good_probe"
GRID = (("told", "plain"), ("told", "symbolic"), ("shown", "plain"), ("shown", "symbolic"), ("asked", "plain"))
PAIRS_PER_KIND, SHOT_PAIRS_PER_KIND, SEED = 300, 50, 0
TOKEN_BUDGET = {"fp16": 6_000, "4bit": 3_000}  # prompt tokens per batch: small, the GPU is shared with training
CHARS_PER_TOKEN = 2.5  # a low estimate, so the batch size errs small


def prompt_fingerprint() -> str:
    h = hashlib.sha256()
    for mod in (PR, SC):
        h.update(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def load_sample(data_dir: Path = DATA, records=None) -> tuple[list[dict], list[dict], dict]:
    """``(sample, shots, meta)`` from ``data_dir``, drawn from the gate corpus and written there on first use."""
    meta_path = data_dir / "sample.meta.json"
    if not meta_path.exists():
        if records is None:
            from latent_logic.train import data as D

            records, _ = D.read_corpus("good")
        sample, shots = S.draw(records, PAIRS_PER_KIND, SHOT_PAIRS_PER_KIND, SEED)
        data_dir.mkdir(parents=True, exist_ok=True)
        for name, rs in (("sample", sample), ("shots", shots)):
            (data_dir / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs),
                                                    encoding="utf-8", newline="\n")
        meta = {"sample": S.fingerprint(sample), "shots": S.fingerprint(shots), "n": len(sample),
                "pairs_per_kind": PAIRS_PER_KIND, "shot_pairs_per_kind": SHOT_PAIRS_PER_KIND, "seed": SEED}
        meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    read = lambda name: [json.loads(ln) for ln in (data_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]  # noqa: E731
    sample, shots = read("sample"), read("shots")
    if (S.fingerprint(sample), S.fingerprint(shots)) != (meta["sample"], meta["shots"]):
        raise RuntimeError(f"{data_dir}: the sample or the examples differ from their recorded fingerprints")
    return sample, shots, meta


def cells(cards: dict, meta: dict, models: list[str] | None = None, limit: int | None = None) -> list[dict]:
    """Every cell in run order: per checkpoint, ``raw`` then (tuned only) ``chat``, over ``GRID``."""
    out, pfp = [], prompt_fingerprint()
    for m in MODELS:
        if models and m["key"] not in models:
            continue
        card = cards[m["key"]]
        for arm in ("raw", "chat") if m["tuned"] else ("raw",):
            for condition, style in GRID:
                c = {"model": m["key"], "repo": m["repo"], "revision": card["revision"], "precision": m["precision"],
                     "tuned": m["tuned"], "size": m["size"], "family": m["family"], "arm": arm,
                     "condition": condition, "style": style, "sample": meta["sample"], "shots": meta["shots"],
                     "prompts": pfp, "limit": limit}
                key = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10]
                out.append({**c, "key": key, "dir": f"{m['key']}-{arm}-{condition}-{style}-{key}"})
    return out


def build_prompts(cell: dict, sample: list[dict], shots: list[dict], tokenizer=None) -> list[str]:
    out = []
    for r in sample:
        ex = S.shots_for(r, shots) if cell["condition"] == "shown" else ()
        text = PR.build(r, cell["condition"], cell["style"], ex)
        if cell["arm"] == "chat":
            text = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                 add_generation_prompt=True)
        out.append(text)
    return out


def load_model(cell: dict, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(cell["repo"], revision=cell["revision"])
    kw = {"revision": cell["revision"], "device_map": device}
    if cell["precision"] == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(cell["repo"], **kw)
    model.eval()
    return tok, model


def run_cell(cell: dict, tok, model, sample: list[dict], shots: list[dict], out: Path, device: str, log) -> dict:
    import torch
    import transformers

    items = sample[: cell["limit"]] if cell["limit"] else sample
    prompts = build_prompts(cell, items, shots, tok)
    answers = PR.answers_of(cell["condition"])
    bs = max(1, min(32, int(TOKEN_BUDGET[cell["precision"]] // (max(map(len, prompts)) / CHARS_PER_TOKEN))))
    t0 = time.time()
    rows = SC.answer_probs(model, tok, prompts, answers, bs, device,
                           progress=lambda i, n: log(f"  {cell['dir']}: {i}/{n}") if i % (bs * 50) < bs else None)
    d = out / cell["dir"]
    d.mkdir(parents=True, exist_ok=True)
    with (d / "scores.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r, row in zip(items, rows):
            f.write(json.dumps({"id": r["id"], "target": r["target"], "label": PR.label(r, cell["condition"]),
                                **row}) + "\n")
    hit = sum(row["answer"] == PR.label(r, cell["condition"]) for r, row in zip(items, rows))
    done = {**cell, "n": len(items), "acc": hit / len(items), "mass_mean": sum(r["mass"] for r in rows) / len(rows),
            "batch_size": bs, "seconds": round(time.time() - t0, 1), "example_prompt": prompts[0],
            "torch": torch.__version__, "transformers": transformers.__version__, "device": device}
    (d / "done.json").write_text(json.dumps(done, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return done


def freeze(plan: list[dict], out: Path, manifest: Path, meta: dict) -> None:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    body = {"name": "good-large", "commit": commit, "sample": meta, "prompts": prompt_fingerprint(),
            "cells": {c["dir"]: {k: v for k, v in c.items() if k != "dir"} for c in plan}}
    manifest.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", choices=sorted(BY_KEY))
    ap.add_argument("--limit", type=int, help="the first N items only (a smoke run; its cells have their own keys)")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--cards", type=Path, default=CARDS)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    def log(msg: str) -> None:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)

    sample, shots, meta = load_sample(args.data_dir)
    plan = cells(json.loads(args.cards.read_text(encoding="utf-8")), meta, args.models, args.limit)
    pending = [c for c in plan if not (args.out_dir / c["dir"] / "done.json").exists()]
    log(f"{len(plan)} cells, {len(pending)} pending; sample {meta['sample']} ({meta['n']} items)")
    if args.dry_run:
        for c in pending:
            print(f"  {c['dir']}")
        return 0
    for key in dict.fromkeys(c["model"] for c in pending):
        mine = [c for c in pending if c["model"] == key]
        log(f"loading {mine[0]['repo']} ({mine[0]['precision']})")
        tok, model = load_model(mine[0], args.device)
        for c in mine:
            done = run_cell(c, tok, model, sample, shots, args.out_dir, args.device, log)
            log(f"{c['dir']}: acc {done['acc']:.4f} (n={done['n']}), answer mass {done['mass_mean']:.3f}, "
                f"{done['seconds']:.0f}s, batch {done['batch_size']}")
        del model
        import torch

        torch.cuda.empty_cache()
    if not args.models and not args.limit:
        freeze(plan, args.out_dir, args.manifest, meta)
        log(f"all cells done; manifest {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
