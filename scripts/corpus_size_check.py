"""Does the size of a corpus decide whether Z2 leaves chance at k = 1? (T1-D17, found while its runs were flat.)

``--run`` trains arm 1 for a few thousand steps through the real ``train()`` on a subset of ``compose_fixed_x4``, or on
``compose_fixed`` with ``--corpus``, the gate re-check stubbed since a subset is not a gate corpus. Output goes to
``runs/_size_check/<label>-s<seed>/``, not to a run the reports read. ``--labels`` checks the k = 1 training rows of both
corpora against a truth table written here, with no project logic code, and decodes them. ``--report`` renders every
finished check to ``docs/results/z2-fixed-x4-size-check.md``.

The T1-D18 opening probe (``docs/plans/2026-11-14-opening-probe.md``) runs on the same harness. ``--probe`` queues the
six cells of decision 1 by seeds 0-9 at 20,000 steps into ``runs/_opening_probe/<cell>-s<seed>/`` (resumable, a run with
``done.json`` is skipped; S and L first, then the anchor stop of decision 5 (i), then the other four cells) and writes
the manifest ``docs/results/z2-opening-probe-runs.json`` when it ends. ``--probe --report`` writes
``docs/results/z2-opening-probe.md``. Every run reads its filtered Z2 pool from ``runs/_opening_probe/_pools/``, written
once, and each metrics row also carries ``readout_gap`` and ``logit_gap_std`` (decision 5 (v)), added by a wrapper
around ``loop._val_metrics``; nothing under ``src/`` is edited.

    .venv\\Scripts\\python scripts/corpus_size_check.py --run half --seed 0
    .venv\\Scripts\\python scripts/corpus_size_check.py --run all --seed 0 --steps 1000 --batch-size 1024 --out-root runs/_opening_probe_smoke
    .venv\\Scripts\\python scripts/corpus_size_check.py --labels
    .venv\\Scripts\\python scripts/corpus_size_check.py --report
    .venv\\Scripts\\python scripts/corpus_size_check.py --probe --dry-run
    .venv\\Scripts\\python scripts/corpus_size_check.py --probe [--jobs 2]
    .venv\\Scripts\\python scripts/corpus_size_check.py --probe --report
    .venv\\Scripts\\python scripts/corpus_size_check.py --pair-check
    .venv\\Scripts\\python scripts/corpus_size_check.py --smoke
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT_ROOT = ROOT / "runs" / "_size_check"
REPORT = ROOT / "docs" / "results" / "z2-fixed-x4-size-check.md"
CONFIG = ROOT / "configs" / "fixed_x4" / "curriculum-compose-id-Z2-fixed-107K.yaml"
LEFT_CHANCE = 0.60  # stage validation at or above this counts as having left chance; a stuck run reads 0.48-0.52

# ---- T1-D18 opening probe
PROBE_ROOT = ROOT / "runs" / "_opening_probe"
POOL_DIR = PROBE_ROOT / "_pools"
PROBE_REPORT = ROOT / "docs" / "results" / "z2-opening-probe.md"
PROBE_MANIFEST = ROOT / "docs" / "results" / "z2-opening-probe-runs.json"
PROBE_PLAN = "docs/plans/2026-11-14-opening-probe.md"
PROBE_CODE_FP = "db6c3389cdd68d7d"  # decision 3: the probe runs on this code fingerprint only
PROBE_CORPUS = "compose_fixed_x4"
PROBE_STEPS = 20_000
PROBE_SEEDS = tuple(range(10))
MEASURE_STEPS = (1_000, 4_000, 20_000)  # decision 5 (v)
COLLAPSE_TOL = 0.0005  # decision 4: train loss within this of ln 2 ...
COLLAPSE_RUN = 3  # ... at this many evaluations in a row
CELL_OPENS_MIN, CELL_COLLAPSES_MAX = 8, 2  # decision 4: of 10 runs
TINY = 1e-38  # log-probabilities are clamped here (a saturated float32 softmax gives exactly 0)

# Decision 1. ``pool`` is the ``SUBSETS`` key; ``items`` is the plan's "about" figure for k = 1 training items.
CELLS: dict[str, dict] = {
    "S": {"pool": "first", "pairs": 3_000, "items": 8_650, "batch": 256, "wd": 0.1, "views": 30, "from": "small anchor"},
    "L": {"pool": "all", "pairs": 12_000, "items": 34_500, "batch": 256, "wd": 0.1, "views": 7, "from": "large anchor"},
    "H": {"pool": "half", "pairs": 6_000, "items": 17_300, "batch": 256, "wd": 0.1, "views": 15,
          "from": "pool size, between the anchors"},
    "L-b1024": {"pool": "all", "pairs": 12_000, "items": 34_500, "batch": 1_024, "wd": 0.1, "views": 30,
                "from": "L, batch"},
    "S-b64": {"pool": "first", "pairs": 3_000, "items": 8_650, "batch": 64, "wd": 0.1, "views": 7, "from": "S, batch"},
    "L-wd0": {"pool": "all", "pairs": 12_000, "items": 34_500, "batch": 256, "wd": 0.0, "views": 7,
              "from": "L, weight decay"},
}
ANCHORS = ("S", "L")


def pair_index(record: dict) -> int:
    return int(record["meta"]["pair_id"].rsplit("-", 1)[1])


SUBSETS: dict[str, Callable[[dict], bool]] = {
    "all": lambda r: True,
    "first": lambda r: pair_index(r) < 3000,
    "last": lambda r: pair_index(r) >= 9000,
    "half": lambda r: pair_index(r) < 6000,
    "rand": lambda r: hashlib.sha256(r["meta"]["pair_id"].encode()).digest()[0] < 64,
}


def parse_item(text: str) -> tuple[list, list, tuple]:
    """``(premises, rules, conclusion)`` of a ``compose_fixed`` input; a literal is ``(positive, atom)``."""
    body, concl = text.split(" ⊢ ")

    def lit(t: list[str]) -> tuple[bool, str]:
        return t[0] == "+", t[1] + t[2]

    premises, rules = [], []
    for clause in body.split(" , "):
        t = clause.split()
        if "→" in t:
            i = t.index("→")
            rules.append((lit(t[:i]), lit(t[i + 1:])))
        else:
            premises.append(lit(t))
    return premises, rules, lit(concl.split())


def entails(premises: list, rules: list, conclusion: tuple) -> bool:
    """Truth-table entailment, written apart from ``latent_logic.logic``."""
    atoms = sorted({a for _, a in [*premises, conclusion]} | {a for r in rules for _, a in r})
    for bits in itertools.product([False, True], repeat=len(atoms)):
        v = dict(zip(atoms, bits))

        def holds(lit: tuple[bool, str]) -> bool:
            return v[lit[1]] == lit[0]

        if all(holds(p) for p in premises) and all(holds(b) or not holds(a) for a, b in rules) and not holds(conclusion):
            return False
    return True


def pool_path(corpus: str, fp: str, subset: str, pool_dir: Path = POOL_DIR) -> Path:
    return pool_dir / f"{corpus}-{fp}-{subset}.jsonl"


def ensure_pools(corpus: str, subsets: list[str], pool_dir: Path = POOL_DIR) -> dict[str, Path]:
    """Each filtered Z2 pool (``SUBSETS[subset]`` of ``corpus``'s Z2 records, corpus order, lines copied verbatim)
    written once to ``pool_dir``, named by the corpus fingerprint; one streaming pass writes every missing pool.
    Written to a temporary name and renamed, so a pool on disk is always whole."""
    from latent_logic.train import data as D

    path, fp = D.generate_corpus("compose", False, None, corpus)
    out = {s: pool_path(corpus, fp, s, pool_dir) for s in subsets}
    missing = [s for s in dict.fromkeys(subsets) if not out[s].exists()]
    if missing:
        pool_dir.mkdir(parents=True, exist_ok=True)
        tmp = {s: out[s].with_suffix(f".{os.getpid()}.tmp") for s in missing}
        fhs = {s: tmp[s].open("w", encoding="utf-8", newline="\n") for s in missing}
        try:
            with path.open(encoding="utf-8") as src:
                for line in src:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["meta"]["rung"] != "Z2":
                        continue
                    for s in missing:
                        if SUBSETS[s](r):
                            fhs[s].write(line if line.endswith("\n") else line + "\n")
        finally:
            for fh in fhs.values():
                fh.close()
        for s in missing:
            tmp[s].replace(out[s])
    return out


def readout_gap(weight, answer_ids) -> float:
    """Norm of the difference between the two answer-token rows of the tied embedding (decision 5 (v))."""
    w = weight.detach()[answer_ids].float()
    return float((w[1] - w[0]).norm())


def logit_gap_std(probs, level, stage) -> float:
    """Population standard deviation (ddof 0), over the items with ``level <= stage`` (all items when either is
    None), of ``log p[:, 1] - log p[:, 0]``, the difference of the two answer logits, from answer-token
    probabilities ``[N, 2]`` (the last iteration of ``probs_by_iter``). NaN when no item is open."""
    import torch

    lp = probs.float().clamp_min(TINY).log()
    gap = lp[:, 1] - lp[:, 0]
    if level is not None and stage is not None:
        gap = gap[level <= stage]
    if len(gap) == 0:
        return float("nan")
    return float(torch.sqrt(((gap - gap.mean()) ** 2).mean()))


def install_measures(L) -> Callable[[], None]:
    """Wrap ``L._val_metrics`` so each metrics row also carries ``readout_gap`` and ``logit_gap_std``; the
    probabilities are the ones the wrapped call computed (``L.probs_by_iter`` is spied, not re-run). The loop
    spreads the returned dict into the ``metrics.jsonl`` row. Returns a function that undoes both patches."""
    real_val, real_probs, last = L._val_metrics, L.probs_by_iter, {}

    def probs_spy(model, enc, answer_ids, device):
        p = real_probs(model, enc, answer_ids, device)
        last["enc"], last["p"] = enc, p
        return p

    def val_metrics(cfg, model, enc, answer_ids, device, stage=None):
        last.clear()
        m = real_val(cfg, model, enc, answer_ids, device, stage)
        probs = last["p"] if last.get("enc") is enc else real_probs(model, enc, answer_ids, device)
        m["readout_gap"] = readout_gap(model.tok.weight, answer_ids)
        m["logit_gap_std"] = logit_gap_std(probs[-1], enc.level, stage)
        return m

    L.probs_by_iter, L._val_metrics = probs_spy, val_metrics

    def undo() -> None:
        L.probs_by_iter, L._val_metrics = real_probs, real_val

    return undo


def run(subset: str, seed: int, corpus: str, steps: int, batch_size: int | None = None,
        weight_decay: float | None = None, out_dir: Path | None = None, name: str | None = None,
        out_root: Path = OUT_ROOT) -> Path:
    import yaml

    from latent_logic.train import data as D
    from latent_logic.train import loop as L
    from latent_logic.train.config import RunConfig
    from latent_logic.data.io import read_jsonl

    pool = ensure_pools(corpus, [subset])[subset]
    fp = D.generate_corpus("compose", False, None, corpus)[1]
    cache = {}

    def read_pool(task, quick=False, cache_dir=None, corpus=None):
        if "r" not in cache:
            cache["r"] = list(read_jsonl(pool)), fp
        return cache["r"]

    def read_pool_by_id(task, quick, ids, cache_dir=None, corpus=None):
        found = {r["id"]: r for r in read_jsonl(pool) if r["id"] in ids}
        missing = set(ids) - set(found)
        if missing:
            raise KeyError(f"{len(missing)} ids not in the pool, e.g. {sorted(missing)[:3]}")
        return found

    D.read_corpus, D.read_records_by_id = read_pool, read_pool_by_id
    L.gate_check = lambda cfg, get_records=None: {"skipped": True, "reason": "size check", "rows": [], "passed": True,
                                                  "cached": False, "seconds": 0}
    install_measures(L)
    d = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if out_dir is None:
        label = f"{corpus}-{subset}" + (f"-b{batch_size}" if batch_size is not None else "") \
            + (f"-wd{weight_decay:g}" if weight_decay is not None else "") + f"-s{seed}"
        out_dir = Path(out_root) / label
    d.update(corpus=corpus, seed=seed, max_steps=steps, out_dir=str(out_dir), name=name or f"size-{subset}")
    if batch_size is not None:
        d["batch_size"] = batch_size
    if weight_decay is not None:
        d["weight_decay"] = weight_decay
    return L.train(RunConfig.from_dict(d), "cuda")


def check_labels() -> None:
    from latent_logic.train import data as D

    for corpus in ("compose_fixed", "compose_fixed_x4"):
        records = D.read_corpus("compose", False, corpus=corpus)[0]
        task = D.load_task("compose", "id", 0, False, "Z2", corpus=corpus, records=records, level_key="k")
        by_id, enc = {r["id"]: r for r in records}, task.train
        rows = (enc.level <= 1).nonzero().flatten().tolist()
        decode = wrong = 0
        for i in rows:
            r = by_id[enc.record_ids[i]]
            toks = task.vocab.decode(enc.ids[i, :int(enc.lengths[i])].tolist())
            toks = toks if isinstance(toks, list) else toks.split()
            decode += [t for t in toks if t not in ("<bos>", "<sep>")] != r["input"].split()
            wrong += ("valid" if entails(*parse_item(r["input"])) else "invalid") != r["target"]
        print(f"{corpus}: k = 1 rows {len(rows)}, decode mismatches {decode}, truth-table mismatches {wrong}", flush=True)


def left_chance_at(rows: list[dict]) -> int | None:
    """The first logged step whose stage validation reaches ``LEFT_CHANCE``, or None."""
    return next((r["step"] for r in rows if r["stage_val_acc"] >= LEFT_CHANCE), None)


# ---------------------------------------------------------------------------
# T1-D18 opening probe: status and readings (decisions 4 and 5), pure functions
# ---------------------------------------------------------------------------


def collapse_at(rows: list[dict]) -> int | None:
    """The step of the first of the first ``COLLAPSE_RUN`` evaluations in a row whose train loss is within
    ``COLLAPSE_TOL`` of ln 2, or None."""
    streak = []
    for r in rows:
        loss = r.get("train_loss")
        if loss is not None and abs(loss - math.log(2)) <= COLLAPSE_TOL:
            streak.append(r["step"])
            if len(streak) == COLLAPSE_RUN:
                return streak[0]
        else:
            streak = []
    return None


def run_status(rows: list[dict]) -> str:
    """Decision 4: ``opens`` if stage validation reaches ``LEFT_CHANCE`` at any evaluation; ``collapses`` if it never
    opens and the loss sits at ln 2 for ``COLLAPSE_RUN`` evaluations in a row; ``slow`` otherwise."""
    if left_chance_at(rows) is not None:
        return "opens"
    return "collapses" if collapse_at(rows) is not None else "slow"


def cell_reading(statuses: list[str], n_expected: int = len(PROBE_SEEDS)) -> str:
    """Decision 4: ``opens`` with at least 8 of 10 runs open, ``collapses`` with at most 2, ``mixed`` otherwise;
    ``pending`` until all ``n_expected`` runs have finished."""
    if len(statuses) < n_expected:
        return "pending"
    n = statuses.count("opens")
    return "opens" if n >= CELL_OPENS_MIN else "collapses" if n <= CELL_COLLAPSES_MAX else "mixed"


_OWNER = "Either failure is a finding and goes to the owner: the T1-D17 picture then depends on the seed or on the code edit."


def reading_anchors(s: str, l: str) -> tuple[str, str]:
    """Decision 5 (i), from the cell readings of S and L."""
    if "pending" in (s, l):
        return "pending", "S or L has runs that have not finished."
    s_ok, l_ok = s == "opens", l == "collapses"
    if s_ok and l_ok:
        return "anchors hold", "S opens and L collapses."
    if l_ok:
        return "S does not open", f"S reads {s}. Readings (iii) for S-b64 and (ii) are void. {_OWNER}"
    if s_ok:
        return "L does not collapse", f"L reads {l}. Readings (iii) for L-b1024 and (iv) are void. {_OWNER}"
    return ("S does not open and L does not collapse",
            f"S reads {s}, L reads {l}. Readings (ii), (iii) and (iv) are void. {_OWNER}")


def reading_dose(h: str, s: str, h_open: int, n: int = len(PROBE_SEEDS)) -> tuple[str, str]:
    """Decision 5 (ii), from the cell readings of H and S and H's count of runs that open."""
    if "pending" in (h, s):
        return "pending", "H or S has runs that have not finished."
    if s != "opens":
        return "void", "S does not open (reading (i))."
    if h == "opens":
        return "opens", "The half-size failure in the size check was its short schedule, and the threshold lies above 6,000 pairs."
    if h == "collapses":
        return "collapses", "The threshold lies between 3,000 and 6,000 pairs."
    return "mixed", f"The transition is gradual: {h_open} of {n} H runs open."


def reading_exposure(lb: str, sb: str, s: str, l: str) -> tuple[str, str]:
    """Decision 5 (iii), from the cell readings of L-b1024, S-b64 and the two anchors."""
    if "pending" in (lb, sb, s, l):
        return "pending", "L-b1024, S-b64 or an anchor has runs that have not finished."
    void = [part for part, ok in (("L-b1024", l == "collapses"), ("S-b64", s == "opens")) if not ok]
    if void:
        return "void", f"Reading (iii) for {' and '.join(void)} is void (reading (i))."
    if "mixed" in (lb, sb):
        return "not separated", f"L-b1024 reads {lb}, S-b64 reads {sb}: either cell is mixed."
    if lb == "opens" and sb == "collapses":
        return "exposure", "What blocks the opening is how much of each item a step carries, not how many items exist."
    if lb == "collapses" and sb == "opens":
        return "count", "The number of distinct items blocks it, whatever the batch."
    if lb == "opens":
        return "batch rescues only", "A large batch is enough on a large pool, and a small batch does not hurt a small one."
    return "both block", "Both cells collapse."


def reading_weight_decay(w: str, l: str) -> tuple[str, str]:
    """Decision 5 (iv), from the cell readings of L-wd0 and L."""
    if "pending" in (w, l):
        return "pending", "L-wd0 or L has runs that have not finished."
    if l != "collapses":
        return "void", "L does not collapse (reading (i))."
    if w == "opens":
        return "opens", "Decay holds the plateau."
    if w == "collapses":
        return "collapses", "Decay does not hold the plateau."
    return "mixed", "L-wd0 is mixed."


def readings(cells: dict[str, list[str]]) -> dict[str, tuple[str, str]]:
    """The four readings of decision 5 (i)-(iv) from ``{cell: [run status, ...]}`` (finished runs only)."""
    r = {c: cell_reading(cells.get(c, [])) for c in CELLS}
    return {"i": reading_anchors(r["S"], r["L"]),
            "ii": reading_dose(r["H"], r["S"], cells.get("H", []).count("opens")),
            "iii": reading_exposure(r["L-b1024"], r["S-b64"], r["S"], r["L"]),
            "iv": reading_weight_decay(r["L-wd0"], r["L"])}


def probe_labels() -> list[tuple[str, int]]:
    """``(cell, seed)`` in queue order: every S run, then every L run, then the other four cells."""
    return [(c, s) for c in CELLS for s in PROBE_SEEDS]


def measure_at(rows: list[dict], step: int, key: str):
    return next((r.get(key) for r in rows if r["step"] == step), None)


def report() -> str:
    table = ["| check | seed | training items, all k | steps | left chance at | stage validation at the end | train loss at the end |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for path in sorted(OUT_ROOT.glob("*/*/metrics.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        done = json.loads((path.parent / "done.json").read_text(encoding="utf-8"))
        at = left_chance_at(rows)
        at_text = "never" if at is None else f"{at:,}"
        table.append(f"| {path.parent.parent.name.rsplit('-s', 1)[0]} | {done['seed']} | {done['n_train']:,} | "
                     f"{rows[-1]['step']:,} | {at_text} | {rows[-1]['stage_val_acc']:.3f} | {rows[-1]['train_loss']:.4f} |")
    return ("# Corpus size and leaving chance at k = 1\n\nGenerated by `scripts/corpus_size_check.py`. Arm 1, 107K, lr 1e-3, "
            "curriculum stage 1, through the real `train()`, with `max_steps` set to the steps shown, so the cosine runs "
            f"out sooner than in the 200,000-step runs. Left chance means stage validation at or above {LEFT_CHANCE}. "
            "A `-gated` check went through `scripts/train.py` with the gate re-check; the others stub it, since a subset "
            "is not a gate corpus. Subsets are of `compose_fixed_x4`: `first`, `last`, `half` by pair index within a "
            "cell, `rand` a quarter of the pairs by hash.\n\n" + "\n".join(table) + "\n")


# ---------------------------------------------------------------------------
# T1-D18 opening probe: runs, queue, manifest, report
# ---------------------------------------------------------------------------


def _code_fp() -> str:
    from latent_logic.train.config import code_fingerprint

    return code_fingerprint()


def _commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


def finished_dir(label: str, root: Path = PROBE_ROOT) -> Path | None:
    """The run directory under ``root/label`` that has ``done.json``; None if none has. More than one is an error."""
    done = sorted((root / label).glob("*/done.json"))
    if len(done) > 1:
        raise RuntimeError(f"{label}: {len(done)} finished run directories: {[str(p.parent) for p in done]}")
    return done[0].parent if done else None


def probe_run(cell: str, seed: int, steps: int = PROBE_STEPS) -> int:
    """One probe run in this process. Refuses (exit 4) on any code fingerprint other than ``PROBE_CODE_FP``."""
    fp = _code_fp()
    if fp != PROBE_CODE_FP:
        print(f"code fingerprint is {fp}, not {PROBE_CODE_FP} (decision 3); not running", file=sys.stderr)
        return 4
    c = CELLS[cell]
    run(c["pool"], seed, PROBE_CORPUS, steps, c["batch"], c["wd"], out_dir=PROBE_ROOT / f"{cell}-s{seed}",
        name=f"probe-{cell}")
    return 0


def statuses(root: Path = PROBE_ROOT) -> dict[str, list[str]]:
    """``{cell: [status of each finished run]}``."""
    out: dict[str, list[str]] = {c: [] for c in CELLS}
    for cell, seed in probe_labels():
        d = finished_dir(f"{cell}-s{seed}", root)
        if d is not None:
            out[cell].append(run_status(_rows(d)))
    return out


def _rows(run_dir: Path) -> list[dict]:
    return [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def write_manifest(stopped: str | None, path: Path = PROBE_MANIFEST) -> Path:
    runs = []
    for cell, seed in probe_labels():
        d = finished_dir(f"{cell}-s{seed}")
        runs.append({"cell": cell, "seed": seed, "label": f"{cell}-s{seed}",
                     "run_dir": None if d is None else d.relative_to(ROOT).as_posix(),
                     "run_id": None if d is None else d.name, "finished": d is not None})
    doc = {"name": "z2-opening-probe", "decision": "T1-D18", "plan": PROBE_PLAN, "code_fingerprint": _code_fp(),
           "commit": _commit(), "base_config": CONFIG.relative_to(ROOT).as_posix(), "corpus": PROBE_CORPUS,
           "max_steps": PROBE_STEPS, "seeds": list(PROBE_SEEDS), "cells": CELLS, "stopped": stopped, "runs": runs}
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def probe(jobs: int, dry_run: bool, steps: int = PROBE_STEPS) -> int:
    """The queue: S and L, then the anchor stop of decision 5 (i), then H, L-b1024, S-b64, L-wd0. Exit 0 when the
    queue ends, 5 at an anchor stop, 3 if another probe queue holds the lock, 4 on another code fingerprint, 1 on
    a failed run."""
    from tier1_pilot import acquire_lock, run_jobs

    fp = _code_fp()
    todo = [(c, s) for c, s in probe_labels() if finished_dir(f"{c}-s{s}") is None]
    if dry_run:
        print(f"code fingerprint {fp} (probe expects {PROBE_CODE_FP}); {len(probe_labels())} runs, "
              f"{len(CELLS)} cells by {len(PROBE_SEEDS)} seeds; {len(probe_labels()) - len(todo)} finished, "
              f"{len(todo)} pending")
        for c, s in probe_labels():
            x = CELLS[c]
            print(f"  {c}-s{s}: pool {x['pool']} ({x['pairs']:,} pairs per cell), batch {x['batch']}, "
                  f"weight decay {x['wd']:g}, {steps:,} steps, "
                  f"{'finished' if (c, s) not in todo else 'pending'}")
        return 0
    if fp != PROBE_CODE_FP:
        print(f"code fingerprint is {fp}, not {PROBE_CODE_FP} (decision 3); not starting", file=sys.stderr)
        return 4
    lock = acquire_lock(ROOT / "runs", "_opening_probe")
    if lock is None:
        print("another opening-probe queue is running; not starting", file=sys.stderr)
        return 3
    qlog = PROBE_ROOT / "queue.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with qlog.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    log(f"queue started (pid {os.getpid()}), {len(todo)} pending, {jobs} at a time, code {fp}")
    ensure_pools(PROBE_CORPUS, sorted({c["pool"] for c in CELLS.values()}))

    def batch(cells) -> int:
        js = [(f"{c}-s{s}", f"{c} seed {s}",
               [sys.executable, str(Path(__file__).resolve()), "--probe-run", c, "--seed", str(s), "--steps", str(steps)],
               PROBE_ROOT / "logs" / f"{c}-s{s}.log")
              for c, s in probe_labels() if c in cells and finished_dir(f"{c}-s{s}") is None]
        return run_jobs(js, jobs, log) if js else 0

    if batch(ANCHORS):
        log("a run failed; queue stopped")
        return 1
    label, text = readings(statuses())["i"]
    log(f"anchor check (decision 5 (i)): {label}. {text}")
    if label != "anchors hold":
        log(f"anchor stop; manifest {write_manifest('anchor')}")
        return 5
    if batch([c for c in CELLS if c not in ANCHORS]):
        log("a run failed; queue stopped")
        return 1
    log(f"queue complete; manifest {write_manifest(None)}")
    return 0


def k1_train_items(pool: str, corpus: str = PROBE_CORPUS) -> int:
    """k = 1 rows of a pool's training side, as ``train()`` splits it (cached beside the pool)."""
    import yaml

    from latent_logic.data.io import read_jsonl
    from latent_logic.train import data as D
    from latent_logic.train.config import RunConfig

    path = ensure_pools(corpus, [pool])[pool]
    side = path.with_suffix(".k1.json")
    if side.exists():
        return json.loads(side.read_text(encoding="utf-8"))["k1_train"]
    cfg = RunConfig.from_dict(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    task = D.load_task("compose", cfg.split, cfg.effective_split_seed, False, "Z2", corpus=corpus,
                       records=list(read_jsonl(path)), level_key="k")
    n = int((task.train.level <= 1).sum())
    side.write_text(json.dumps({"k1_train": n}) + "\n", encoding="utf-8")
    return n


def _f(x, spec: str = ".4f") -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def _step(x) -> str:
    return "never" if x is None else f"{x:,}"


def _spread(xs: list, spec: str) -> str:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return "–"
    return f"{format(statistics.median(xs), spec)} [{format(min(xs), spec)}, {format(max(xs), spec)}] ({len(xs)})"


def probe_report(root: Path = PROBE_ROOT) -> str:
    runs = {}
    for cell, seed in probe_labels():
        d = finished_dir(f"{cell}-s{seed}", root)
        if d is None:
            continue
        rows = _rows(d)
        done = json.loads((d / "done.json").read_text(encoding="utf-8"))
        stages = (done.get("curriculum") or {}).get("stages") or [{}]
        runs[(cell, seed)] = {"rows": rows, "done": done, "status": run_status(rows), "open": left_chance_at(rows),
                              "collapse": collapse_at(rows), "pass1": stages[0].get("passed"),
                              "k": (done.get("curriculum") or {}).get("k_reached")}
    sts = {c: [runs[(c, s)]["status"] for s in PROBE_SEEDS if (c, s) in runs] for c in CELLS}
    rd = readings(sts)
    man = json.loads(PROBE_MANIFEST.read_text(encoding="utf-8")) if PROBE_MANIFEST.exists() else {}
    head = (f"# Why pool size blocks the first step: the opening probe (T1-D18)\n\nGenerated by "
            f"`scripts/corpus_size_check.py --probe --report` from the runs under `runs/_opening_probe/`; plan "
            f"[{PROBE_PLAN.rsplit('/', 1)[1]}](../plans/{PROBE_PLAN.rsplit('/', 1)[1]}), manifest "
            f"[{PROBE_MANIFEST.name}]({PROBE_MANIFEST.name}). Arm 1, 107K, lr 1e-3, curriculum over k from 1 "
            f"(threshold 0.95, `patience` 0), {PROBE_STEPS:,} steps, the gate re-check stubbed, on Z2 pools cut from "
            f"`{PROBE_CORPUS}`. Code fingerprint {man.get('code_fingerprint') or _code_fp()}; manifest commit "
            f"{man.get('commit') or 'none yet'}" + (f"; queue stopped at the anchor check" if man.get("stopped") else "")
            + f". {len(runs)} of {len(probe_labels())} runs finished.\n\n"
            f"A run **opens** if stage validation reaches {LEFT_CHANCE} at any evaluation; it **collapses** if train "
            f"loss is within {COLLAPSE_TOL} of ln 2 at {COLLAPSE_RUN} evaluations in a row and it never opens; anything "
            f"else is **slow**. A cell opens with at least {CELL_OPENS_MIN} of 10 runs open, collapses with at most "
            f"{CELL_COLLAPSES_MAX}, and is mixed otherwise (decision 4). The step of collapse is the first of the "
            f"{COLLAPSE_RUN} evaluations in a row.\n")
    out = [head, "## Cells\n",
           "| cell | pool, pairs per cell | k = 1 training items | batch | weight decay | finished | opens | collapses "
           "| slow | cell reading |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for c, x in CELLS.items():
        s = sts[c]
        try:
            k1 = f"{k1_train_items(x['pool']):,}" if s else "–"
        except Exception as e:  # noqa: BLE001 - the report still renders without the pools
            k1 = f"– ({type(e).__name__})"
        out.append(f"| {c} | {x['pairs']:,} ({x['pool']}) | {k1} | {x['batch']:,} | {x['wd']:g} | {len(s)} | "
                   f"{s.count('opens')} | {s.count('collapses')} | {s.count('slow')} | {cell_reading(s)} |")
    out += ["", "## Readings (decision 5 (i)-(iv))\n"]
    names = {"i": "Anchors", "ii": "Dose", "iii": "Item count or exposure per step", "iv": "Weight decay"}
    for k, (label, text) in rd.items():
        out.append(f"- **({k}) {names[k]}: {label}.** {text}")
    out += ["", "## Measured, not read (decision 5 (v))\n",
            "Per cell: median [min, max] (runs with a value). `readout_gap` is the norm of the difference between the "
            "two answer-token rows of the tied embedding; `logit_gap_std` is the population standard deviation of the "
            "difference of the two answer logits over the validation items of the open stage.\n",
            "| cell | collapse at | opens at | stage 1 passed at | " + " | ".join(
                f"readout_gap @{s:,}" for s in MEASURE_STEPS) + " | " + " | ".join(
                f"logit_gap_std @{s:,}" for s in MEASURE_STEPS) + " |",
            "| --- " + "| ---: " * (3 + 2 * len(MEASURE_STEPS)) + "|"]
    for c in CELLS:
        rs = [runs[(c, s)] for s in PROBE_SEEDS if (c, s) in runs]
        cols = [_spread([r["collapse"] for r in rs], ",.0f"), _spread([r["open"] for r in rs], ",.0f"),
                _spread([r["pass1"] for r in rs], ",.0f")]
        cols += [_spread([measure_at(r["rows"], s, "readout_gap") for r in rs], ".4f") for s in MEASURE_STEPS]
        cols += [_spread([measure_at(r["rows"], s, "logit_gap_std") for r in rs], ".4f") for s in MEASURE_STEPS]
        out.append(f"| {c} | " + " | ".join(cols) + " |")
    out += ["", "## Runs\n",
            "| cell | seed | run id | status | opens at | collapse at | stage 1 passed at | k reached | steps | stage "
            "validation at the end | train loss at the end | " + " | ".join(f"readout_gap @{s:,}" for s in MEASURE_STEPS)
            + " | " + " | ".join(f"logit_gap_std @{s:,}" for s in MEASURE_STEPS) + " | steps/s |",
            "| --- | ---: | --- | --- " + "| ---: " * (8 + 2 * len(MEASURE_STEPS)) + "|"]
    for (c, s), r in runs.items():
        last = r["rows"][-1]
        out.append(f"| {c} | {s} | {r['done']['run_id']} | {r['status']} | {_step(r['open'])} | {_step(r['collapse'])} "
                   f"| {_step(r['pass1'])} | {r['k']} | {last['step']:,} | {_f(last.get('stage_val_acc'), '.3f')} | "
                   f"{_f(last.get('train_loss'))} | "
                   + " | ".join(_f(measure_at(r["rows"], x, "readout_gap")) for x in MEASURE_STEPS) + " | "
                   + " | ".join(_f(measure_at(r["rows"], x, "logit_gap_std")) for x in MEASURE_STEPS)
                   + f" | {r['done']['steps_per_s']:.1f} |")
    return "\n".join(out) + "\n"


def _timed(cmds: list[list[str]], logs: list[Path]) -> float:
    """Wall seconds for ``cmds`` started together; raises on a non-zero exit."""
    t0 = time.time()
    procs = []
    for cmd, lg in zip(cmds, logs):
        lg.parent.mkdir(parents=True, exist_ok=True)
        procs.append((subprocess.Popen(cmd, stdout=lg.open("w", encoding="utf-8"), stderr=subprocess.STDOUT, cwd=ROOT),
                      lg))
    for p, lg in procs:
        if p.wait() != 0:
            raise RuntimeError(f"exit {p.returncode}; see {lg}")
    return time.time() - t0


def pair_check(steps: int = 2_000) -> dict:
    """Decision 6: two arm 1 runs (L's recipe, seeds 0 and 1) one after the other, then the same two together, in a
    fresh ``runs/_opening_probe_pair/<time>/``. Returns the walls and ``speedup`` = sequential / together."""
    base = ROOT / "runs" / "_opening_probe_pair" / time.strftime("%Y%m%d-%H%M%S")
    ensure_pools(PROBE_CORPUS, ["all"])

    def cmd(mode: str, seed: int) -> list[str]:
        return [sys.executable, str(Path(__file__).resolve()), "--run", "all", "--seed", str(seed), "--steps",
                str(steps), "--out-root", str(base / mode)]

    seq = [_timed([cmd("seq", s)], [base / "logs" / f"seq-s{s}.log"]) for s in (0, 1)]
    par = _timed([cmd("par", s) for s in (0, 1)], [base / "logs" / f"par-s{s}.log"for s in (0, 1)])
    out = {"steps": steps, "sequential_s": [round(x, 1) for x in seq], "sequential_total_s": round(sum(seq), 1),
           "together_s": round(par, 1), "speedup": round(sum(seq) / par, 3), "threshold": 1.3,
           "jobs": 2 if sum(seq) / par >= 1.3 else 1, "dir": base.relative_to(ROOT).as_posix()}
    (base / "pair.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


SMOKES = (("all", 1_024, None), ("first", 64, None), ("all", None, 0.0))  # batch 1,024, batch 64, weight decay 0


def smoke(steps: int = 1_000) -> list[dict]:
    """Task 1's smoke: one short run each at batch 1,024, batch 64 and weight decay 0, outside the probe's output
    directory; returns per run the keys of the last metrics row that the wrapper adds and the measured steps/s."""
    base = ROOT / "runs" / "_opening_probe_smoke" / time.strftime("%Y%m%d-%H%M%S")
    out = []
    for pool, b, wd in SMOKES:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--run", pool, "--seed", "0", "--steps", str(steps),
               "--out-root", str(base)]
        cmd += ["--batch-size", str(b)] if b is not None else []
        cmd += ["--weight-decay", str(wd)] if wd is not None else []
        label = f"{pool}-b{b or 256}-wd{0.1 if wd is None else wd:g}"
        wall = _timed([cmd], [base / "logs" / f"{label}.log"])
        run_label = (f"{PROBE_CORPUS}-{pool}" + (f"-b{b}" if b is not None else "")
                     + (f"-wd{wd:g}" if wd is not None else "") + "-s0")
        d = finished_dir(run_label, base)
        rows, done = _rows(d), json.loads((d / "done.json").read_text(encoding="utf-8"))
        cfg = (d / "config.yaml").read_text(encoding="utf-8")
        out.append({"label": label, "run_dir": d.relative_to(ROOT).as_posix(), "wall_s": round(wall, 1),
                    "steps_per_s": round(done["steps_per_s"], 1), "rows": len(rows),
                    "rows_with_fields": sum("readout_gap" in r and "logit_gap_std" in r for r in rows),
                    "last": {k: rows[-1].get(k) for k in ("step", "readout_gap", "logit_gap_std", "stage_val_acc")},
                    "config_batch": next((ln for ln in cfg.splitlines() if ln.startswith("batch_size")), None),
                    "config_wd": next((ln for ln in cfg.splitlines() if ln.startswith("weight_decay")), None)})
    (base / "smoke.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", choices=sorted(SUBSETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus", default="compose_fixed_x4")
    ap.add_argument("--steps", type=int, default=None, help="default 5,000 for --run, 20,000 for the probe")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--probe", action="store_true", help="the T1-D18 queue; with --report, its report")
    ap.add_argument("--probe-run", choices=list(CELLS), help="one probe run (cell, with --seed) in this process")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pair-check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if args.probe_run:
        return probe_run(args.probe_run, args.seed, args.steps or PROBE_STEPS)
    if args.probe:
        if args.report:
            PROBE_REPORT.write_text(probe_report(), encoding="utf-8", newline="\n")
            print(PROBE_REPORT)
            return 0
        return probe(args.jobs, args.dry_run, args.steps or PROBE_STEPS)
    if args.pair_check:
        print(json.dumps(pair_check(args.steps or 2_000), indent=2))
    if args.smoke:
        print(json.dumps(smoke(args.steps or 1_000), indent=2))
    if args.run:
        run(args.run, args.seed, args.corpus, args.steps or 5000, args.batch_size, args.weight_decay,
            out_root=args.out_root)
    if args.labels:
        check_labels()
    if args.report:
        REPORT.write_text(report(), encoding="utf-8", newline="\n")
        print(REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
