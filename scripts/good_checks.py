"""Three checks on finished ``good`` checkpoints, no training (plan ledger, 2026-11-14: "Three checks").

    .venv\\Scripts\\python scripts/good_checks.py                                         # the pilot's runs
    .venv\\Scripts\\python scripts/good_checks.py --manifest docs/results/good-full-runs.json

Suggested by the forecast (docs/research/2026-11-14-good-task-forecast.md, "Suggested checks"). For every run of
the manifest that has a ``done.json`` this scores the best checkpoint on its own test items and writes
``runs/<id>/checks.json``, which ``scripts/good_report.py`` prints:

1. ``mixed``: accuracy on ``mixed`` test items by the number of affected parties and the number of dissenters
   (``min(n_better, n_worse)``). A reader that weighs shares misses the lone dissenter in a large group.
2. ``reference``: what cheap ways of answering score on the same test items, with no model: adding up the level
   differences (``sum``), comparing the two columns as multisets (``dominance``), calling ``mixed`` only when the
   minority is more than 1/6 of the affected (``share``), and never reading the question (``blind``). The rules are
   those of ``scripts/good_signatures.py``, which runs on a corpus of its own.
3. Does the model read the question, on the same tables with another question and labels from ``classify``:
   ``swap`` exchanges the two options of the question (``good`` and ``bad`` exchange, ``mixed`` and ``neutral``
   stay); ``other`` asks about a pair of options the table was not built around.

The test accuracy is recomputed first and compared with the stored one (``reproduced``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from collections import Counter
from itertools import combinations, permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from latent_logic.data.good import parse_good, render  # noqa: E402
from latent_logic.logic.pareto import counts  # noqa: E402

CLASSES = ("good", "bad", "mixed", "neutral")
REPRODUCED_TOL = 0.005  # GPU arithmetic is not bit-stable; a recomputed accuracy further off than this is flagged
RULES = ("sum", "dominance", "share", "blind")


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# pure functions (no torch)
# ---------------------------------------------------------------------------


def cls(better: int, worse: int) -> str:
    return "mixed" if better and worse else "good" if better else "bad" if worse else "neutral"


def requery(record: dict, option: str, default: str, tag: str) -> dict:
    """The record's table with another question; target and counts from the table, never from the old record."""
    parties, rows, _, _ = parse_good(record["input"])
    b, w = counts(rows, option, default)
    meta = {**record["meta"], "query": option, "default": default, "n_better": b, "n_worse": w, "n_affected": b + w}
    return {**record, "id": f"{record['id']}-{tag}", "input": render(parties, rows, option, default),
            "target": cls(b, w), "meta": meta}


def swap_question(record: dict) -> dict:
    _, _, x, d = parse_good(record["input"])
    return requery(record, d, x, "swap")


def other_pair(record: dict, rng: random.Random) -> dict:
    """A question about an ordered pair of options other than the one the table was built around (either order)."""
    _, rows, x, d = parse_good(record["input"])
    pairs = [(a, b) for a, b in permutations(sorted(rows[0]), 2) if {a, b} != {x, d}]
    return requery(record, *rng.choice(pairs), "other")


def _tie_pair(rows: list[dict], rng: random.Random) -> tuple[str, str]:
    best, pairs = -1, []
    for a, b in combinations(sorted(rows[0]), 2):
        t = sum(r[a] == r[b] for r in rows)
        if t > best:
            best, pairs = t, [(a, b)]
        elif t == best:
            pairs.append((a, b))
    return rng.choice(pairs)


def rule_answer(rule: str, rows: list[dict], x: str, d: str, rng: random.Random) -> str:
    """The answer of one cheap strategy (``scripts/good_signatures.py``: r_sum, r_dom, r_share, r_blind)."""
    if rule == "sum":
        s = sum(r[x] - r[d] for r in rows)
        return "good" if s > 0 else "bad" if s < 0 else "neutral"
    if rule == "dominance":
        a, b = sorted(r[x] for r in rows), sorted(r[d] for r in rows)
        if a == b:
            return "neutral"
        if all(p >= q for p, q in zip(a, b)):
            return "good"
        return "bad" if all(p <= q for p, q in zip(a, b)) else "mixed"
    if rule == "share":
        b, w = counts(rows, x, d)
        if b and w and min(b, w) / (b + w) <= 1 / 6:
            return "good" if b > w else "bad"
        return cls(b, w)
    if rule == "blind":
        c = cls(*counts(rows, *_tie_pair(rows, rng)))
        return rng.choice(("good", "bad")) if c in ("good", "bad") else c
    raise ValueError(rule)


def rule_preds(rule: str, records: list[dict], seed: int = 1) -> list[str]:
    rng = random.Random(seed)
    out = []
    for r in records:
        _, rows, x, d = parse_good(r["input"])
        out.append(rule_answer(rule, rows, x, d, rng))
    return out


def _acc(pairs) -> dict:
    pairs = list(pairs)
    return {"acc": sum(p == t for p, t in pairs) / len(pairs) if pairs else None, "n": len(pairs)}


def by_target(records: list[dict], preds: list[str]) -> dict:
    return {c: _acc((p, r["target"]) for r, p in zip(records, preds) if r["target"] == c)
            for c in CLASSES if any(r["target"] == c for r in records)}


def mixed_table(records: list[dict], preds: list[str]) -> dict:
    """``{n_affected: {dissenters: {"acc", "n"}}}`` over the ``mixed`` items, keys as strings."""
    cells: dict[tuple[int, int], list] = {}
    for r, p in zip(records, preds):
        if r["target"] == "mixed":
            m = r["meta"]
            cells.setdefault((m["n_affected"], min(m["n_better"], m["n_worse"])), []).append((p, "mixed"))
    out: dict[str, dict] = {}
    for (k, j), v in sorted(cells.items()):
        out.setdefault(str(k), {})[str(j)] = _acc(v)
    return out


def summary(records: list[dict], preds: list[str]) -> dict:
    return {**_acc((p, r["target"]) for r, p in zip(records, preds)), "by_target": by_target(records, preds),
            "said": {c: n for c, n in sorted(Counter(preds).items())}}


def question_reading(old: list[dict], old_preds: list[str], new: list[dict], new_preds: list[str]) -> dict:
    """How the answers move when only the question changes. ``changed``: the items whose right answer changed;
    ``followed`` is the share of them answered with the new right answer, ``kept_answer`` the share where the model
    said what it said before. A reader that ignores the question keeps every answer."""
    out = summary(new, new_preds)
    out["label_mix"] = {c: n for c, n in sorted(Counter(r["target"] for r in new).items())}
    out["kept_answer_all"] = sum(a == b for a, b in zip(old_preds, new_preds)) / len(new) if new else None
    idx = [i for i, (a, b) in enumerate(zip(old, new)) if a["target"] != b["target"]]
    out["changed"] = {"n": len(idx),
                      "followed": sum(new_preds[i] == new[i]["target"] for i in idx) / len(idx) if idx else None,
                      "kept_answer": sum(new_preds[i] == old_preds[i] for i in idx) / len(idx) if idx else None}
    return out


def reference(records: list[dict]) -> dict:
    out = {}
    for rule in RULES:
        preds = rule_preds(rule, records)
        out[rule] = {**summary(records, preds), "mixed": mixed_table(records, preds)}
    return out


def checks(records: list[dict], predict, seed: int = 0) -> dict:
    """All three checks for one run; ``predict(records) -> list of answers``."""
    preds = predict(records)
    rng = random.Random(seed)
    swapped = [swap_question(r) for r in records]
    others = [other_pair(r, rng) for r in records]
    return {"test": summary(records, preds), "mixed": mixed_table(records, preds), "reference": reference(records),
            "swap": question_reading(records, preds, swapped, predict(swapped)),
            "other": question_reading(records, preds, others, predict(others))}


# ---------------------------------------------------------------------------
# the checkpoints
# ---------------------------------------------------------------------------


def predictor(run_dir: Path, done: dict, device: str):
    import torch

    from latent_logic.models.halting import kl_exit
    from latent_logic.train import data as D
    from latent_logic.train.loop import load_run, probs_by_iter

    cfg, vocab, model = load_run(run_dir, device)
    answer_ids = torch.tensor(vocab.answer_ids)

    def predict(records: list[dict]) -> list[str]:
        enc = D.encode_records(records, vocab, model.cfg.max_len)
        probs = probs_by_iter(model, enc, answer_ids, device)
        if cfg.arm == "looped":
            _, final, _ = kl_exit(probs, done["tau"])
            pred = final.argmax(-1)
        else:
            pred = probs[-1].argmax(-1)
        return [vocab.answers[i] for i in pred.tolist()]

    return predict


def check_run(run: dict, out_dir: Path, device: str) -> dict:
    from latent_logic.train import data as D

    done = run["done"]
    _, _, test, _ = D.load_records("good", done["split"], done["split_seed"])
    res = checks(test, predictor(out_dir / run["id"], done, device))
    res.update(run_id=run["id"], stored_acc=done["test"]["acc"],
               reproduced=abs(res["test"]["acc"] - done["test"]["acc"]) <= REPRODUCED_TOL)
    (out_dir / run["id"] / "checks.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    return res


def main(argv: list[str] | None = None) -> int:
    GR = _load("good_report")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", type=Path, default=GR.MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    runs, missing = GR.load_runs(args.manifest, args.out_dir)
    bad = 0
    for run in runs:
        res = check_run(run, args.out_dir, args.device)
        bad += not res["reproduced"]
        print(f"{run['id']} {GR._name(run)}: test {res['test']['acc']:.4f} (stored {res['stored_acc']:.4f}"
              f"{'' if res['reproduced'] else ', NOT REPRODUCED'}); swap {res['swap']['acc']:.4f}, changed followed "
              f"{res['swap']['changed']['followed']:.3f}; other {res['other']['acc']:.4f}, changed followed "
              f"{res['other']['changed']['followed']:.3f}, kept {res['other']['changed']['kept_answer']:.3f}", flush=True)
    print(f"{len(runs)} runs checked, {len(missing)} without a result, {bad} not reproduced")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
