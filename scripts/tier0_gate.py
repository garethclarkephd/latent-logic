"""Tier 0 shortcut gate, end to end (tier-0 plan task 11).

Generates every corpus through the production CLI (``latent_logic.data.cli.main``),
checks that no corpus holds a duplicate ``input`` (duplicates are removed at the
source by the generators; here it is an assertion) and that every ``pair_id`` has
exactly two records, builds the splits named in the specs, runs
``latent_logic.data.shortcut.run_baselines`` on each, and writes a Markdown report.
Exit status 0 only if no gated row fails.

Splits with a random element (random pair-safe, formula, function, group, compound)
are run under three split seeds (0, 1, 2) and gated on the mean over seeds of the
signed normalised statistic (``shortcut.aggregate_seed_rows``); deterministic splits
(threshold: depth, k, n_roles) run once.

    py scripts/tier0_gate.py --quick            # small corpora, smoke run (report under data/tier0/quick)
    py scripts/tier0_gate.py                    # full corpora -> docs/results/tier0-gate.md
    py scripts/tier0_gate.py --only bind        # one corpus (report under data/tier0)
    py scripts/tier0_gate.py --rebuild-report   # rewrite the report from the saved results.json

Work is parallel (stdlib ``multiprocessing``, spawn): phase 1 generates and checks one
corpus per task; phase 2 runs one job per (corpus, split, baseline, split seed), since the
pure-Python logistic regression is the slow part. Generated corpora stay under ``data/``
(git-ignored). ``--reuse`` reuses a cleaned corpus only if its generation arguments, the
source tree (``git rev-parse HEAD:src`` plus any uncommitted change under ``src/``) and this
script are unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from latent_logic.data.cli import main as cli_main  # noqa: E402
from latent_logic.data.dedup import ShortfallWarning  # noqa: E402
from latent_logic.data.io import read_jsonl  # noqa: E402
from latent_logic.data.shortcut import (  # noqa: E402
    BIND_DEPTH1_REASON,
    BIND_VIEW_TASK,
    EVAL_GATED_REASON,
    EVAL_WINDOWED_REASON,
    FITTERS,
    GATE_GAIN,
    MIN_TEST,
    ORDER_FREE,
    WINDOWED,
    aggregate_seed_rows,
    build_split_info,
    eval_depth,
    random_split,
    run_baselines,
)
from latent_logic.data.splits import compound_split  # noqa: E402
from latent_logic.data.tasks import EVALUATE_OPS, POS_OPS, evaluate_formula_count  # noqa: E402
from latent_logic.logic.formula import parse, top_connective  # noqa: E402

BASELINES = tuple(FITTERS)
SEED = 0
SPLIT_SEEDS = (0, 1, 2)
HEAVY_META = ("walsh_spectrum",)  # dropped from the cleaned copies; the baselines never read them
QUICK_MIN_TEST = 100  # the test-size floor in --quick mode (full: shortcut.MIN_TEST = 400)
TEST_FRACTION = 0.2
POOL_MARGIN = 1.1  # a (rung, k) group is pooled when its expected test side is under 1.1 x the floor

# ---------------------------------------------------------------------------
# corpora
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    name: str
    build: str  # key into BUILDERS
    by: tuple[str, ...] = ()
    note: str = ""  # shown under the table and tagged on failing rows
    seeded: bool = True  # False: deterministic split, run once instead of under every split seed
    by_windowed_only: bool = False  # True: `by` groups the windowed baselines; the others run on the whole split


@dataclass(frozen=True)
class Corpus:
    name: str
    command: str  # CLI subcommand
    full: tuple[str, ...]
    quick: tuple[str, ...]
    splits: tuple[Split, ...]
    gated: bool = True
    report_only_reason: str = ""
    weight: float = 1.0  # relative job cost, for scheduling only
    subsample_records: tuple[int, int] | None = None  # (full, quick) target record count for evaluate corpora
    description: str = ""
    keep_raw: bool = True


def _k(rng: range) -> list[str]:
    return [str(k) for k in rng]


D1_NOTE = ("order-free baselines are gated on the whole split at g <= 0.10; windowed baselines are stratified "
           "by formula depth (pair_depth when present, else depth): report-only at depth <= 2, gated at depth >= 3 (D1)")
EVAL_SPLITS = (
    Split("formula (fh)", "formula", by=("eval_depth",), by_windowed_only=True,
          note=f"headline compositional-syntax split (D2); {D1_NOTE}"),
    Split("function (fn)", "function", by=("eval_depth",), by_windowed_only=True,
          note=f"function-disjoint split for the spectral claims H1-H3 (D2); {D1_NOTE}"),
    Split("depth extrapolation (de)", "de", by=("eval_depth",), by_windowed_only=True, seeded=False,
          note=f"train depth <= 2, test depth >= 3 (pair_depth when present); {D1_NOTE}"),
)
ENTAIL_SPLITS = (
    Split("random", "random", by=("n_premises",)),
    Split("compound (premise tops, conclusion top)", "entail_compound", by=("n_premises",)),
)
CHAIN_SPLITS = (
    Split("random (pair-safe)", "random"),
    Split("k-extrapolation (train k<=4, test 5-8)", "k_extrapolation", by=("k",), seeded=False),
)
BIND_VIEW = "answered vs ⊥ (derived binary view)"

COMPOSE_SPLITS = (
    Split("ID (pair-safe random)", "compose_id", by=("rung", "k_group"),
          note="fitted separately per rung; R0 local-window and bigram rows are exempt (spec issue 5); "
               "k groups whose expected test side is under 1.1 x the floor are pooled as k<=m"),
    Split("EX (train k<=4, test 5-8)", "compose_ex", by=("rung", "k"),
          note="fitted separately per rung; R0 local-window and bigram rows are exempt (spec issue 5)",
          seeded=False),
)
GOOD_SPLITS = (
    Split("ID (pair-safe random)", "random"),
    Split("EX (train affected<=3, test 4-8)", "good_ex", by=("n_affected",), seeded=False,
          note="splits on the number of affected parties, not rows, so every token and length is in training; "
               "the test side has no neutral items (they have no affected party)"),
)

CORPORA: dict[str, Corpus] = {c.name: c for c in (
    Corpus("evaluate", "evaluate",
           ("--max-depth", "2", "--sample-depths", "3", "4", "--n-per-sampled-depth", "2000"),
           ("--atoms", "p", "q", "r", "--max-depth", "2", "--sample-depths", "3", "4", "--n-per-sampled-depth", "150"),
           EVAL_SPLITS, subsample_records=(100_000, 6_000), weight=2.0, keep_raw=False,
           description="5 atoms, exhaustive depth <= 2 (21,765 base formulas, negation-paired to 43,370, x 32 "
                       "assignments) plus 2,000 sampled formulas at each of depth 3 and 4, then balanced within every "
                       "token-multiset cell (D5; about 46% of pair-assignments survive)"),
    Corpus("evaluate_pos", "evaluate_pos",
           ("--max-depth", "2", "--sample-depths", "3", "4", "--n-per-sampled-depth", "2000"),
           ("--atoms", "p", "q", "r", "--max-depth", "2", "--sample-depths", "3", "4", "--n-per-sampled-depth", "150"),
           EVAL_SPLITS, subsample_records=(100_000, 6_000), weight=2.0, keep_raw=False,
           description="the negation-free fragment (ops and/or/imp), otherwise as evaluate"),
    Corpus("entail", "entail", ("--n", "80000"), ("--n", "3000"), ENTAIL_SPLITS, weight=2.0,
           description="1-3 premises of depth <= 2 over 3 atoms, label by truth table, decorrelated"),
    Corpus("entail_pos", "entail_pos", ("--n", "80000"), ("--n", "3000"), ENTAIL_SPLITS, weight=2.0,
           description="the negation-free fragment of entail"),
    Corpus("chain", "chain",
           ("--ks", *_k(range(1, 9)), "--per-cell", "150"),
           ("--ks", *_k(range(1, 9)), "--per-cell", "60"),
           CHAIN_SPLITS, description="legacy mp / mt chains, k = 1..8"),
    Corpus("chain_contra_m", "chain",
           ("--ks", "--families", "contra_m", "--family-ks", *_k(range(1, 9)), "--family-pairs", "100"),
           ("--ks", "--families", "contra_m", "--family-ks", *_k(range(1, 9)), "--family-pairs", "40"),
           CHAIN_SPLITS, description="m of k links contraposed, m in {0, ceil(k/2), k}"),
    Corpus("chain_flip", "chain",
           ("--ks", "--families", "flip", "--family-ks", *_k(range(1, 9)), "--family-pairs", "300"),
           ("--ks", "--families", "flip", "--family-ks", *_k(range(1, 9)), "--family-pairs", "150"),
           CHAIN_SPLITS, description="polarity-flip chains (EXP-2 Z2 shape)"),
    Corpus("fixedpoint", "fixedpoint", ("--n", "6000"), ("--n", "800"),
           (Split("group:equiv_key", "group_equiv_key"),), weight=3.0,
           description="Kripke class of 1-3 variable boolean systems (4 classes); held out by equivalence key "
                       "(spec issue 13)"),
    Corpus("compose", "compose",
           ("--rungs", "R0", "Z2", "Z5", "F20", "S5", "--per-cell", "600"),
           ("--rungs", "R0", "Z2", "Z5", "F20", "S5", "--per-cell", "300"),
           COMPOSE_SPLITS, weight=2.0,
           description="EXP-2 ladder R0, Z2, Z5, F20, S5; k = 1..8; sorted and shuffled; up to 600 pairs per "
                       "(rung, order, k) cell"),
    Corpus("compose_x5", "compose",
           ("--rungs", "R0", "Z2", "--per-cell", "3000"),
           ("--rungs", "R0", "Z2", "--per-cell", "300"),
           COMPOSE_SPLITS, weight=4.0,
           description="the compose re-pilot's corpus (Tier 1 ledger T1-D8): R0 and Z2 only, 3,000 pairs per "
                       "(rung, order, k) cell, five times compose's; same generator, splits and strata"),
    Corpus("compose_shift", "compose",
           ("--rungs", "R0", "Z2", "--per-cell", "3000", "--stage-base", "random", "--distractors", "fill"),
           ("--rungs", "R0", "Z2", "--per-cell", "300", "--stage-base", "random", "--distractors", "fill"),
           COMPOSE_SPLITS, weight=4.0,
           description="the EX corpus of owner decision T1-D13: compose_x5's rungs and size, each chain starting "
                       "at a random stage (every stage token at k <= 4) and padded with distractors to a length "
                       "drawn up to the k = 8 worst case (short chains reach the test lengths)"),
    Corpus("compose_fixed", "compose",
           ("--rungs", "R0", "Z2", "--per-cell", "3000", "--literal-width", "fixed"),
           ("--rungs", "R0", "Z2", "--per-cell", "300", "--literal-width", "fixed"),
           COMPOSE_SPLITS, weight=4.0,
           description="the corpus of owner decision T1-D15: compose_x5's items with a marker before each positive "
                       "literal, so every literal takes three tokens and no position depends on a sign"),
    Corpus("compose_fixed_x4", "compose",
           ("--rungs", "R0", "Z2", "--per-cell", "12000", "--literal-width", "fixed"),
           ("--rungs", "R0", "Z2", "--per-cell", "1200", "--literal-width", "fixed"),
           COMPOSE_SPLITS, weight=16.0,
           description="the corpus of owner decision T1-D17: compose_fixed's rendering at 12,000 pairs per "
                       "(rung, order, k) cell, four times compose_fixed's"),
    Corpus("bind", "bind", ("--n", "60000"), ("--n", "3000"),
           (Split("random (record-level)", "random", by=("binding_depth",),
                  note="bind records carry no pair_id, so this split is record-level; depth 1 is a lookup by "
                       "design (spec issue 15)"),
            Split("n_roles extrapolation (train <=8, test 12-16)", "bind_roles", by=("n_roles", "binding_depth"),
                  note="depth 1 is a lookup by design (spec issue 15)", seeded=False),
            Split(BIND_VIEW, "bind_bottom", by=("binding_depth",),
                  note="binary view of the same records: target is whether the answer is ⊥ (20% of items); "
                       "depth 1 is report-only (spec issue 15), depths 2-3 are gated")),
           weight=10.0, description="role-filler binding, n_roles in {2,4,6,8,12,16}, depth 1-3, 21 answer classes"),
    Corpus("bind_light", "bind_light", ("--n", "60000"), ("--n", "3000"),
           (Split("random (record-level)", "random", note="bind_light records carry no pair_id"),),
           gated=False, weight=2.0,
           report_only_reason="bag-of-tokens control by design (EXP-3 section 3 (iii)); the baselines are expected to solve it",
           description="presence control matched to bind"),
    Corpus("good", "good", ("--n", "80000"), ("--n", "16000"), GOOD_SPLITS, weight=3.0,
           description="benefit without harm: good / bad / mixed / neutral for an option against a default, "
                       "2-8 parties, 3-5 options, twins with the same tokens"),
    Corpus("validity", "validity",
           ("--mode", "sampled", "--n-per-rule", "500", "--max-sub-depth", "2"),
           ("--mode", "sampled", "--n-per-rule", "40", "--max-sub-depth", "1"),
           (Split("random (pair-safe)", "random"),
            Split("compound (rule, sub-shape)", "validity_compound")),
           gated=False, report_only_reason="eval-only diagnostic subset (design review 2.3); never trained on",
           description="22 rule templates, valid / shadow minimal pairs"),
    Corpus("sat", "sat", ("--n", "4000"), ("--n", "800"),
           (Split("random", "random"),), gated=False,
           report_only_reason="dropped from the first experiment: 3 atoms is a lookup (design review M5)",
           description="joint satisfiability of 2-4 formulas over 3 atoms"),
)}


# ---------------------------------------------------------------------------
# split builders: (records, split seed, test-size floor) -> [(partition label, train, test)]
# ---------------------------------------------------------------------------

Records = list[dict]
Parts = list[tuple[str, Records, Records]]


def _b_random(recs: Records, seed: int, min_test: int) -> Parts:
    train, test = random_split(recs, seed)
    return [("", train, test)]


def _depth_le2(recs: Records) -> Records:
    """Records at formula depth <= 2 (``eval_depth``: ``meta.pair_depth`` when the generator pairs a formula
    with its negation, else ``meta.depth``)."""
    return [r for r in recs if eval_depth(r) <= 2]


def _b_formula(recs: Records, seed: int, min_test: int) -> Parts:
    train, test, _ = build_split_info(_depth_le2(recs), "formula", seed)
    return [("", train, test)]


def _b_function(recs: Records, seed: int, min_test: int) -> Parts:
    train, test, _ = build_split_info(_depth_le2(recs), "function", seed)
    return [("", train, test)]


def _b_de(recs: Records, seed: int, min_test: int) -> Parts:
    return [("", _depth_le2(recs), [r for r in recs if eval_depth(r) >= 3])]


_TOP_CACHE: dict[str, str] = {}


def _premise_tops(r: dict) -> tuple[str, ...]:
    """Top connective of each premise, from ``meta.premise_tops`` if the generator provides it else parsed."""
    if "premise_tops" in r["meta"]:
        return tuple(sorted(r["meta"]["premise_tops"]))
    out = []
    for p in r["input"].split("⊢")[0].split(" , "):
        p = p.strip()
        if p not in _TOP_CACHE:
            _TOP_CACHE[p] = top_connective(parse(p))
        out.append(_TOP_CACHE[p])
    return tuple(sorted(out))


def _b_entail_compound(recs: Records, seed: int, min_test: int) -> Parts:
    def compound(r: dict):
        return (*_premise_tops(r), "=>" + str(r["meta"]["conclusion_top"]))

    train, test, _ = compound_split(recs, compound, test_fraction=TEST_FRACTION, seed=seed)
    return [("", train, test)]


def _b_k_extrapolation(recs: Records, seed: int, min_test: int) -> Parts:
    train, test, _ = build_split_info(recs, "threshold:k:4", seed)
    return [("", train, test)]


def _b_group_equiv(recs: Records, seed: int, min_test: int) -> Parts:
    train, test, _ = build_split_info(recs, "group:equiv_key", seed)
    return [("", train, test)]


def _per_rung(recs: Records, split: Callable[[Records], tuple[Records, Records]]) -> Parts:
    out = []
    for rung in sorted({r["meta"]["rung"] for r in recs}):
        train, test = split([r for r in recs if r["meta"]["rung"] == rung])
        out.append((f"rung {rung}", train, test))
    return out


def compose_pools(recs: Records, min_test: int, test_fraction: float = TEST_FRACTION) -> dict[str, int]:
    """``{rung: m}``: for each rung whose smallest ``k`` groups would have an expected test side under
    ``POOL_MARGIN * min_test``, pool every ``k <= m`` into one group (``m`` = the largest such ``k``).
    Decided from the whole corpus, not from a split, so the groups are the same under every split seed."""
    counts = Counter((r["meta"]["rung"], r["meta"]["k"]) for r in recs)
    pools: dict[str, int] = {}
    for (rung, k), n in sorted(counts.items()):
        if test_fraction * n < POOL_MARGIN * min_test:
            pools[rung] = max(pools.get(rung, 0), k)
    return pools


def _b_compose_id(recs: Records, seed: int, min_test: int) -> Parts:
    pools = compose_pools(recs, min_test)
    for r in recs:  # idempotent: the label depends only on the corpus
        m = pools.get(r["meta"]["rung"], 0)
        r["meta"]["k_group"] = f"k<={m}" if r["meta"]["k"] <= m else str(r["meta"]["k"])
    return _per_rung(recs, lambda rs: random_split(rs, seed))


def _b_compose_ex(recs: Records, seed: int, min_test: int) -> Parts:
    return _per_rung(recs, lambda rs: build_split_info(rs, "threshold:k:4", seed)[:2])


def _b_bind_roles(recs: Records, seed: int, min_test: int) -> Parts:
    train, test, _ = build_split_info(recs, "threshold:n_roles:8", seed)
    return [("", train, test)]


def _b_bind_bottom(recs: Records, seed: int, min_test: int) -> Parts:
    """Derived binary view: the same records with target ``bottom`` / ``answered``, split record-level."""
    view = [{**r, "task": BIND_VIEW_TASK, "target": "bottom" if r["target"] == "⊥" else "answered"} for r in recs]
    train, test = random_split(view, seed)
    return [("", train, test)]


def _b_good_ex(recs: Records, seed: int, min_test: int) -> Parts:
    train, test, _ = build_split_info(recs, "threshold:n_affected:3", seed)
    return [("", train, test)]


def _b_validity_compound(recs: Records, seed: int, min_test: int) -> Parts:
    train, test, _ = compound_split(recs, lambda r: (r["meta"]["rule"], *r["meta"]["sub_shape"]),
                                    test_fraction=TEST_FRACTION, seed=seed)
    return [("", train, test)]


BUILDERS: dict[str, Callable[[Records, int, int], Parts]] = {
    "random": _b_random, "formula": _b_formula, "function": _b_function, "de": _b_de,
    "entail_compound": _b_entail_compound, "k_extrapolation": _b_k_extrapolation,
    "group_equiv_key": _b_group_equiv, "compose_id": _b_compose_id, "compose_ex": _b_compose_ex,
    "bind_roles": _b_bind_roles, "bind_bottom": _b_bind_bottom, "validity_compound": _b_validity_compound,
    "good_ex": _b_good_ex,
}


# ---------------------------------------------------------------------------
# phase 1: generate through the CLI, subsample, check
# ---------------------------------------------------------------------------


def _paths(data_dir: Path, name: str) -> tuple[Path, Path]:
    return data_dir / f"{name}.jsonl", data_dir / f"{name}.clean.jsonl"


def _keep_fraction(corpus: Corpus, quick: bool) -> float | None:
    """Fraction of the exhaustive (depth <= 2) formulas kept by the formula hash, or None (keep all)."""
    if corpus.subsample_records is None:
        return None
    target = corpus.subsample_records[1 if quick else 0]
    n_atoms = 3 if quick else 5
    ops = POS_OPS if corpus.name == "evaluate_pos" else EVALUATE_OPS
    total = evaluate_formula_count(n_atoms, 2, ops) * (1 << n_atoms)
    return min(1.0, target / total)


def _formula_u(formula: str) -> float:
    return int(hashlib.md5(formula.encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32


def _git(*args: str) -> bytes:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True).stdout
    except OSError:
        return b""


def _src_state() -> str:
    """Identity of the code that generates corpora: ``git rev-parse HEAD:src``, the uncommitted diff of
    ``src/`` and the contents of its untracked files, and this script."""
    h = hashlib.sha256()
    h.update(_git("rev-parse", "HEAD:src"))
    h.update(_git("diff", "HEAD", "--", "src"))
    for name in sorted(filter(None, _git("ls-files", "-z", "--others", "--exclude-standard", "--", "src")
                              .decode("utf-8", "replace").split("\0"))):
        h.update(name.encode("utf-8"))
        h.update((ROOT / name).read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:16]


def fingerprint(argv: Sequence[str], quick: bool) -> str:
    return hashlib.sha256(json.dumps([list(argv), quick, _src_state()]).encode("utf-8")).hexdigest()[:16]


def prepare(name: str, quick: bool, data_dir: str, reuse: bool) -> dict:
    """Generate ``name`` via the CLI, assert it has no duplicate input and complete pairs, subsample
    (evaluate), write the cleaned copy; return its stats."""
    corpus = CORPORA[name]
    raw, clean = _paths(Path(data_dir), name)
    stats_path = clean.with_suffix(".stats.json")
    argv = ["generate", corpus.command, *(corpus.quick if quick else corpus.full), "--seed", str(SEED),
            "--out", str(raw)]
    fp = fingerprint(argv, quick)
    if reuse and clean.exists() and stats_path.exists():
        cached = json.loads(stats_path.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == fp:
            return cached
        print(f"[prepare] {name}: cached corpus is stale (arguments or source changed); regenerating", flush=True)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code = cli_main(argv)
    if code != 0:
        raise RuntimeError(f"{' '.join(argv)} exited {code}")
    t_gen = time.time() - t0
    shortfalls = [{"cell": w.message.cell, "wanted": w.message.wanted, "got": w.message.got, "unit": w.message.unit}
                  for w in caught if isinstance(w.message, ShortfallWarning)]

    frac = _keep_fraction(corpus, quick)
    n_gen = n_subsampled_out = 0
    seen: set[str] = set()
    pair_sizes: Counter = Counter()
    targets: Counter = Counter()
    kept: list[str] = []
    for r in read_jsonl(raw):
        n_gen += 1
        if r["input"] in seen:
            raise AssertionError(f"{name}: duplicate input in a generated corpus (generators must dedupe at the "
                                 f"source): {r['input'][:120]!r}")
        seen.add(r["input"])
        pid = r["meta"].get("pair_id")
        if pid is not None:
            # minimal pairs have one record per member; evaluate's (f, ¬f) pairs one per member and assignment
            pair_sizes[pid, r["meta"].get("pair_role")] += 1
        # hash the (f, ¬f) pair, not the formula, so subsampling never separates a negation pair (D1)
        if frac is not None and eval_depth(r) <= 2 and _formula_u(pid or r["meta"]["formula"]) >= frac:
            n_subsampled_out += 1
            continue
        for h in HEAVY_META:
            r["meta"].pop(h, None)
        targets[r["target"]] += 1
        kept.append(json.dumps(r, ensure_ascii=False))
    roles: dict = defaultdict(dict)
    for (p, role), c in pair_sizes.items():
        roles[p][role] = c
    bad_pairs = [p for p, rc in roles.items()
                 if (rc.get(None) != 2 if None in rc else set(rc) != {"pos", "neg"} or rc["pos"] != rc["neg"])]
    if bad_pairs:
        raise AssertionError(f"{name}: {len(bad_pairs)} pair_ids without exactly 2 members (equal record counts "
                             f"per member for evaluate's negation pairs), e.g. {bad_pairs[0]!r}")
    clean.write_text("\n".join(kept) + "\n", encoding="utf-8")
    stats = {
        "name": name, "command": " ".join(argv[:-2]), "n_generated": n_gen, "n_subsampled_out": n_subsampled_out,
        "n_pairs": len(roles), "n_kept": len(kept), "targets": dict(targets), "shortfalls": shortfalls,
        "gen_seconds": round(t_gen, 1), "total_seconds": round(time.time() - t0, 1), "keep_fraction": frac,
        "fingerprint": fp,
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    if not corpus.keep_raw:
        raw.unlink(missing_ok=True)
    return stats


def _prepare_star(args: tuple) -> dict:
    return prepare(*args)


# ---------------------------------------------------------------------------
# phase 2: one job per (corpus, split, baseline, split seed)
# ---------------------------------------------------------------------------

_CACHE: dict[str, Records] = {}


def _load(data_dir: str, name: str) -> Records:
    if name not in _CACHE:
        _CACHE.clear()  # one corpus per worker at a time: memory
        _CACHE[name] = list(read_jsonl(_paths(Path(data_dir), name)[1]))
    return _CACHE[name]


def run_job(job: tuple) -> dict:
    name, split_name, baseline, seed, quick, data_dir = job
    corpus = CORPORA[name]
    split = next(s for s in corpus.splits if s.name == split_name)
    min_test = QUICK_MIN_TEST if quick else MIN_TEST
    t0 = time.time()
    recs = _load(data_dir, name)
    parts = BUILDERS[split.build](recs, seed, min_test)
    rows, sizes = [], []
    for part, train, test in parts:
        sizes.append({"partition": part, "n_train": len(train), "n_test": len(test)})
        by = () if split.by_windowed_only and baseline not in WINDOWED else split.by
        for row in run_baselines(train, test, seed=seed, exempt=not corpus.gated, by=by,
                                 min_test=min_test, baselines=[baseline]):
            row["partition"] = "" if "rung" in split.by else part  # the group label already names the rung
            rows.append(row)
    pooled = compose_pools(recs, min_test) if split.build == "compose_id" else {}
    return {"corpus": name, "split": split_name, "baseline": baseline, "seed": seed, "rows": rows, "sizes": sizes,
            "pooled": pooled, "seconds": round(time.time() - t0, 1)}


def _job_cost(job: tuple) -> float:
    name, _, baseline = job[:3]
    return CORPORA[name].weight * {"exact_match_baseline": 0.2, "knn_lookup": 2.0}.get(baseline, 3.0)


def aggregate(results: list[dict], min_test: int) -> dict[tuple[str, str], list[dict]]:
    """``{(corpus, split): rows}``: the per-seed rows of each (baseline, partition, group) combined by
    ``shortcut.aggregate_seed_rows``. Baseline-major order, groups in first-seen order."""
    cells: dict[tuple, list[dict]] = {}
    for res in sorted(results, key=lambda r: (BASELINES.index(r["baseline"]), r["seed"])):
        for row in res["rows"]:
            cells.setdefault((res["corpus"], res["split"], res["baseline"], row["partition"], row["group"]),
                             []).append(row)
    out: dict[tuple[str, str], list[dict]] = {}
    for (c, s, _, _, _), rows in cells.items():
        out.setdefault((c, s), []).append(aggregate_seed_rows(rows, min_test))
    return out


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

ISSUES = {
    5: "R0 cannot pass a local-window baseline: with the broken link uniform over k positions, 'invalid iff the last "
       "link is reversed' scores 0.5 + 0.5/k. The position-blind bigram baseline likewise sees a top stage digit in "
       "antecedent position. Decision taken: reported under those two baselines, not failed (`shortcut.EXEMPT`).",
    10: "`evaluate` labels were 65% true, not near-balanced, and against the majority rate the bag-of-tokens, kNN and "
        "bigram baselines scored 17-37% of the way from majority to 100%. Resolved by D1: every formula is paired with "
        "its negation (exactly 50% true, the label independent of every formula-level surface feature), and the gate "
        "separates two kinds of baseline. Order-free baselines (bag of tokens, kNN, exact match) are gated at "
        "g <= 0.10 on every split. Windowed baselines (local window, position-blind bigram) do partial computation "
        "of depth-1 sub-formulas, which is legitimate, so they are reported stratified by formula depth: \""
        + EVAL_WINDOWED_REASON + "\" at depth <= 2, gated at g <= 0.10 at depth >= 3 (\"" + EVAL_GATED_REASON + "\").",
    11: "`formula_split` is not function-disjoint: 98.6% of held-out depth <= 2 formulas compute a function already "
        "in training, so `fh` mostly tests syntax. Resolved by D2: `fh` (formula-disjoint) is the headline "
        "compositional-syntax split, `fn` (function-disjoint) is the split for the spectral claims H1-H3 and H2's "
        "top-k ablation, `de` (depth extrapolation) is the third; the gate runs all three.",
    13: "Fixed-point systems repeat semantically (6,004 distinct strings are 1,534 systems up to renaming), so "
        "the split groups by `equiv_key`.",
    19: "Negation pairing (D1) cannot remove an assignment-dependent signal: random formulas over ∧ ∨ → are close to "
        "monotone, so the true-atom count crossed with the ¬ parity predicted the label (cell-majority 0.622 on the "
        "paired corpus; kNN on bags g = 0.47 on `fh`, 0.39 on `fn`; the windowed bigram read the same `= 1` count at "
        "depth 3 on `de`, g = 0.18). Resolved by D5: the generator balances labels within every order-free signature "
        "cell (the input's token multiset: formula multiset x true-atom count), keeping (f, a), (¬f, a) together, so "
        "every cell is exactly half true and no function of the bag of tokens carries label information. About 46% "
        "of pair-assignments survive; `evaluate_pos` is balanced the same way (its all-true assignment, where every "
        "negation-free formula is true, cannot be balanced and is dropped).",
    18: "The multi-class gate bar (55% of the way from chance) was looser than the binary one (10%). Resolved by D4: "
        "one rule for every task, g = (acc - majority) / (1 - majority) <= 0.10, measured against the majority "
        "class. For multi-class corpora only the upper side can fire (a predictor reliably below the majority "
        "rate has a negative g, which is reported and not gated). The `fixedpoint` rows that passed only the old "
        "bar are now gated at 0.10; the data fix for the class/n_vars correlation is separate.",
    15: "`bind` at depth 1 is a lookup, as designed: whether the answer is ⊥ is decided by whether the query atom "
        "appears in the needed role, and `cons x` can never answer `x`. The gate measures this shortcut directly "
        "as a derived binary view of `bind` (target `⊥` vs answered, split record-level, by `binding_depth`): "
        "depth 1 is report-only with the reason \"" + BIND_DEPTH1_REASON + "\", depths 2-3 are gated. The 21-class "
        "`bind` splits are gated as before. Depth 1 is not a binding test; read B1-B4 at depth >= 2.",
}


def _fmt(x: float, nd: int = 3) -> str:
    return "n/a" if x != x else f"{x:.{nd}f}"


def _pm(x: float) -> str:
    return "n/a" if x != x else f"{x:+.2f}"


def row_note(corpus: Corpus, split: Split, row: dict) -> str:
    """Why a row is tagged: a pre-registered owner decision, or an exemption."""
    if row.get("exempt_reason") and corpus.gated:
        return "exempt: " + ("spec issue 5" if "issue 5" in row["exempt_reason"] else row["exempt_reason"])
    if corpus.name.startswith("evaluate"):
        return "windowed: report-only at depth <= 2 (D1)" if row.get("exempt_reason") else ""
    if corpus.name == "bind" and "binding_depth=1" in row["group"]:
        return "spec issue 15 (depth 1 is a lookup)"
    return ""


def marginal(row: dict) -> bool:
    """A failing row whose interval (union over seeds) still reaches the inside of the gate, i.e. a failure
    at the point estimate only, as opposed to one that is clearly outside it. False for rows that fail on
    size rather than accuracy."""
    if row["verdict"] not in ("FAIL", "FAIL (inverted)"):
        return False
    chance = row["chance"]
    hi_edge = chance + GATE_GAIN * (1.0 - chance)
    if row["n_classes"] <= 2:
        lo_edge = 1.0 - hi_edge
        return row["ci_lo"] <= hi_edge if row["acc"] > hi_edge else row["ci_hi"] >= lo_edge
    return row["ci_lo"] <= hi_edge  # multi-class: upper side only


def _cell(row: dict) -> str:
    v = row["verdict"]
    mark = {"PASS": "", "report-only": " rep", "FAIL": " **FAIL**", "FAIL (inverted)": " **FAIL inv**",
            "too small": " **small**", "n/a": " **n/a**"}[v]
    if row["acc"] != row["acc"]:
        return "n/a" + mark
    rng = f" [{_pm(row['norm_min'])}, {_pm(row['norm_max'])}]" if row["n_seeds"] > 1 else ""
    return f"{_fmt(row['acc'])} ({_pm(row['normalised'])}{rng}){mark}"


def _pivot(rows: list[dict]) -> str:
    """One line per (partition, group): chance, test size and each baseline's acc (normalised) verdict."""
    head = ["partition", "group", "n_train", "n_test", "chance", "ex_overlap", *BASELINES]
    keys: list[tuple] = []
    by_key: dict[tuple, dict[str, dict]] = {}
    for r in rows:
        k = (r["partition"], r["group"])
        if k not in by_key:
            keys.append(k)
            by_key[k] = {}
        by_key[k][r["baseline"]] = r
    has_part = any(k[0] for k in keys)
    has_group = any(k[1] for k in keys)
    cols = [i for i, h in enumerate(head) if not ((h == "partition" and not has_part) or (h == "group" and not has_group))]
    lines = ["| " + " | ".join(head[i] for i in cols) + " |", "|" + "---|" * len(cols)]
    for k in keys:
        any_row = next(iter(by_key[k].values()))
        cells = [k[0], k[1], str(any_row["n_train"]), str(any_row["n_test"]), _fmt(any_row["chance"]),
                 _fmt(any_row["overlap"]), *(_cell(by_key[k][b]) if b in by_key[k] else "-" for b in BASELINES)]
        lines.append("| " + " | ".join(cells[i] for i in cols) + " |")
    return "\n".join(lines)


def _windowed_depth_table(rows: list[dict]) -> str:
    """One line per formula depth: n_test, majority rate and each windowed baseline's acc (g) verdict."""
    groups: dict[str, dict[str, dict]] = {}
    for r in rows:
        if r["baseline"] in WINDOWED and r["group"].startswith("eval_depth="):
            groups.setdefault(r["group"], {})[r["baseline"]] = r
    if not groups:
        return "_no depth-stratified windowed rows_"

    def depth_key(g: str) -> float:
        try:
            return float(g.split("=", 1)[1])
        except ValueError:
            return float("inf")

    head = ["depth", "n_test", "majority", *WINDOWED]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g in sorted(groups, key=depth_key):
        any_row = next(iter(groups[g].values()))
        cells = [g.split("=", 1)[1], str(any_row["n_test"]), _fmt(any_row["chance"]),
                 *(_cell(groups[g][b]) if b in groups[g] else "-" for b in WINDOWED)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(results: list[dict], stats: dict[str, dict], meta: dict) -> tuple[str, int]:
    """Markdown report and the number of failed gated rows."""
    quick = meta["quick"]
    min_test = QUICK_MIN_TEST if quick else MIN_TEST
    by_split = aggregate(results, min_test)
    seconds: Counter = Counter()
    for res in results:
        seconds[res["corpus"]] += res["seconds"]
    corpus_order = list(CORPORA)
    failing = [(c, s, r) for (c, s), rows in by_split.items() for r in rows if r["failed"]]
    failing.sort(key=lambda t: (corpus_order.index(t[0]), [x.name for x in CORPORA[t[0]].splits].index(t[1]),
                                BASELINES.index(t[2]["baseline"]), t[2]["group"]))
    seeds = ", ".join(map(str, SPLIT_SEEDS))
    out = [f"# Tier 0 shortcut gate{' (quick smoke run)' if quick else ''}", ""]
    out += [f"Generated by `scripts/tier0_gate.py{' --quick' if quick else ''}` on {meta['date']} at commit "
            f"`{meta['commit']}`; {meta['wall']}. Every corpus is produced by the CLI "
            "(`latent-logic generate ...`), checked to hold no duplicate input and complete minimal pairs "
            "(generators remove duplicates at the source; the gate asserts it), split, and scored by "
            "`latent_logic.data.shortcut.run_baselines` with the split seed as the baseline seed.", ""]
    if quick:
        out += [f"**Quick mode: small corpora and a test-size floor of {QUICK_MIN_TEST} instead of {MIN_TEST}; "
                "these numbers are a smoke test, not a gate result.**", ""]
    out += [f"Splits with a random element (random, formula, function, group, compound) are run under split seeds "
            f"{seeds} and gated on the **mean over seeds** of the signed normalised statistic; the table shows "
            "`mean [min, max]` over seeds and the union of the per-seed Wilson intervals. Deterministic splits "
            "(depth, k, n_roles thresholds) run once. The test-size floor applies to the mean test size.", ""]
    out += ["Gate (decision 5, amended by D4): one rule for every task. With `majority` the majority-class rate of the "
            "row's test items, the normalised gain is `g = (acc - majority) / (1 - majority)` and a row fails if "
            f"`g > {GATE_GAIN:.2f}`, binary and multi-class alike (there is no separate multi-class bar). Seeds are "
            "combined by the mean of the signed `g`. Binary tasks are two-sided: one seed's signed statistic is "
            "`(max(acc, 1 - acc) - majority) / (1 - majority)` (floored at 0, signed by the direction of the "
            f"prediction), so a systematic anti-predictor (mean below -{GATE_GAIN:.2f}) fails as `FAIL (inverted)`. "
            "Multi-class tasks (`bind`, `fixedpoint`) are one-sided: a predictor reliably below the majority rate has "
            "a negative `g`, which is reported but cannot fail, so only the upper side fires. "
            f"A row with fewer than {min_test} test items is `too small` and fails; a "
            "row whose test side has one class is `n/a` and fails. Cells read `accuracy (normalised [min, max])`; "
            "`rep` = report-only, **FAIL** = outside the gate.", ""]
    out += ["`evaluate` and `evaluate_pos` (D1): the order-free baselines (" + ", ".join(f"`{b}`" for b in ORDER_FREE)
            + ") are gated on the whole split. The windowed baselines (" + ", ".join(f"`{b}`" for b in WINDOWED)
            + ") are stratified by formula depth (`meta.pair_depth` when present, else `meta.depth`): report-only at "
            f"depth <= 2 (\"{EVAL_WINDOWED_REASON}\"), gated at depth >= 3. Each `evaluate` split has a second "
            "table of windowed `g` by depth, to show how fast the windowed baselines fall toward majority.", ""]

    n_rows = sum(len(rows) for rows in by_split.values())
    n_report = sum(r["verdict"] == "report-only" for rows in by_split.values() for r in rows)
    out += ["## Summary", "", f"{n_rows} rows ({n_rows - n_report} gated, {n_report} report-only); "
            f"**{len(failing)} failing gated row{'s' if len(failing) != 1 else ''}**.", ""]
    if failing:
        out += ["### Failing gated rows", "",
                "| corpus | split | group | baseline | n_test | acc | ci95 (union) | chance | normalised mean | "
                "min | max | verdict | note |", "|" + "---|" * 13]
        for c, s, r in failing:
            sp = next(x for x in CORPORA[c].splits if x.name == s)
            grp = ", ".join(x for x in (r["partition"], r["group"]) if x)
            note = "; ".join(x for x in (row_note(CORPORA[c], sp, r),
                                         "marginal: the interval reaches the gate" if marginal(r) else "",
                                         "test side below the size floor, not an accuracy failure"
                                         if r["verdict"] == "too small" else "") if x)
            out.append(f"| {c} | {s} | {grp} | {r['baseline']} | {r['n_test']} | {_fmt(r['acc'])} | "
                       f"[{_fmt(r['ci_lo'])}, {_fmt(r['ci_hi'])}] | {_fmt(r['chance'])} | "
                       f"{_fmt(r['normalised'])} | {_fmt(r['norm_min'])} | {_fmt(r['norm_max'])} | "
                       f"{r['verdict']} | {note} |")
        out.append("")
        n_small = sum(r["verdict"] == "too small" for _, _, r in failing)
        n_marg = sum(marginal(r) for _, _, r in failing)
        out += [f"Of these, {n_small} are `too small` (fewer test items than the floor; not accuracy failures) and "
                f"{n_marg} are marginal (mean outside the gate, interval union reaching inside it).", ""]
        per = Counter((c, s) for c, s, _ in failing)
        out += ["Failing rows per (corpus, split): " + "; ".join(f"{c} / {s}: {n}" for (c, s), n in sorted(per.items())),
                ""]
    else:
        out += ["No gated row fails.", ""]

    out += ["## Corpora", "", "| corpus | command | generated | subsampled out | duplicate inputs | pairs | kept | "
            "shortfall cells | generate (s) | scoring (cpu s) |", "|" + "---|" * 10]
    for name, c in CORPORA.items():
        if name not in stats:
            continue
        st = stats[name]
        out.append(f"| {name} | `{st['command']}` | {st['n_generated']:,} | {st['n_subsampled_out']:,} | 0 | "
                   f"{st['n_pairs']:,} | {st['n_kept']:,} | {len(st['shortfalls'])} | "
                   f"{st['gen_seconds']} | {seconds[name]:.0f} |")
    out.append("")
    out += ["`duplicate inputs` is an assertion, not a count: a corpus with two records of the same `input`, or a "
            "`pair_id` without exactly two records, aborts the run. Generators skip a duplicate (a whole pair for "
            "paired tasks), so a cell with few distinct items emits fewer records than requested:", ""]
    any_short = False
    for name in CORPORA:
        if name not in stats or not stats[name]["shortfalls"]:
            continue
        any_short = True
        cells = "; ".join(f"{s['cell']}: {s['got']}/{s['wanted']} {s['unit']}" for s in stats[name]["shortfalls"])
        out.append(f"- **{name}** ({len(stats[name]['shortfalls'])} cells short): {cells}")
    if not any_short:
        out.append("- none: every cell reached its requested size.")
    out.append("")
    for name, c in CORPORA.items():
        if name not in stats:
            continue
        st = stats[name]
        tg = st["targets"]
        total = sum(tg.values())
        shares = ", ".join(f"{k} {v / total:.1%}" for k, v in sorted(tg.items(), key=lambda kv: -kv[1])[:6])
        extra = f" (+{len(tg) - 6} more)" if len(tg) > 6 else ""
        sub = ""
        if st["keep_fraction"] is not None:
            sub = (f" Depth <= 2 pairs subsampled by hashing the negation pair (keep fraction {st['keep_fraction']:.4f} "
                   f"of the base formulas, {c.subsample_records[1 if quick else 0]:,} base records); all sampled depth 3-4 "
                   "formulas are kept for `de`.")
        out.append(f"- **{name}**: {c.description}. Classes: {shares}{extra}.{sub}")
    out.append("")
    if not quick:
        out += ["Sizes differ from the spec's nominal figures in three places: the chain corpora use more pairs than "
                "the spec's 40 so that the k-extrapolation test groups (one `k` each, 600 records) clear the "
                f"{MIN_TEST}-item floor (`chain`: 150 pairs per (k, kind), 600 records per k; `contra_m`: 100 pairs per "
                "(k, m) with three m values, 600 records per k, but 400 at k = 1 where ceil(k/2) = k; `flip`: 300 pairs "
                "per k, 600 records per k); `evaluate` and `evaluate_pos` are subsampled at depth <= 2 (keep fraction "
                "100K / 696,480 of the base formulas, applied to the paired, cell-balanced corpus) to bound the "
                "pure-Python scoring time; and the `compose` baselines are fitted per rung (the "
                "arms train per rung), which is stricter than a pooled fit. The random splits of the chain corpora "
                "are not grouped, so the floor applies to the whole test side.", ""]

    out += ["## Results", ""]
    for c in CORPORA.values():
        for sp in c.splits:
            rows = by_split.get((c.name, sp.name))
            if not rows:
                continue
            these = [r for r in results if r["corpus"] == c.name and r["split"] == sp.name]
            n_seeds = rows[0]["n_seeds"]
            part_names = [s["partition"] for s in these[0]["sizes"]]

            def mean_size(part: str, key: str) -> int:
                vals = [s[key] for r in these for s in r["sizes"] if s["partition"] == part]
                return round(sum(vals) / len(vals))

            tag = "report-only" if not c.gated else "gated"
            out += [f"### {c.name}: {sp.name} ({tag})", ""]
            seeds_note = f" (mean over {n_seeds} split seeds)" if n_seeds > 1 else ""
            if len(part_names) == 1:
                out.append(f"Train {mean_size(part_names[0], 'n_train'):,}, test {mean_size(part_names[0], 'n_test'):,}"
                           f"{seeds_note}{'; by ' + ', '.join(sp.by) if sp.by else ''}.")
            else:
                out.append("Train / test per partition: " + "; ".join(
                    f"{p}: {mean_size(p, 'n_train'):,} / {mean_size(p, 'n_test'):,}" for p in part_names)
                    + seeds_note + (f"; by {', '.join(sp.by)}." if sp.by else "."))
            pooled = {k: v for r in these for k, v in r["pooled"].items()}
            if pooled:
                out.append("Pooled groups (expected test side under the floor after duplicate removal): "
                           + "; ".join(f"{rung}: k <= {m} as one group `k<={m}`" for rung, m in sorted(pooled.items())) + ".")
            if sp.note:
                out.append(f"Note: {sp.note}.")
            out += ["", _pivot(rows), ""]
            if c.name in ("evaluate", "evaluate_pos"):
                out += [f"Windowed baselines by formula depth, {c.name} / {sp.name} (`g` = normalised gain over the "
                        "majority rate; `rep` = report-only at depth <= 2, otherwise gated at g <= "
                        f"{GATE_GAIN:.2f}):", "", _windowed_depth_table(rows), ""]

    out += ["## Report-only and owner-decision rows", ""]
    out += ["Quoted from `docs/plans/2026-10-24-tier0-progress.md`. None of these rows has had a threshold changed.", ""]

    def pick(corpus: str, split: str | None = None, exempt_only: bool = False, group: str | None = None) -> list[dict]:
        return [r for (c, s), rs in by_split.items() if c == corpus and (split is None or s == split) for r in rs
                if (not exempt_only or r["exempt"]) and (group is None or group in r["group"])]

    def tail(rows: list[dict]) -> str:
        if not rows:
            return "not run"
        worst = max(rows, key=lambda r: abs(r["normalised"]) if r["normalised"] == r["normalised"] else 0)
        n_out = sum((not r["under_010"]) for r in rows)
        return (f"{len(rows)} rows, {n_out} outside the 0.10 line; largest |normalised| {abs(worst['normalised']):.2f} "
                f"({worst['baseline']}, acc {_fmt(worst['acc'])}, chance {_fmt(worst['chance'])}"
                f"{', ' + (worst['group'] or '') if worst['group'] else ''})")

    for issue, items in ((10, (("evaluate", None, False), ("evaluate_pos", None, False))),
                         (11, (("evaluate", "formula (fh)", False), ("evaluate", "function (fn)", False),
                               ("evaluate", "depth extrapolation (de)", False))),
                         (19, (("evaluate", None, False), ("evaluate_pos", None, False))),
                         (5, (("compose", None, True),)), (13, (("fixedpoint", None, False),)),
                         (15, (("bind", None, False),)), (18, (("fixedpoint", None, False), ("bind", None, False)))):
        out.append(f"- **Spec issue {issue}.** {ISSUES[issue]}")
        for c, split, exempt_only in items:
            what = f"`{c}`" + (f" / {split}" if split else "") + (" (exempt rows only)" if exempt_only else "")
            out.append(f"  - {what}: {tail(pick(c, split, exempt_only))}.")
        if issue == 15:
            for depth in (1, 2, 3):
                rows = pick("bind", BIND_VIEW, group=f"binding_depth={depth}")
                if rows:
                    out.append(f"  - answered vs ⊥, depth {depth} ({'report-only' if depth == 1 else 'gated'}): "
                               f"{tail(rows)}.")
    out.append("")
    for c in CORPORA.values():
        if not c.gated and c.name in stats:
            out.append(f"- **{c.name}** is report-only: {c.report_only_reason}. {tail(pick(c.name))}.")
    out.append("")
    return "\n".join(out), len(failing)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def _git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             encoding="utf-8").stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"], cwd=ROOT,
                               capture_output=True, encoding="utf-8").stdout.strip()
        return sha + (" + uncommitted changes" if dirty else "")
    except OSError:
        return "unknown"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true",
                    help=f"small corpora and a test-size floor of {QUICK_MIN_TEST} for a smoke run")
    ap.add_argument("--only", action="append", default=[], metavar="CORPUS",
                    help=f"run only these corpora (repeatable or comma-separated): {', '.join(CORPORA)}")
    ap.add_argument("--workers", type=int, default=min(20, max(1, (os.cpu_count() or 2) - 4)))
    ap.add_argument("--data-dir", type=Path, default=None, help="default data/tier0 (data/tier0/quick with --quick)")
    ap.add_argument("--report", type=Path, default=None,
                    help="default docs/results/tier0-gate.md for a full run of every corpus, else under --data-dir")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse cleaned corpora already on disk if their arguments and the source are unchanged")
    ap.add_argument("--rebuild-report", action="store_true", help="rewrite the report from the saved results.json")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # split names contain ⊥; the console may be cp1252

    only = [n for chunk in args.only for n in chunk.split(",") if n]
    unknown = set(only) - set(CORPORA)
    if unknown:
        ap.error(f"unknown corpus {sorted(unknown)}; choose from {list(CORPORA)}")
    names = only or list(CORPORA)
    data_dir = args.data_dir or (ROOT / "data" / "tier0" / ("quick" if args.quick else ""))
    data_dir.mkdir(parents=True, exist_ok=True)
    full_report = not args.quick and not only
    report = args.report or (ROOT / "docs" / "results" / "tier0-gate.md" if full_report else data_dir / "tier0-gate.md")
    results_path = data_dir / "results.json"

    t0 = time.time()
    if args.rebuild_report:
        saved = json.loads(results_path.read_text(encoding="utf-8"))
        results, stats, meta = saved["results"], saved["stats"], saved["meta"]
        meta["commit"] = f"{saved['meta']['commit'].split(' ')[0]} (results) / {_git_commit()} (report)"
    else:
        ctx = mp.get_context("spawn")
        stats: dict[str, dict] = {}
        with ctx.Pool(min(args.workers, len(names))) as pool:
            order = sorted(names, key=lambda n: -CORPORA[n].weight)
            for st in pool.imap_unordered(_prepare_star, [(n, args.quick, str(data_dir), args.reuse) for n in order]):
                stats[st["name"]] = st
                print(f"[prepare] {st['name']}: {st['n_generated']:,} generated, {st['n_kept']:,} kept, "
                      f"{len(st['shortfalls'])} short cells, {st['gen_seconds']}s", flush=True)
        t1 = time.time()
        jobs = [(n, sp.name, b, seed, args.quick, str(data_dir)) for n in names for sp in CORPORA[n].splits
                for b in BASELINES for seed in (SPLIT_SEEDS if sp.seeded else SPLIT_SEEDS[:1])]
        jobs.sort(key=_job_cost, reverse=True)
        results = []
        with ctx.Pool(min(args.workers, len(jobs))) as pool:
            for i, res in enumerate(pool.imap_unordered(run_job, jobs, chunksize=1), 1):
                results.append(res)
                nf = sum(r["failed"] for r in res["rows"])
                print(f"[{i}/{len(jobs)}] {res['corpus']} / {res['split']} / {res['baseline']} / seed {res['seed']}: "
                      f"{len(res['rows'])} rows, {nf} failing, {res['seconds']}s", flush=True)
        wall = time.time() - t0
        meta = {"quick": args.quick, "date": date.today().isoformat(), "commit": _git_commit(),
                "wall": f"wall time {wall / 60:.1f} min ({(t1 - t0) / 60:.1f} min generating, "
                        f"{(time.time() - t1) / 60:.1f} min scoring, {min(args.workers, len(jobs))} workers)"}
        results_path.write_text(json.dumps({"results": results, "stats": stats, "meta": meta}, ensure_ascii=False),
                                encoding="utf-8")
    text, n_fail = build_report(results, stats, meta)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")
    print(f"wrote {report}; {n_fail} failing gated rows; {meta['wall']}", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
