"""Command line: generate task corpora as JSONL.

    latent-logic generate evaluate --max-depth 2 --out data/evaluate.jsonl
    latent-logic generate validity --mode sampled --n-per-rule 500 --out data/validity.jsonl
    latent-logic generate chain --ks 1 2 3 4 5 6 --out data/chain.jsonl
    latent-logic generate sat --n 4000 --out data/sat.jsonl
    latent-logic generate fixedpoint --n 3000 --out data/fixedpoint.jsonl
    latent-logic generate evaluate --max-depth 2 --sample-depths 3 4 --n-per-sampled-depth 2000 --out data/ev.jsonl
    latent-logic generate evaluate_pos --max-depth 2 --out data/evaluate_pos.jsonl
    latent-logic generate chain --ks --families contra_m flip --family-pairs 40 --out data/chain_families.jsonl
    latent-logic generate compose --rungs Z2 S5 --ks 1 2 3 --per-cell 100 --out data/compose.jsonl
    latent-logic generate entail --n 80000 --out data/entail.jsonl
    latent-logic generate entail_pos --n 80000 --out data/entail_pos.jsonl
    latent-logic generate bind --n 60000 --out data/bind.jsonl
    latent-logic generate bind_light --n 60000 --out data/bind_light.jsonl
    latent-logic generate good --n 80000 --out data/good.jsonl
    latent-logic stats data/chain.jsonl

``--style ascii`` (evaluate, validity, chain, sat, fixedpoint, entail) swaps ``¬ ∧ ∨ →`` for
``~ & | ->`` and the turnstile ``⊢`` for ``|-``; ascii records are pure ASCII in ``input`` and
``target``. ``compose``, ``bind``, ``bind_light`` and ``good`` have no ``--style``: their vocabulary is fixed.
Argument errors (an invalid ``--ops`` subset, an infeasible ``--n-roles``) are usage errors (exit 2).
A cell that cannot reach its requested size because it ran out of distinct items prints a
``ShortfallWarning`` to stderr and writes what exists.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

from .io import build_vocab, read_jsonl, write_jsonl
from ..logic.composition import RUNGS
from .tasks import EVALUATE_OPS, EVALUATE_ATOMS, GENERATORS, POS_OPS


def _add_common(p: argparse.ArgumentParser, style: bool = True) -> None:
    p.add_argument("--out", type=Path, required=True)
    if style:
        p.add_argument("--style", choices=["symbolic", "ascii"], default="symbolic")
    p.add_argument("--seed", type=int, default=0)


def _depth_or_none(text: str) -> int | None:
    """``--max-depth``: an integer, or ``none`` for no exhaustive enumeration (sampled depths only)."""
    return None if text.lower() == "none" else int(text)


def _check_ops(parser: argparse.ArgumentParser, task: str, ops: list[str]) -> None:
    """Reject an ``--ops`` subset the task cannot use, before any generation starts."""
    if task.endswith("_pos") and "not" in ops:
        parser.error(f"{task} is the negation-free fragment: --ops may not contain 'not' (got {ops})")
    if task.startswith("entail") and not {"and", "or", "imp"} & set(ops):
        parser.error(f"{task} needs at least one binary connective among and/or/imp in --ops (got {ops})")


def _add_evaluate(p: argparse.ArgumentParser, ops_default: list[str]) -> None:
    _add_common(p)
    p.add_argument("--max-depth", type=_depth_or_none, default=2,
                   help="exhaustive up to this depth (5 atoms: 2 is 1,387,840 negation-paired records, "
                        "43,370 formulas x 32 assignments); 'none' for sampled only")
    p.add_argument("--atoms", nargs="+", default=list(EVALUATE_ATOMS))
    p.add_argument("--ops", nargs="+", choices=list(EVALUATE_OPS), default=ops_default,
                   help="connectives; without 'not' the task is evaluate_pos")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--shuffle-labels", action="store_true",
                   help="EXP-1 section 6 control: permute each formula's labels among its assignments")
    p.add_argument("--sample-depths", type=int, nargs="*", default=[])
    p.add_argument("--n-per-sampled-depth", type=int, default=0)
    p.add_argument("--no-balance-cells", dest="balance_cells", action="store_false",
                   help="skip the D5 balance within token-multiset cells (emit the full paired enumeration; "
                        "labels then carry the true-atom-count signal order-free baselines read)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="latent-logic")
    sub = parser.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("generate", help="generate a task corpus")
    tasks = gen.add_subparsers(dest="task", required=True)

    _add_evaluate(tasks.add_parser("evaluate"), list(EVALUATE_OPS))
    _add_evaluate(tasks.add_parser("evaluate_pos", help="evaluate over the negation-free fragment"), list(POS_OPS))

    p = tasks.add_parser("validity")
    _add_common(p)
    p.add_argument("--mode", choices=["atomic", "sampled"], default="atomic")
    p.add_argument("--n-per-rule", type=int, default=200)
    p.add_argument("--max-sub-depth", type=int, default=1)
    p.add_argument("--keep-degenerate", dest="drop_degenerate", action="store_false",
                   help="keep pairs whose shadow is valid under the substitution")

    p = tasks.add_parser("chain")
    _add_common(p)
    p.add_argument("--ks", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6],
                   help="legacy mp/mt chain lengths; pass '--ks' with no values to emit only --families")
    p.add_argument("--kinds", nargs="+", choices=["mp", "mt"], default=["mp", "mt"])
    p.add_argument("--per-cell", type=int, default=20)
    p.add_argument("--max-distractors", type=int, default=2)
    p.add_argument("--families", nargs="*", choices=["contra_m", "flip"], default=[],
                   help="extra chain families (design review 4.2)")
    p.add_argument("--family-ks", type=int, nargs="+", default=list(range(1, 9)))
    p.add_argument("--family-pairs", type=int, default=40, help="minimal pairs per (k, family, m)")

    p = tasks.add_parser("sat")
    _add_common(p)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--max-depth", type=int, default=2)

    p = tasks.add_parser("fixedpoint")
    _add_common(p)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--n-vars", type=int, nargs="+", default=[2, 3],
                   help="system sizes; one-variable systems are 6 transition tables and live in --probes")
    p.add_argument("--const-prob", type=float, default=0.35,
                   help="probability that a leaf is a truth constant (needed for 'determined' systems)")
    p.add_argument("--no-decorrelate", dest="decorrelate", action="store_false",
                   help="legacy sampler: class-balanced only, surface features left correlated with the class")
    p.add_argument("--probes", action="store_true",
                   help="emit the small probe set (canonical systems + one-variable tables) instead of a corpus")

    p = tasks.add_parser("compose", help="EXP-2 group-composition ladder")
    _add_common(p, style=False)
    p.add_argument("--rungs", nargs="+", required=True, choices=list(RUNGS))
    p.add_argument("--ks", type=int, nargs="+", default=list(range(1, 9)))
    p.add_argument("--orders", nargs="+", choices=["sorted", "shuffled"], default=["sorted", "shuffled"])
    p.add_argument("--per-cell", type=int, default=600, help="minimal pairs per (rung, order, k)")
    p.add_argument("--max-distractors", type=int, default=3)
    p.add_argument("--stage-base", choices=["zero", "random"], default="zero",
                   help="random: each chain starts at a stage drawn from 0..8-k (T1-D13)")
    p.add_argument("--distractors", choices=["uniform", "fill"], default="uniform",
                   help="fill: pad R0/Z2 items to a length drawn up to the k = 8 worst case (T1-D13)")
    p.add_argument("--literal-width", choices=["natural", "fixed"], default="natural",
                   help="fixed: a marker before each positive literal, so no position depends on a sign (T1-D15)")

    for name in ("entail", "entail_pos"):
        p = tasks.add_parser(name, help="entailment, label decorrelated from surface statistics"
                             + (" (negation-free)" if name == "entail_pos" else ""))
        _add_common(p)
        p.add_argument("--n", type=int, default=80000)
        p.add_argument("--n-premises", type=int, nargs="+", default=[1, 2, 3])
        p.add_argument("--max-depth", type=int, default=2)
        p.add_argument("--atoms", nargs="+", default=["p", "q", "r"])
        p.add_argument("--ops", nargs="+", choices=list(EVALUATE_OPS),
                       default=list(POS_OPS if name == "entail_pos" else EVALUATE_OPS))

    for name in ("bind", "bind_light"):
        p = tasks.add_parser(name, help="role-filler binding" if name == "bind"
                             else "bind_light: the bag-of-tokens control (same as bind --control)")
        _add_common(p, style=False)
        p.add_argument("--n", type=int, default=1000)
        p.add_argument("--n-roles", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16])
        if name == "bind":
            p.add_argument("--binding-depth", type=int, nargs="+", default=[1, 2, 3])
            p.add_argument("--control", action="store_true", help="emit bind_light records instead")

    p = tasks.add_parser("good", help="does an option benefit without harm? four classes over an outcome table")
    _add_common(p, style=False)
    p.add_argument("--n", type=int, default=8000, help="records (rounded down to a multiple of 8)")
    p.add_argument("--n-parties", type=int, nargs="+", default=list(range(2, 9)))
    p.add_argument("--n-options", type=int, nargs="+", default=[3, 4, 5])

    st = sub.add_parser("stats", help="summarise a JSONL corpus")
    st.add_argument("path", type=Path)

    args = parser.parse_args(argv)

    if args.cmd == "generate":
        kwargs = {k.replace("-", "_"): v for k, v in vars(args).items() if k not in ("cmd", "task", "out")}
        if "ops" in kwargs:
            _check_ops(parser, args.task, kwargs["ops"])
        try:  # generators validate lazily: pull the first record so a bad argument fails before the file is opened
            stream = iter(GENERATORS[args.task](**kwargs))
            first = next(stream, None)
        except ValueError as e:
            parser.error(f"generate {args.task}: {e}")
        n = write_jsonl(itertools.chain([] if first is None else [first], stream), args.out)
        print(f"wrote {n} {args.task} records to {args.out}")
        return 0

    if args.cmd == "stats":
        records = list(read_jsonl(args.path))
        targets = Counter(r["target"] for r in records)
        steps = Counter(r["meta"].get("min_steps") for r in records)
        summary = {
            "n": len(records),
            "targets": dict(targets),
            "min_steps": {str(k): v for k, v in sorted(steps.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))},
            "vocab_size": len(build_vocab(records)),
            "max_input_tokens": max(len(r["input"].split()) for r in records) if records else 0,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
