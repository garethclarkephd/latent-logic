"""Vocabulary, encoding, splits and batches for the Tier 1 pilot (Tier 1 plan task 2, decisions 3 and 8).

Every record becomes ``<bos> input <sep>``; the answer is read at ``<sep>`` (decision 3), so an encoded
record is ``(ids, sep_index)`` and the label is a class index into the task's answer tokens.

Corpora and splits are the gate's own (decision 8): ``scripts/tier0_gate.py`` is loaded as a module and its
``CORPORA[name].full/.quick`` arguments, ``SEED`` and split ``BUILDERS`` are used as they are; nothing is
re-implemented here. The models train on the FULL corpus; :func:`gate_subsample` returns the gate's
formula-hash subsample of a train/test pair for the per-run gate re-check (task 6). The corpus is always
generated with the gate's seed (``gate.SEED``); ``seed`` in :func:`load_task` is the split seed.

Generated corpora are cached under ``data/tier1/`` (git-ignored), keyed by generator arguments plus the
contents of the generator sources (``logic/`` and ``data/``), so editing models or training code does not
regenerate them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import torch

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "data" / "tier1"
PAD, BOS, SEP = "<pad>", "<bos>", "<sep>"
SPECIALS = (PAD, BOS, SEP)
HEAVY_META = ("walsh_spectrum",)  # dropped from the cache: 32 floats per record, unused here
VAL_FRACTION = 0.10

Record = dict

# (task, split name) -> (gate builder key, unit-of-record for validation)
SPLITS = {
    ("evaluate", "fh"): "formula",
    ("evaluate", "fn"): "function",
    ("evaluate", "de"): "de",
    ("compose", "id"): "compose_id",
    ("compose", "ex"): "compose_ex",
    ("good", "id"): "random",
    ("good", "ex"): "good_ex",
}
TASKS = ("evaluate", "compose", "good")


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def gate():
    """``scripts/tier0_gate.py`` as a module (registered in ``sys.modules`` as the dedup tests do)."""
    path = ROOT / "scripts" / "tier0_gate.py"
    if "tier0_gate" in sys.modules and getattr(sys.modules["tier0_gate"], "__file__", None) == str(path):
        return sys.modules["tier0_gate"]
    spec = importlib.util.spec_from_file_location("tier0_gate", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tier0_gate"] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# vocabulary and encoding
# ---------------------------------------------------------------------------


@dataclass
class Vocab:
    """Specials ``<pad> <bos> <sep>`` first, then the sorted input tokens, then the answer tokens that are
    not already input tokens (also sorted). ``answers`` lists the task's answer tokens in sorted order, so
    for the binary tasks index 1 is the positive class (``1`` / ``valid``)."""

    tokens: list[str]
    answers: list[str]
    index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.index = {t: i for i, t in enumerate(self.tokens)}
        if len(self.index) != len(self.tokens):
            raise ValueError("duplicate tokens in vocabulary")
        for t in (*SPECIALS, *self.answers):
            if t not in self.index:
                raise ValueError(f"token {t!r} missing from vocabulary")

    @classmethod
    def build(cls, records: Iterable[Record]) -> "Vocab":
        inputs: set[str] = set()
        answers: set[str] = set()
        for r in records:
            inputs.update(r["input"].split(" "))
            answers.add(r["target"])
        extra = sorted(answers - inputs)
        return cls([*SPECIALS, *sorted(inputs), *extra], sorted(answers))

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return self.index[PAD]

    @property
    def answer_ids(self) -> list[int]:
        return [self.index[t] for t in self.answers]

    def encode(self, record: Record) -> tuple[list[int], int]:
        """``(ids, answer_index)``: ids of ``<bos> input <sep>`` and the index of ``<sep>``."""
        ids = [self.index[BOS], *(self.index[t] for t in record["input"].split(" ")), self.index[SEP]]
        return ids, len(ids) - 1

    def label(self, record: Record) -> int:
        """Class index of the record's target within ``answers``."""
        return self.answers.index(record["target"])

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.tokens[i] for i in ids]

    def to_json(self) -> str:
        return json.dumps({"tokens": self.tokens, "answers": self.answers}, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "Vocab":
        d = json.loads(text)
        return cls(list(d["tokens"]), list(d["answers"]))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def max_len(records: Iterable[Record]) -> int:
    """Longest encoded sequence (input tokens + ``<bos>`` + ``<sep>``): the learned position-table length
    of decision 2."""
    return max(len(r["input"].split(" ")) for r in records) + 2


# ---------------------------------------------------------------------------
# encoded splits and batches
# ---------------------------------------------------------------------------


@dataclass
class Encoded:
    """One side of a split as tensors. ``ids`` is ``[N, L]`` int16, right-padded with ``<pad>``; ``lengths``
    and ``sep`` (``= lengths - 1``) are ``[N]``; ``labels`` index into the vocabulary's answers; ``depth``
    is ``meta.depth_parallel`` (-1 where undefined); ``record_ids`` are the generator ids; ``level`` is the
    curriculum's ``meta[key]`` (-1 where missing), None when the run has no curriculum."""

    ids: torch.Tensor
    lengths: torch.Tensor
    sep: torch.Tensor
    labels: torch.Tensor
    depth: torch.Tensor
    record_ids: list[str]
    level: torch.Tensor | None = None

    def __len__(self) -> int:
        return self.ids.shape[0]


def encode_records(records: Sequence[Record], vocab: Vocab, width: int | None = None,
                   level_key: str | None = None) -> Encoded:
    n = len(records)
    width = width if width is not None else max_len(records) if n else 2
    ids = torch.full((n, width), vocab.pad_id, dtype=torch.int16)
    lengths = torch.zeros(n, dtype=torch.int64)
    labels = torch.zeros(n, dtype=torch.int64)
    depth = torch.full((n,), -1, dtype=torch.int64)
    for i, r in enumerate(records):
        row, _ = vocab.encode(r)
        ids[i, : len(row)] = torch.tensor(row, dtype=torch.int16)
        lengths[i] = len(row)
        labels[i] = vocab.label(r)
        d = (r.get("meta") or {}).get("depth_parallel")
        if d is not None:
            depth[i] = d
    level = None
    if level_key is not None:
        level = torch.tensor([(r.get("meta") or {}).get(level_key, -1) for r in records], dtype=torch.int64)
    return Encoded(ids, lengths, lengths - 1, labels, depth, fresh_ids(records), level)


def fresh_ids(records: Sequence[Record]) -> list[str]:
    """The records' ids as new string objects, allocated together. Keeping the records' own id strings would pin
    the allocator arenas the whole corpus was read into, one small string per arena, so freeing the records would
    return no memory to the OS (measured: a full evaluate run held ~1.7 GiB extra while training)."""
    return "".join(r["id"] for r in records).split("") if records else []


@dataclass
class Batch:
    """``pad_mask`` is True at PADDING (False at real tokens), exactly the ``pad_mask`` argument of the
    models' ``forward(ids, pad_mask, sep_index)``; it is the only mask here, so there is no inverse
    convention to mix up. ``sep`` is the ``<sep>`` index of each row, where the answer is read;
    ``labels`` index into ``answer_ids``."""

    ids: torch.Tensor  # [B, L] long
    pad_mask: torch.Tensor  # [B, L] bool, True = padding
    sep: torch.Tensor  # [B] long
    labels: torch.Tensor  # [B] long
    depth: torch.Tensor  # [B] long
    answer_ids: torch.Tensor  # [n_answers] long

    def to(self, device) -> "Batch":
        return Batch(*(t.to(device) for t in (self.ids, self.pad_mask, self.sep, self.labels, self.depth,
                                              self.answer_ids)))


def make_batch(enc: Encoded, rows: torch.Tensor, answer_ids: torch.Tensor) -> Batch:
    """Rows of ``enc`` padded to the batch's longest sequence."""
    lengths = enc.lengths[rows]
    width = int(lengths.max())
    ids = enc.ids[rows, :width].to(torch.int64)
    pad = torch.arange(width)[None, :] >= lengths[:, None]
    return Batch(ids, pad, enc.sep[rows], enc.labels[rows], enc.depth[rows], answer_ids)


def iter_batches(enc: Encoded, answer_ids: torch.Tensor, batch_size: int, *, shuffle: bool = False, seed: int = 0,
                 drop_last: bool = False) -> Iterator[Batch]:
    """One pass over ``enc``; with ``shuffle`` the order is a function of ``seed``."""
    n = len(enc)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        rows = order[start: start + batch_size]
        if drop_last and len(rows) < batch_size:
            return
        yield make_batch(enc, rows, answer_ids)


def batch_stream(enc: Encoded, answer_ids: torch.Tensor, batch_size: int, seed: int = 0) -> Iterator[Batch]:
    """Endless shuffled training stream (a fresh permutation per epoch, full batches only)."""
    epoch = 0
    while True:
        yield from iter_batches(enc, answer_ids, batch_size, shuffle=True, seed=seed * 1_000_003 + epoch,
                                drop_last=True)
        epoch += 1


@dataclass
class TaskData:
    task: str
    split: str
    seed: int
    quick: bool
    rung: str | None
    vocab: Vocab
    max_len: int  # longest encoded sequence in the run's whole corpus: the position-table length
    train: Encoded
    val: Encoded
    test: Encoded
    fingerprint: str  # corpus arguments, generator sources and split code: part of the run id (decision 9)

    @property
    def answer_ids(self) -> torch.Tensor:
        return torch.tensor(self.vocab.answer_ids, dtype=torch.int64)

    def batches(self, part: str, batch_size: int, **kw) -> Iterator[Batch]:
        return iter_batches(getattr(self, part), self.answer_ids, batch_size, **kw)

    def stream(self, batch_size: int, seed: int | None = None) -> Iterator[Batch]:
        return batch_stream(self.train, self.answer_ids, batch_size, self.seed if seed is None else seed)


# ---------------------------------------------------------------------------
# generation (cached) and splits
# ---------------------------------------------------------------------------


def corpus_name(task: str, corpus: str | None = None) -> str:
    """The gate corpus a run reads: ``corpus`` if given (a variant such as ``compose_x5``, which must use the
    task's own generator), else the task's own corpus."""
    if corpus is None or corpus == task:
        return task
    g = gate()
    if corpus not in g.CORPORA:
        raise ValueError(f"unknown corpus {corpus!r}; the gate has {sorted(g.CORPORA)}")
    if g.CORPORA[corpus].command != g.CORPORA[task].command:
        raise ValueError(f"corpus {corpus!r} is generated by {g.CORPORA[corpus].command!r}, not by the "
                         f"{g.CORPORA[task].command!r} generator of task {task!r}")
    return corpus


def corpus_argv(task: str, quick: bool, out: str | Path, corpus: str | None = None) -> list[str]:
    """The gate's own CLI arguments for ``task`` (or for its variant ``corpus``)."""
    g = gate()
    corpus = g.CORPORA[corpus_name(task, corpus)]
    return ["generate", corpus.command, *(corpus.quick if quick else corpus.full), "--seed", str(g.SEED),
            "--out", str(out)]


def _generator_sources() -> str:
    h = hashlib.sha256()
    for sub in ("logic", "data"):
        for p in sorted((ROOT / "src" / "latent_logic" / sub).glob("*.py")):
            h.update(p.name.encode())
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))  # CRLF and LF checkouts agree (run ids, decision 9)
    return h.hexdigest()[:16]


def corpus_fingerprint(task: str, quick: bool, corpus: str | None = None) -> str:
    argv = corpus_argv(task, quick, "", corpus)[:-2]
    return hashlib.sha256(json.dumps([argv, quick, _generator_sources()]).encode("utf-8")).hexdigest()[:16]


def split_fingerprint(task: str, quick: bool, corpus: str | None = None) -> str:
    """Corpus fingerprint plus everything else the partition depends on: the gate's builders and helpers
    (their source), the validation cut and the validation fraction. This, not the cache key, goes into run ids."""
    import inspect

    g = gate()
    funcs = [*(g.BUILDERS[k] for k in sorted(set(SPLITS.values()))), g._depth_le2, g._per_rung, g.compose_pools,
             split_validation, unit_of]
    src = "".join(inspect.getsource(f) for f in funcs)
    payload = [corpus_fingerprint(task, quick, corpus), src, VAL_FRACTION]
    return hashlib.sha256(json.dumps(payload).encode("utf-8")).hexdigest()[:16]


def generate_corpus(task: str, quick: bool = False, cache_dir: str | Path | None = None,
                    corpus: str | None = None) -> tuple[Path, str]:
    """Path of the (cached) slim corpus for ``task`` and its fingerprint. Generated through the production
    CLI with the gate's arguments; ``meta.walsh_spectrum`` is dropped, nothing else is changed or removed."""
    from latent_logic.data.cli import main as cli_main
    from latent_logic.data.io import read_jsonl

    cache = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)
    fp = corpus_fingerprint(task, quick, corpus)
    path = cache / f"{corpus_name(task, corpus)}{'-quick' if quick else ''}-{fp}.jsonl"
    if path.exists():
        return path, fp
    raw = path.with_suffix(".raw.jsonl")
    code = cli_main(corpus_argv(task, quick, raw, corpus))
    if code != 0:
        raise RuntimeError(f"generating {task} exited {code}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in read_jsonl(raw):
            for k in HEAVY_META:
                r["meta"].pop(k, None)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    raw.unlink()
    tmp.replace(path)
    return path, fp


def read_corpus(task: str, quick: bool = False, cache_dir: str | Path | None = None,
                corpus: str | None = None) -> tuple[list[Record], str]:
    from latent_logic.data.io import read_jsonl

    path, fp = generate_corpus(task, quick, cache_dir, corpus)
    return list(read_jsonl(path)), fp


def read_records_by_id(task: str, quick: bool, ids: set[str], cache_dir: str | Path | None = None,
                       corpus: str | None = None) -> dict[str, Record]:
    """``{id: record}`` for ``ids`` only, in one streaming pass over the cached corpus. A run keeps its test sides'
    ids while it trains and reads their records back here, so the full corpus is not held for the whole run.
    Raises ``KeyError`` naming the ids that are not in the corpus."""
    from latent_logic.data.io import read_jsonl

    path, _ = generate_corpus(task, quick, cache_dir, corpus)
    found = {r["id"]: r for r in read_jsonl(path) if r["id"] in ids}
    missing = set(ids) - set(found)
    if missing:
        raise KeyError(f"{len(missing)} ids not in the corpus, e.g. {sorted(missing)[:3]}")
    return found


def split_corpus(task: str, split: str, records: list[Record], seed: int, quick: bool,
                 rung: str | None = None) -> tuple[list[Record], list[Record]]:
    """The gate's own partition (``BUILDERS``) of ``records`` under split seed ``seed``. For compose, the
    gate's per-rung partition ``rung <R>`` (the builders run on the whole corpus, as in the gate)."""
    if (task, split) not in SPLITS:
        raise ValueError(f"unknown (task, split) {(task, split)}; choose from {sorted(SPLITS)}")
    g = gate()
    min_test = g.QUICK_MIN_TEST if quick else g.MIN_TEST
    parts = g.BUILDERS[SPLITS[task, split]](records, seed, min_test)
    if task == "compose":
        if rung is None:
            raise ValueError("compose needs rung= (R0 or Z2 for the pilot)")
        by_name = {name: (tr, te) for name, tr, te in parts}
        if f"rung {rung}" not in by_name:
            raise ValueError(f"no rung {rung!r}; the corpus has {sorted(by_name)}")
        return by_name[f"rung {rung}"]
    (_, train, test), = parts
    return train, test


def unit_of(task: str, split: str, r: Record) -> str:
    """The unit a split keeps whole, and by which validation is cut: the formula (its negation pair) for
    ``fh`` and ``de``, the function (``function_pair_key``, which holds a function with its complement
    together, as ``function_split`` does) for ``fn``, ``pair_id`` for compose and for good (a twin pair)."""
    m = r["meta"]
    if task == "compose":
        return m["pair_id"]
    if split == "fn":
        return m.get("function_pair_key") or m["function_key"]
    return m.get("pair_id") or m["formula"]


def split_validation(task: str, split: str, train: Sequence[Record], seed: int,
                     fraction: float = VAL_FRACTION) -> tuple[list[Record], list[Record]]:
    """``(train, val)``: whole units move to validation, in a seeded shuffle of the sorted units, while they
    fit under ``fraction`` of the records (a unit too big for the room left is skipped, as in
    ``group_split``; the first unit is always taken). Deterministic given ``seed``; both sides keep the
    input order.

    ``fn`` keeps the gate's D5 addendum after the cut: constant functions are never moved to validation
    (they stay in train, as ``function_split`` pins them), and the remaining train side is re-balanced
    within every token-multiset cell again (``rebalance_cells``), because the gate balanced the train side
    BEFORE this cut and removing validation functions leaves cells leaning against them (measured on the
    full corpus: 3.4% of train records of imbalance and 130 single-label cells, from 0 and 0). Validation
    mirrors the test side, which the gate leaves unbalanced."""
    from latent_logic.data.splits import _is_constant_function, rebalance_cells

    pin = (lambda u: _is_constant_function(u)) if (task, split) == ("evaluate", "fn") else (lambda u: False)
    sizes: dict[str, int] = {}
    keys = [unit_of(task, split, r) for r in train]
    for k in keys:
        sizes[k] = sizes.get(k, 0) + 1
    order = sorted(u for u in sizes if not pin(u))
    random.Random(seed).shuffle(order)
    target = int(round(fraction * len(train)))
    held: set[str] = set()
    n = 0
    for u in order:
        if held and n + sizes[u] > target:
            continue
        held.add(u)
        n += sizes[u]
        if n >= target:
            break
    tr = [r for r, k in zip(train, keys) if k not in held]
    va = [r for r, k in zip(train, keys) if k in held]
    if (task, split) == ("evaluate", "fn"):
        tr = rebalance_cells(tr, seed)
    return tr, va


def load_records(task: str, split: str, seed: int = 0, quick: bool = False, rung: str | None = None,
                 cache_dir: str | Path | None = None,
                 corpus: str | None = None) -> tuple[list[Record], list[Record], list[Record], str]:
    """``(train, val, test, fingerprint)`` as raw records: the gate's partition, then validation cut from train."""
    records, fp = read_corpus(task, quick, cache_dir, corpus)
    train, test = split_corpus(task, split, records, seed, quick, rung)
    train, val = split_validation(task, split, train, seed)
    return train, val, test, split_fingerprint(task, quick, corpus)


def load_task(task: str, split: str, seed: int = 0, quick: bool = False, rung: str | None = None,
              cache_dir: str | Path | None = None, corpus: str | None = None,
              records: list[Record] | None = None, level_key: str | None = None) -> TaskData:
    """Generate (cached) with the gate's arguments, split with the gate's builder, cut validation, encode.

    ``task``: ``evaluate`` (splits ``fh``, ``fn``, ``de``), ``compose`` (``id``, ``ex``; ``rung`` required) or
    ``good`` (``id``: pair-safe random; ``ex``: train on at most 3 affected parties, test on 4 to 8).
    The vocabulary and ``max_len`` are taken over the whole corpus of the run (compose: of the rung), as
    decision 2 has it, so no test token is out of vocabulary and every split of a corpus shares one
    position-table length (``fh`` and ``fn`` only ever see depth <= 2 inputs, 32 long, but the corpus
    reaches 66 through the depth 3-4 records of ``de``). ``corpus`` names a gate variant of the task's corpus
    (``compose_x5``); ``records`` passes an already-read corpus so it is not read twice; ``level_key`` fills
    ``Encoded.level`` from that meta field (a curriculum's key)."""
    if records is None:
        records, _ = read_corpus(task, quick, cache_dir, corpus)
    train, test = split_corpus(task, split, records, seed, quick, rung)
    train, val = split_validation(task, split, train, seed)
    whole = [r for r in records if rung is None or r["meta"]["rung"] == rung]
    vocab = Vocab.build(whole)
    width = max_len(whole)
    return TaskData(task, split, seed, quick, rung, vocab, width,
                    encode_records(train, vocab, width, level_key), encode_records(val, vocab, width, level_key),
                    encode_records(test, vocab, width, level_key), split_fingerprint(task, quick, corpus))


# ---------------------------------------------------------------------------
# the gate's subsample (task 6)
# ---------------------------------------------------------------------------


def gate_subsample(task: str, records: Iterable[Record], quick: bool = False,
                   corpus: str | None = None) -> list[Record]:
    """The records of ``records`` that the gate's ``prepare`` keeps: for ``evaluate`` the depth <= 2 pairs
    whose negation-pair hash ``_formula_u(pair_id or formula)`` is below ``_keep_fraction`` (all depth >= 3
    records are kept); every other corpus is kept whole. Apply it to a run's train and test lists to
    re-run the baselines on the gate's own subsample (decision 8)."""
    g = gate()
    frac = g._keep_fraction(g.CORPORA[corpus_name(task, corpus)], quick)
    if frac is None:
        return list(records)
    return [r for r in records
            if g.eval_depth(r) > 2 or g._formula_u(r["meta"].get("pair_id") or r["meta"]["formula"]) < frac]
