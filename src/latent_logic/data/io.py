"""JSONL I/O and a whitespace vocabulary builder."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

SPECIALS = ("<pad>", "<bos>", "<eos>", "<unk>")


def write_jsonl(records: Iterable[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def build_vocab(records: Iterable[dict]) -> dict[str, int]:
    """Token → id over inputs and targets, specials first, then by frequency."""
    counts: Counter = Counter()
    for r in records:
        counts.update(r["input"].split())
        counts.update(r["target"].split())
    vocab = {tok: i for i, tok in enumerate(SPECIALS)}
    for tok, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        vocab.setdefault(tok, len(vocab))
    return vocab
