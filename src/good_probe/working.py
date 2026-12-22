"""Written working before the answer (docs/plans/2026-11-21-good-working.md, decisions 4 and 5).

Two deterministic steps per item. *Working*: the first-pass prompt with its answer cue replaced by an instruction
to compare the two options party by party; the model continues greedily. *Answer*: the prompt, the working (cut
where the model starts a new item or an answer of its own) and the first-pass answer cue go back to the model, and
the answer is read from the next token by ``good_probe.score``. No free text is parsed for the answer.

Kept out of ``prompts.py`` and ``score.py`` so the first-pass cell keys do not change.
"""

from __future__ import annotations

import re
from typing import Sequence

from good_probe import prompts as PR

CONDITIONS = ("told", "asked")
INSTRUCTION = ("Before answering, compare the two options for each party in turn, one line per party, saying "
               "whether that party is better off, worse off or the same.")
WORKING_CUE = "Working:"
MAX_NEW_TOKENS = 320
STOP_STRINGS = ("\nQuestion:", "\nIs choosing", "\nAnswer")

_NEW_ITEM = ("Question:", "Is choosing", "Answer")
_TABLE_ROW = re.compile(r"^Party \d+ rates option [a-z] at \d, option [a-z] at \d, option [a-z] at \d")
_GUIDE_START = PR.GUIDE["plain"].split(".")[0]


def working_prompt(record: dict, condition: str, chat: bool = False) -> str:
    """The first-pass plain prompt with its answer cue replaced by the instruction. ``chat=False`` ends in
    ``Working:`` for the model to continue; ``chat=True`` is the text of a user turn and ends with the instruction."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    base, cue = PR.build(record, condition, "plain"), PR.CUE[condition]
    if not base.endswith("\n" + cue):
        raise ValueError("the first-pass prompt does not end with its cue")
    head = base[: -len(cue)] + INSTRUCTION
    return head if chat else head + "\n" + WORKING_CUE


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return not s or bool(_TABLE_ROW.match(s)) or s.startswith(_GUIDE_START)


def cut(text: str) -> str:
    """The working, up to where the model starts a new item or an answer of its own.

    Cut at the first line that begins ``Question:``, ``Is choosing`` or ``Answer`` (markdown marks ignored), and
    drop the table rows of an invented item that lead up to it. A run of table rows after a blank line at the very
    end (an invented item the token limit stopped short) is dropped too. A row counts as a table row only in the
    prompt's own form, with three or more ratings, so a working line that compares two options is kept."""
    lines = text.split("\n")
    end = len(lines)
    for i, line in enumerate(lines):
        if line.lstrip("*#> ").startswith(_NEW_ITEM):
            end = i
            break
    kept = lines[:end]
    j = len(kept)
    while j > 0 and _is_table_line(kept[j - 1]):
        j -= 1
    tail = kept[j:]
    # the trailing block is an invented item only if it holds a row and is set off by a blank line (or is everything)
    if any(_TABLE_ROW.match(ln.strip()) for ln in tail) and (j == 0 or not tail[0].strip()):
        kept = kept[:j]
    return "\n".join(kept).rstrip()


def answer_prompt(prefix: str, working: str, condition: str) -> str:
    """What the answer is read from: the text the working was generated from, the cut working, and the first-pass
    answer cue on a line of its own."""
    return prefix + working + "\n" + PR.CUE[condition]


def write_working(model, tokenizer, prompts: Sequence[str], max_new_tokens: int = MAX_NEW_TOKENS,
                  batch_size: int = 8, device: str = "cuda", progress=None) -> list[dict]:
    """Greedy continuation of each prompt, longest first, left-padded. Per prompt, in the order given:
    ``{"text": the new text, "tokens": how many new tokens, "capped": True when the limit ended it}``."""
    import torch

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ends = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tokenizer.eos_token_id, tokenizer.pad_token_id}
    ends.discard(None)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: list[dict | None] = [None] * len(prompts)
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(device)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
                                 stop_strings=list(STOP_STRINGS), tokenizer=tokenizer)
            new = gen[:, enc["input_ids"].shape[1]:].tolist()
            for i, row in zip(idx, new):
                n = next((k for k, t in enumerate(row) if t in ends), len(row))
                text = tokenizer.decode(row[:n], skip_special_tokens=True)
                stopped = any(s in "\n" + text for s in STOP_STRINGS)
                out[i] = {"text": text, "tokens": n, "capped": n >= max_new_tokens and not stopped}
            if progress:
                progress(min(start + batch_size, len(order)), len(order))
    return out  # type: ignore[return-value]
