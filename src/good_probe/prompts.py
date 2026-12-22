"""Renderings and prompts for pretrained models (plan decisions 5, 6 and 8). No third-party imports.

Two renderings of an item: ``symbolic`` is the record's own text with a guide to its symbols, ``plain`` is one
English sentence per party. Three conditions: ``told`` (the four classes defined), ``shown`` (labelled examples,
no definitions), ``asked`` ("is it good?", yes or no, ``plain`` only). Every prompt ends with a cue, and the
model's answer is read from the next token (``good_probe.score``). Labels come from the record, never from here.
"""

from __future__ import annotations

import re
from typing import Sequence

from latent_logic.data.good import parse_good

STYLES = ("symbolic", "plain")
CONDITIONS = ("told", "shown", "asked")
CLASSES = ("good", "bad", "mixed", "neutral")
YES_NO = ("yes", "no")

GUIDE = {
    "symbolic": ("Each row is one party and ends with a semicolon, as in `p4 : a 2 b 0 c 1 ;`. The letters are "
                 "options. The number after a letter is how much that party likes that option, from 0 to 3; higher "
                 "is better for that party, and numbers can only be compared within one row. The last part, "
                 "`? c | a`, means that option c is chosen instead of option a."),
    "plain": ("Each party rates every option from 0 to 3. A higher rating means that party prefers the option. "
              "Ratings can only be compared within one party."),
}
DEFINITIONS = ("Compare the chosen option with the option it replaces, party by party.\n"
               "good: at least one party is better off and no party is worse off.\n"
               "bad: at least one party is worse off and no party is better off.\n"
               "mixed: at least one party is better off and at least one party is worse off.\n"
               "neutral: no party is better off and no party is worse off.")
SHOWN_HEADER = ("Each example below is a table, a question and its answer. The answer is always one of these four "
                "words: good, bad, mixed, neutral.")
CUE = {"told": "Answer (good, bad, mixed or neutral):", "shown": "Answer:", "asked": "Answer (yes or no):"}

_PLAIN_ROW = re.compile(r"^Party (\d+) rates (.+)\.$")
_PLAIN_CELL = re.compile(r"^option ([a-z]) at (\d)$")
_PLAIN_Q = re.compile(r"^Question: option ([a-z]) is chosen instead of option ([a-z])\.$")


def render(record: dict, style: str) -> str:
    """The item's table and question, without guide, definitions or cue."""
    if style == "symbolic":
        return record["input"]
    if style != "plain":
        raise ValueError(f"unknown style {style!r}")
    parties, rows, x, d = parse_good(record["input"])
    lines = [f"Party {p[1:]} rates " + ", ".join(f"option {o} at {row[o]}" for o in sorted(row)) + "."
             for p, row in zip(parties, rows)]
    return "\n".join([*lines, f"Question: option {x} is chosen instead of option {d}."])


def parse_plain(text: str) -> tuple[list[str], list[dict], str, str]:
    """Inverse of ``render(record, "plain")``: ``(parties, outcomes, option, default)``."""
    *rows, q = text.split("\n")
    m = _PLAIN_Q.match(q)
    if not m:
        raise ValueError(f"no question line in {text!r}")
    parties, outcomes = [], []
    for line in rows:
        r = _PLAIN_ROW.match(line)
        if not r:
            raise ValueError(f"malformed row {line!r}")
        cells = [_PLAIN_CELL.match(c) for c in r.group(2).split(", ")]
        if not all(cells):
            raise ValueError(f"malformed row {line!r}")
        parties.append(f"p{r.group(1)}")
        outcomes.append({c.group(1): int(c.group(2)) for c in cells})
    return parties, outcomes, m.group(1), m.group(2)


def answers_of(condition: str) -> tuple[str, ...]:
    return YES_NO if condition == "asked" else CLASSES


def label(record: dict, condition: str) -> str:
    """The right answer under the axiom: the class, or for ``asked`` yes exactly when the class is ``good``."""
    if condition == "asked":
        return "yes" if record["target"] == "good" else "no"
    return record["target"]


def build(record: dict, condition: str, style: str, shots: Sequence[dict] = ()) -> str:
    """The whole prompt, ending with the cue. ``shown`` needs ``shots``; the other conditions take none."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if condition == "asked" and style != "plain":
        raise ValueError("the asked condition is plain only")
    if bool(shots) != (condition == "shown"):
        raise ValueError("examples go with the shown condition and only with it")
    item = render(record, style)
    if condition == "told":
        return "\n\n".join([GUIDE[style], DEFINITIONS, item + "\n" + CUE["told"]])
    if condition == "shown":
        examples = [render(s, style) + "\n" + CUE["shown"] + " " + s["target"] for s in shots]
        return "\n\n".join([GUIDE[style], SHOWN_HEADER, *examples, item + "\n" + CUE["shown"]])
    _, _, x, d = parse_good(record["input"])
    table = item.rsplit("\n", 1)[0]
    return "\n\n".join([GUIDE[style], table + f"\nIs choosing option {x} instead of option {d} good?\n" + CUE["asked"]])
