"""Group-composition ladder instances (EXP-2, task ``compose``).

Atoms are two tokens, a letter and a stage: ``x 3`` is atom x at stage 3. A
chain has stages 0..k; link i maps stage-i atoms to stage-(i+1) atoms by
implications. Internally a state atom is one propositional atom named
``letter + stage`` (``"x3"``), so ``logic.formula`` and ``logic.twosat`` apply
unchanged; :class:`StageAtom` and :func:`render_tokens` map it to and from the
two-token surface form.

Rungs (EXP-2 section 3.2):

* ``R0``: Boolean monoid. ``x i -> x i+1`` links; the invalid member reverses
  one link in place (so token multiset, order and distractors are shared).
* ``Z2``: polarity chain. Each link is a map on both states, like the group
  rungs list the image of every letter: ``x i -> x i+1 , ¬ x i -> ¬ x i+1``
  (no flip) or ``x i -> ¬ x i+1 , ¬ x i -> x i+1`` (flip), the two
  implications in random order. Every link carries exactly two ``¬`` whatever
  its flip, and no premise states the final polarity outright. Sub-families
  ``plain`` and ``contra`` (each link independently contraposed, both of its
  implications together, ``a -> b`` written ``¬b -> ¬a``). Contraposing the
  implications of one link separately would make a link's negation count
  (0, 2 or 4 for no-flip, always 2 for flip) reveal its flip bit, which leaks
  the label; contraposing a whole link keeps exactly two ``¬`` per link.
  The invalid member toggles the flip of one link (uniform over the k links)
  in place.
* ``Z5``, ``F20``, ``S5`` (and the optional ``A5``): five letters ``v w x y z``,
  five implications per link, one permutation per link. The valid conclusion is
  the image of the start letter under the composed product. The invalid member
  replaces one link's permutation (uniform over the k links) by a group element
  drawn uniformly among those that send the letter reaching that link
  somewhere else.

The invalid member keeps the valid member's conclusion on every rung (R0, Z2
and the group rungs alike), so the conclusion carries no label information
inside a pair. On Z2 and the group rungs both members also have the same token
multiset and the same bigram multiset: a link lists the image of every state
once, so changing a Z2 flip only moves a consequent ``¬`` and changing a
permutation only permutes the consequent letters. Each record taken alone is
distributed as under the earlier construction, where the invalid member
negated (Z2) or replaced (group rungs) the conclusion: the invalid chain's
links are still independent and uniform, and its conclusion is uniform over
the wrong states. That construction made the conclusion the only token
difference within a pair, so a baseline weighting it called the same
conclusion valid in every test pair and scored the share of test pairs whose
final state happened to match: a coin per pair, about +-0.065 in normalised
gain at 240 test pairs, which failed single-split-seed gate checks (Tier 1
spec issue 6). ``meta`` describes each record's own chain.

Distractors are 1..3 links between the spare letters ``d e f`` at random
stages with random polarity on both sides.
Under ``fill_to`` (T1-D13) there can be many more, and a link that would make
the distractors contradict each other is skipped, since an inconsistent
premise set entails every conclusion. ``base`` (T1-D13) moves a whole chain
to stages base..base+k.

Minimal pairs: calling :func:`composition_chain` twice with identically seeded
``rng`` and ``invalid=False/True`` gives members that share structure,
distractors, premise order and conclusion. Every random draw is made for both
members alike (the link to break and, on group rungs, its replacement too), so
the streams stay aligned; ``invalid`` only selects what is rendered.

No third-party dependencies.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .formula import Atom, Formula, Implies, Not
from .groups import GROUPS, compose, identity, sample
from .inference import Instance
from .twosat import entails_2cnf, satisfiable_2cnf

LETTERS = "vwxyz"
SPARE = "def"
CHAIN_LETTER = "x"  # letter used by the R0 and Z2 rungs
POSITIVE_MARKER = "+"  # T1-D15: the token before a positive literal under fixed-width rendering
RUNGS = ("R0", "Z2", "Z5", "F20", "S5", "A5")
GROUP_RUNGS = tuple(r for r in RUNGS if r in GROUPS)
MAX_TOKENS = 256
# worst-case tokens of one distractor premise: comma + "¬ d 3" + "→" + "¬ e 4"
_DISTRACTOR_TOKENS = 8


@dataclass(frozen=True)
class StageAtom:
    """Atom ``letter`` at ``stage``; renders as the two tokens ``letter stage``."""

    letter: str
    stage: int

    @property
    def name(self) -> str:
        return f"{self.letter}{self.stage}"

    def atom(self) -> Atom:
        return Atom(self.name)

    def tokens(self) -> list[str]:
        return [self.letter, str(self.stage)]

    @classmethod
    def from_atom(cls, a: Atom) -> "StageAtom":
        return cls(a.name[0], int(a.name[1:]))


def _lit(letter: str, stage: int, negative: bool = False) -> Formula:
    a = StageAtom(letter, stage).atom()
    return Not(a) if negative else a


def render_tokens(f: Formula, marker: str | None = None) -> list[str]:
    """Tokens of a literal or an implication between literals, stage atoms as two tokens. ``marker`` (T1-D15) goes
    before a positive literal, so that every literal takes three tokens and no position depends on a sign."""
    if isinstance(f, Atom):
        return [*([marker] if marker else []), *StageAtom.from_atom(f).tokens()]
    if isinstance(f, Not) and isinstance(f.arg, Atom):
        return ["¬", *StageAtom.from_atom(f.arg).tokens()]
    if isinstance(f, Implies):
        return [*render_tokens(f.left, marker), "→", *render_tokens(f.right, marker)]
    raise ValueError(f"not a literal or an implication of literals: {f!r}")


def render_instance(inst: Instance, marker: str | None = None) -> str:
    """``p1 , p2 , ... ⊢ conclusion`` as space-separated tokens; ``marker`` as in :func:`render_tokens`."""
    toks: list[str] = []
    for j, p in enumerate(inst.premises):
        if j:
            toks.append(",")
        toks += render_tokens(p, marker)
    toks += ["⊢", *render_tokens(inst.conclusion, marker)]
    return " ".join(toks)


def ceil_log2(k: int) -> int:
    return (k - 1).bit_length()


def depth_parallel(rung: str, k: int) -> int:
    return 1 if rung == "R0" else ceil_log2(k) + 1


def depth_theory(rung: str, k: int) -> int:
    return ceil_log2(k) + 1 if rung in ("S5", "A5") else 1


def max_distractors_for(rung: str, k: int, requested: int) -> int:
    """Largest distractor count <= ``requested`` that keeps the input within 256 tokens.

    Group rungs reach 5 + 30k tokens before distractors (245 at k = 8), so
    k = 8 admits one distractor and k = 7 three. R0 stays under 96 tokens for
    up to three distractors at every k; Z2 (two implications per link) stays
    at most 143 (k = 8, three distractors).
    """
    if rung in GROUP_RUNGS:
        room = (MAX_TOKENS - (5 + 30 * k)) // _DISTRACTOR_TOKENS
        return max(0, min(requested, room))
    return requested


def fill_target(rung: str) -> int:
    """Length target of ``fill_to`` (T1-D13): the longest R0 or Z2 input the uniform rule allows, k = 8 with
    three worst-case distractors. R0: 2 + 6k + 8d + 3 = 77; Z2: 3 + 14k + 8d + 4 = 143 (start premise, links
    with their commas, distractors with theirs, ``⊢`` and the conclusion)."""
    shape = {"R0": (2, 6, 3), "Z2": (3, 14, 4)}  # start premise, tokens per link, turnstile and conclusion
    if rung not in shape:
        raise ValueError(f"fill applies to R0 and Z2, not {rung!r}")
    start, per_link, end = shape[rung]
    return start + 8 * per_link + 3 * _DISTRACTOR_TOKENS + end


def _sample_distractors(rng: random.Random, k: int, n: int) -> list[tuple[str, int, bool, str, bool]]:
    out = []
    for _ in range(n):
        stage = rng.randrange(k)
        out.append((rng.choice(SPARE), stage, rng.random() < 0.5, rng.choice(SPARE), rng.random() < 0.5))
    return out


def _distractor_tokens(d: tuple[str, int, bool, str, bool]) -> int:
    """Tokens one distractor adds, its comma included: ``, d 3 → e 4`` plus a ``¬`` per negated side."""
    return 6 + d[2] + d[4]


def _consistent(ds: list[tuple[str, int, bool, str, bool]]) -> bool:
    """Whether the distractor links are jointly satisfiable. Four or more can contradict each other
    (``f 3 → d 4``, ``f 3 → ¬ d 4``, ``¬ f 3 → e 4``, ``¬ f 3 → ¬ e 4``), and an inconsistent premise set
    entails every conclusion; three or fewer never can."""
    ids: dict[str, int] = {}

    def lit(letter: str, stage: int, neg: bool) -> int:
        i = ids.setdefault(f"{letter}{stage}", len(ids) + 1)
        return -i if neg else i

    return satisfiable_2cnf([(-lit(a, st, an), lit(b, st + 1, bn)) for a, st, an, b, bn in ds])


def _shift(f: Formula, base: int) -> Formula:
    """``f`` with every stage atom moved up by ``base`` stages."""
    if isinstance(f, Atom):
        a = StageAtom.from_atom(f)
        return StageAtom(a.letter, a.stage + base).atom()
    if isinstance(f, Not):
        return Not(_shift(f.arg, base))
    if isinstance(f, Implies):
        return Implies(_shift(f.left, base), _shift(f.right, base))
    raise ValueError(f"not a literal or an implication of literals: {f!r}")


def composition_chain(rung: str, k: int, order: str, distractors: int, invalid: bool,
                      rng: random.Random, pair_id: str | None = None,
                      family: str | None = None, base: int | None = None,
                      fill_to: int | None = None) -> Instance:
    """One member of a minimal pair on the composition ladder.

    ``distractors`` is the number of spare-letter links (drawn from ``rng``).
    ``base`` (T1-D13) moves the whole chain, distractors included, to stages
    ``base..base+k`` and adds ``stage_base`` to the meta; None keeps stage 0
    and the meta as before. ``fill_to`` (T1-D13) then draws a target length
    uniformly between the item's length with its ``distractors`` and
    ``fill_to``, and adds distractors while the item stays within it.
    ``family`` is ``"plain"``/``"contra"`` for Z2 (drawn from ``rng`` when
    None) and must be None otherwise. ``invalid=True`` breaks one link in place
    and keeps the conclusion: R0 reverses it, Z2 toggles its flip, a group rung
    replaces its permutation.

    ``Instance.extra`` carries the EXP-2 section 3.3 meta: ``rung, group, order,
    k, n_distractors, elements, partial_products, prefix_products, start, end,
    product, flips, family, contra, broken_at, n_tokens, depth_parallel,
    steps_sequential, depth_theory``. ``start``/``end`` are letter indices
    (``vwxyz`` = 0..4) on group rungs, polarity bits (1 = negated) on Z2, and
    1 on R0. ``partial_products[i]`` is the tracked state after links 0..i
    (letter index; Z2 polarity bit; R0 1 while the chain is intact);
    ``prefix_products[i]`` is the product of links 0..i (permutation; Z2 flip
    parity; R0 intact bit). All of them describe the record's own chain, so the
    invalid member's ``elements``/``flips``/``end``/``product`` differ from the
    valid member's from the broken link on.
    On Z2, ``contra`` lists the contraposed link indices. ``broken_at`` is the
    broken link of an invalid member, else None.
    """
    if rung not in RUNGS:
        raise ValueError(f"unknown rung {rung!r}; expected one of {RUNGS}")
    if order not in ("sorted", "shuffled"):
        raise ValueError(f"unknown order {order!r}")
    if not 1 <= k <= 8:
        raise ValueError("k must be in 1..8 (stage digits 0..8)")
    if family is not None and rung != "Z2":
        raise ValueError("family applies to the Z2 rung only")
    if distractors < 0 or distractors > max_distractors_for(rung, k, distractors):
        raise ValueError(f"{distractors} distractors exceed the 256-token budget for {rung} at k={k}")
    if rung == "Z2" and distractors < 1:
        raise ValueError("Z2 needs at least one random-polarity distractor (integration decision 3)")
    if base is not None and not 0 <= base <= 8 - k:
        raise ValueError(f"stage base {base} puts a k={k} chain past stage 8 (stage digits 0..8)")

    # items: (sort key, formula). Chain start sorts first; a link sorts by its source stage.
    items: list[tuple[tuple[int, int, int], Formula]] = []
    meta: dict = {"rung": rung, "order": order, "k": k, "n_distractors": distractors,
                  "flips": None, "family": None, "contra": None, "broken_at": None}

    if rung == "R0":
        broken = rng.randrange(k)  # drawn for both members so the streams align
        L = CHAIN_LETTER
        items.append(((-1, 0, 0), _lit(L, 0)))
        for i in range(k):
            src, dst = (i + 1, i) if (invalid and i == broken) else (i, i + 1)
            items.append(((i, 0, 0), Implies(_lit(L, src), _lit(L, dst))))
        conclusion = _lit(L, k)
        intact = [int(not (invalid and i >= broken)) for i in range(k)]
        meta.update(group="bool", elements=["id"] * k, partial_products=intact, prefix_products=intact,
                    start=1, end=1, product=int(not invalid), broken_at=broken if invalid else None)
    elif rung == "Z2":
        fam = family if family is not None else ("contra" if rng.random() < 0.5 else "plain")
        if fam not in ("plain", "contra"):
            raise ValueError(f"unknown Z2 family {fam!r}")
        s0 = rng.random() < 0.5
        drawn = [rng.random() < 0.5 for _ in range(k)]  # the valid member's flips
        toggled = rng.randrange(k)  # drawn for both members so the streams align
        valid_end = s0 != (sum(drawn) % 2 == 1)
        # the invalid member toggles one link's flip in place and keeps the valid conclusion
        flips = [f != (invalid and i == toggled) for i, f in enumerate(drawn)]
        s = [s0]
        for f in flips:
            s.append(s[-1] != f)
        L = CHAIN_LETTER
        items.append(((-1, 0, 0), _lit(L, 0, s[0])))
        contra_bits = [rng.random() < 0.5 for _ in range(k)] if fam == "contra" else [False] * k
        for i in range(k):
            # the link is a map on both states: source polarity u goes to u xor flips[i]
            swap = rng.random() < 0.5  # which of the two implications is listed first
            if invalid and i == toggled and contra_bits[i]:
                # a contraposed link's flip sits in its antecedents; listing the two implications the other
                # way round keeps every antecedent token in place, so in both families the toggle moves
                # only the consequent ¬ (a shuffled first premise has no comma before it to give it away)
                swap = not swap
            for j in ((1, 0) if swap else (0, 1)):  # appended in listing order: shuffled lists follow it too
                u = bool(j)  # j = 0: from x i, j = 1: from ¬x i
                v = u != flips[i]
                if contra_bits[i]:
                    imp = Implies(_lit(L, i + 1, not v), _lit(L, i, not u))
                else:
                    imp = Implies(_lit(L, i, u), _lit(L, i + 1, v))
                items.append(((i, 0, j ^ int(swap)), imp))
        conclusion = _lit(L, k, valid_end)
        prefix = []
        par = 0
        for f in flips:
            par ^= int(f)
            prefix.append(par)
        meta.update(group="Z2", elements=[int(f) for f in flips], flips=[int(f) for f in flips],
                    partial_products=[int(b) for b in s[1:]], prefix_products=prefix,
                    start=int(s[0]), end=int(s[k]), product=prefix[-1], family=fam,
                    contra=[i for i, c in enumerate(contra_bits) if c], broken_at=toggled if invalid else None)
    else:
        perms = [sample(rung, rng) for _ in range(k)]
        start = rng.randrange(5)
        # the invalid member replaces one link's permutation by one that sends the letter reaching that link
        # elsewhere (uniform over such elements), keeping the valid conclusion; drawn for both members
        broken = rng.randrange(k)
        entering = start
        for p in perms[:broken]:
            entering = p[entering]
        alt = sample(rung, rng)
        while alt[entering] == perms[broken][entering]:
            alt = sample(rung, rng)
        valid_end = entering
        for p in perms[broken:]:
            valid_end = p[valid_end]
        if invalid:
            perms[broken] = alt
        state, prod = start, identity()
        partial, prefix = [], []
        for p in perms:
            state = p[state]
            prod = compose(p, prod)  # compose(p, q) applies q first
            partial.append(state)
            prefix.append(list(prod))
        end = state
        if prod[start] != end:
            raise AssertionError("tracked image disagrees with composed product")
        items.append(((-1, 0, 0), _lit(LETTERS[start], 0)))
        for i, p in enumerate(perms):
            for u in range(5):
                items.append(((i, 0, u), Implies(_lit(LETTERS[u], i), _lit(LETTERS[p[u]], i + 1))))
        conclusion = _lit(LETTERS[valid_end], k)
        meta.update(group=rung, elements=[_label(rung, p) for p in perms], partial_products=partial,
                    prefix_products=prefix, start=start, end=end, product=list(prod),
                    broken_at=broken if invalid else None)

    drawn = _sample_distractors(rng, k, distractors)
    if fill_to is not None:
        # both members have the same length so far (a broken link keeps its tokens), so their draws stay aligned
        used = (sum(len(render_tokens(f)) for _, f in items) + len(items) + len(render_tokens(conclusion))
                + sum(_distractor_tokens(d) for d in drawn))
        if used > fill_to:
            raise ValueError(f"{rung} k={k} is {used} tokens before filling, past fill_to={fill_to}")
        target = used + int(rng.random() * (fill_to - used + 1))
        while True:
            d = _sample_distractors(rng, k, 1)[0]
            if used + _distractor_tokens(d) > target:
                break
            if not _consistent(drawn + [d]):  # shared by both members, so skipping it says nothing of the label
                continue
            drawn.append(d)
            used += _distractor_tokens(d)
        meta["n_distractors"] = len(drawn)
    for j, (src, stage, sneg, dst, dneg) in enumerate(drawn):
        items.append(((stage, 1, j), Implies(_lit(src, stage, sneg), _lit(dst, stage + 1, dneg))))
    if base is not None:
        items = [(key, _shift(f, base)) for key, f in items]
        conclusion = _shift(conclusion, base)
        meta["stage_base"] = base

    if order == "sorted":
        items.sort(key=lambda it: it[0])
    else:
        rng.shuffle(items)
    premises = [f for _, f in items]

    valid = entails_2cnf(premises, conclusion)
    if valid != (not invalid):
        raise AssertionError(f"2-SAT labeller disagrees with the construction for {rung} k={k}")

    inst = Instance(
        premises=premises,
        conclusion=conclusion,
        rule=f"compose_{rung}",
        form=f"compose_{rung}_invalid" if invalid else f"compose_{rung}",
        template_valid=not invalid,
        valid=valid,
        counterexample=None,
        proof_depth=k if valid else None,
        uses_negation=False,
        pair_id=pair_id,
        extra=meta,
    )
    inst.uses_negation = inst.n_negations > 0
    n_tokens = len(render_instance(inst).split())
    if n_tokens > MAX_TOKENS:
        raise AssertionError(f"{rung} k={k} rendered {n_tokens} tokens")
    dp = depth_parallel(rung, k)
    meta.update(n_tokens=n_tokens, n_negations=inst.n_negations, depth_parallel=dp, min_steps=dp,
                steps_sequential=k, depth_theory=depth_theory(rung, k))
    return inst


def _label(rung: str, p: tuple[int, ...]) -> list[int] | int:
    """Link label: translation b (Z5), (a, b) with x -> ax + b (F20), else the permutation."""
    if rung == "Z5":
        return p[0]
    if rung == "F20":
        return [(p[1] - p[0]) % 5, p[0]]
    return list(p)


__all__ = ["RUNGS", "GROUP_RUNGS", "StageAtom", "composition_chain", "render_tokens", "render_instance",
           "max_distractors_for", "fill_target", "depth_parallel", "depth_theory"]
