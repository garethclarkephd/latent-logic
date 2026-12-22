"""``entail``: propositional entailment with the label decorrelated from surface statistics.

Record: ``{"id", "task", "input", "target", "meta"}`` with ``input`` =
``P1 , P2 , P3 ⊢ C`` (1-3 premises, tokens space-separated, binary
sub-formulas parenthesised below the top level) and ``target`` =
``"valid"`` / ``"invalid"`` decided by the truth table (semantics, never a
template). ``ops`` without ``"not"`` gives task ``entail_pos`` (tier-0 decision
4), the negation-free control fragment.

Sampling (all seeded):

1. Premises are drawn uniformly within a depth level of the enumerated
   formulas (depth chosen by ``depth_weights``), distinct, 1-3 of them. Let
   ``pm`` be the number of models of the premise set over the generator's atoms.
2. **Conclusion strength.** A conclusion with ``cm`` models can be valid only if
   ``cm >= pm`` (the premises' models must lie inside the conclusion's), so
   ``cm < pm`` alone fixes the label (6.7% of raw items, all invalid; with the
   weak/strong prior the pair ``(pm, cm)`` had 0.085 bits of label information
   and a held-out cell-majority accuracy of 0.59). Such items are never
   generated (``cm < pm`` cells cannot be balanced). Among the rest the
   conclusion's model count is chosen first, from the counts for which both a
   valid and an invalid conclusion exist; the label is then the side the
   ``(pm, cm)`` cell is short of (random on a tie), and the conclusion is drawn
   uniformly (same depth scheme) from the pool indexed by ``(premise models,
   label, cm)``. Building the proposal this way makes the strength strata almost
   never reject.
3. **Restatements.** A conclusion logically equivalent to a single premise
   restates it (31% of raw valid items); it is rejected unless
   ``allow_restatement``. The conjunction case (a conclusion equivalent to the
   whole premise *set*, 2-3 premises, none of them alone) is kept: it is a
   genuine one-step inference, and the share of valid items it makes up is
   recorded per item (``meta.equiv_conjunction``) and reported by the tests.
4. **Stratified acceptance** (the decorrelation, design review 4.2). The
   generator keeps ``d = #valid - #invalid`` for every *stratum* among the
   accepted records and accepts a candidate only if that keeps ``|d|`` within
   a tolerance (``entail_records`` docstring) in every stratum the candidate
   falls in. Strata: the global one (exact 50/50); the five design review
   features (conclusion length, premise-set length, negation count, atom
   overlap, conclusion top connective); the ``shortcut.SURFACE_FEATURES``
   (total length, negation parity, distinct atoms); number of premises,
   conclusion negations and depth; the premise set's model count; the
   *conclusion strength* family: ``cm``, ``(pm, cm)``, ``(pm, cm, n_premises)``,
   ``(pm, cm, conclusion top)`` and ``(pm, cm, distinct atoms)``; the
   *structural-cue* family: "a premise is a proper sub-formula of the
   conclusion" (``csub``), "the conclusion is a proper sub-formula of a
   premise" (``psub``), and the joints ``(csub, psub, conclusion top is some
   premise's top)`` and ``(csub, psub, that, conclusion top connective occurs
   anywhere in the premises)``; and, because marginal count features leave the
   formula prior open (weak conclusions such as ``(p ∨ q) ∨ r`` are valid far
   more often than strong ones, so an n-gram model of the conclusion scored
   0.59), formula *identity* (each premise, the last premise, the
   conclusion), the local-window baseline's whole 6-token view, and the exact
   token multiset (which removes bag-of-tokens and distance-0 kNN lookups).
   Strata are marginal, not joint, except where a joint is named above.
   Exact balance of a small stratum makes its members anti-predict each other,
   so the tolerance is >= 2 and larger for the window and bag strata. The
   tolerances were tuned on pair-safe random splits of 20K and 80K corpora. Measured on
   the 80K corpora by the tier-0 gate (``docs/results/tier0-gate.md``; mean over three
   split seeds, per ``n_premises`` group): on the random split the lookup baselines'
   accuracy ranges over 0.47-0.51 (the lowest, 0.471, is nearest-neighbour on
   one-premise ``entail_pos``; so the band is [0.47, 0.51], not symmetric about 0.5,
   and the 0.47 edge is touched). On the compound split, which holds out whole
   premise-top / conclusion-top combinations, nearest-neighbour on one-premise items
   falls to 0.43 (normalised -0.09 to -0.10 on average, -0.14 on the worst seed),
   the anti-prediction described above. That passes the mean-over-seeds gate with
   0.01 to spare; it is not a margin.
5. Degenerate problems are rejected unless ``allow_degenerate``: premise sets
   with no model (everything follows) and constant conclusions (tautologies
   and contradictions), whose labels would be detectable from the shape alone
   or are vacuous. A conclusion equal to a premise is always rejected, and a
   problem is unique up to premise order.

Accepted records are emitted in shuffled blocks of ``block`` so the label
sequence is not a near-alternation caused by the global stratum.

Compute fields come from :func:`latent_logic.logic.proof.prove`, called only
for accepted *valid* records (an invalid one cannot be proved, the rules being
sound). ``None`` from ``prove`` means "no proof within the admissible set", not
"invalid": such valid items are kept with ``depth_parallel`` and
``steps_sequential`` None and ``meta.proved`` False (progress ledger, spec
issue 3). ``min_steps`` is an alias of ``depth_parallel`` and is never a
halting target. ``compute_proofs=False`` skips the search (fields None,
``proved`` None) for fast corpora.

``style="ascii"`` renders ``~ & | ->`` and the turnstile as ``|-`` (pure ASCII). Ids are
``entail-s<seed>-<idx>`` / ``entail_pos-s<seed>-<idx>``. Inputs are distinct within a
call: a problem is unique up to premise order (stratum 5 above), so no two records
share an input. ``ops`` must name at least one of ``and``/``or``/``imp`` (a ValueError
otherwise; the CLI turns it into a usage error).
"""

from __future__ import annotations

import random
from bisect import bisect_right
from collections import defaultdict
from typing import Iterator, NamedTuple, Sequence

from ..logic.formula import (
    Atom,
    Binary,
    Formula,
    Not,
    atoms_of,
    enumerate_by_depth,
    negations,
    tokens,
    top_connective,
)
from ..logic.proof import prove
from .style import TURNSTILE, turnstile

STRATA = (
    "conclusion_length", "premise_set_length", "neg_count", "atom_overlap", "conclusion_top",
    "length", "neg_parity", "distinct_atoms", "n_premises", "conclusion_negations",
    "conclusion_depth",
)
"""Features whose label-balance is enforced. The first five are the design review
4.2 list; ``length``, ``neg_parity`` and ``distinct_atoms`` mirror
``shortcut.SURFACE_FEATURES``; the rest are cheap extra shortcuts. The model-count
and structural-cue families of the module docstring are enforced in addition."""

_CNT = 8  # bits per token count in the bag-of-tokens integer code


class _Item(NamedTuple):
    idx: int
    formula: Formula
    mask: int  # truth table as a bitmask over assignments
    pop: int  # number of models (popcount of mask)
    toks: tuple[str, ...]
    ntok: int
    neg: int
    abits: int  # atoms as a bitmask
    top: str
    depth: int
    code: int  # token multiset as an integer (additive: code(a+b) = code(a)+code(b))
    subs: frozenset  # idx of proper sub-formulas
    ops: frozenset  # connectives used (``not``, ``and``, ...)


def _walk_ops(f: Formula) -> frozenset:
    if isinstance(f, Atom):
        return frozenset()
    if isinstance(f, Not):
        return frozenset({"not"}) | _walk_ops(f.arg)
    assert isinstance(f, Binary)
    return frozenset({f.op}) | _walk_ops(f.left) | _walk_ops(f.right)


def _build_items(atoms: Sequence[str], max_depth: int, ops: Sequence[str],
                 style: str) -> tuple[list[list[_Item]], dict[str, int]]:
    """Items by depth level, and the integer codes of the separators ``,`` and ``⊢``."""
    names = sorted(atoms)
    n = len(names)
    bit = {a: 1 << i for i, a in enumerate(names)}
    assigns = [{a: bool((i >> j) & 1) for j, a in enumerate(names)} for i in range(1 << n)]
    levels = enumerate_by_depth(tuple(atoms), max_depth, tuple(ops))
    index: dict[Formula, int] = {}
    for level in levels:
        for f in level:
            index[f] = len(index)
    subs_of: dict[int, frozenset] = {}

    def subs(f: Formula) -> frozenset:
        i = index[f]
        if i not in subs_of:
            kids = [f.arg] if isinstance(f, Not) else [f.left, f.right] if isinstance(f, Binary) else []
            s: frozenset = frozenset()
            for g in kids:
                s = s | {index[g]} | subs(g)
            subs_of[i] = s
        return subs_of[i]

    tid: dict[str, int] = {}
    out: list[list[_Item]] = []
    for d, level in enumerate(levels):
        items = []
        for f in level:
            mask = 0
            for i, a in enumerate(assigns):
                if f.evaluate(a):
                    mask |= 1 << i
            toks = tuple(tokens(f, style))
            code = 0
            for t in toks:
                code += 1 << (_CNT * tid.setdefault(t, len(tid)))
            abits = 0
            for a in atoms_of(f):
                abits |= bit[a]
            items.append(_Item(index[f], f, mask, mask.bit_count(), toks, len(toks), negations(f),
                               abits, top_connective(f), d, code, subs(f), _walk_ops(f)))
        out.append(items)
    # separators get codes after the formula tokens so every token has a field
    for t in (",", TURNSTILE):
        tid.setdefault(t, len(tid))
    return out, {t: 1 << (_CNT * tid[t]) for t in (",", TURNSTILE)}


class _Pool(NamedTuple):
    items: list
    cum: list
    total: float


def _pool(items: list[_Item], weight: dict[int, float]) -> _Pool | None:
    cum: list[float] = []
    t = 0.0
    for it in items:
        t += weight[it.idx]
        cum.append(t)
    return _Pool(items, cum, t) if items else None


def _draw(rng: random.Random, pool: _Pool) -> _Item:
    return pool.items[bisect_right(pool.cum, rng.random() * pool.total)]


def _window_key(prem: list[_Item], c: _Item, window: int) -> tuple:
    """The last ``window`` tokens of the rendered input."""
    need = window - c.ntok
    if need <= 0:
        return c.toks[-window:]
    pre: tuple = (TURNSTILE,)
    for j in range(len(prem) - 1, -1, -1):
        if len(pre) >= need:
            break
        pre = prem[j].toks + pre
        if j and len(pre) < need:
            pre = (",",) + pre
    return (pre + c.toks)[-window:]


def _input_tokens(prem: list[_Item], c: _Item, ts: str = TURNSTILE) -> list[str]:
    toks: list[str] = []
    for j, it in enumerate(prem):
        if j:
            toks.append(",")
        toks += it.toks
    toks.append(ts)
    toks += c.toks
    return toks


class _Info(NamedTuple):
    feats: tuple  # the STRATA features, in order
    m: int  # premise-set models (bitmask)
    pm: int
    cm: int
    csub: bool
    psub: bool
    ctop_p: bool  # conclusion's top connective is the top connective of a premise
    ctop_any: bool  # conclusion's top connective occurs anywhere in the premises
    equiv_conj: bool  # conclusion has exactly the premise set's models
    restates: bool  # conclusion equivalent to a single premise


def _info(prem: list[_Item], c: _Item, m: int) -> _Info:
    k = len(prem)
    plen = k - 1
    pabits = 0
    neg = c.neg
    pops: set = set()
    ptops: set = set()
    pids: list = []
    cs = c.subs
    csub = psub = restates = False
    for it in prem:
        plen += it.ntok
        pabits |= it.abits
        neg += it.neg
        ptops.add(it.top)
        pops |= it.ops
        pids.append(it.idx)
        if it.idx in cs:
            csub = True
        if c.idx in it.subs:
            psub = True
        if it.mask == c.mask:
            restates = True
    ctop_any = c.top in pops
    feats = (
        c.ntok,                              # conclusion_length
        plen,                                # premise_set_length
        neg,                                 # neg_count
        (c.abits & pabits).bit_count(),      # atom_overlap
        c.top,                               # conclusion_top
        plen + 1 + c.ntok,                   # length
        neg % 2,                             # neg_parity
        (pabits | c.abits).bit_count(),      # distinct_atoms
        k,                                   # n_premises
        c.neg,                               # conclusion_negations
        c.depth,                             # conclusion_depth
    )
    return _Info(feats, m, m.bit_count(), c.pop, csub, psub, c.top in ptops, ctop_any,
                 c.mask == m, restates)


def _strata(prem: list[_Item], c: _Item, info: _Info, window: int, sep: dict[str, int]) -> Iterator[tuple]:
    """Lazily yield ``(key, kind)`` for every stratum a candidate falls in, cheapest and
    most restrictive first, so a rejected candidate pays for few of them.

    kind ``"all"``: the global stratum (fixed tolerance); ``"win"``: the local-window
    view; ``"bag"``: exact token multiset; ``"fine"``/``"coarse"``: everything else.
    """
    yield ("all",), "all"
    pm, cm = info.pm, info.cm
    f = info.feats
    yield ("MC", pm, cm), "coarse"
    for it in prem:
        yield ("P", it.idx), "fine"        # premise formula identity (any slot)
    yield ("L", prem[-1].idx), "fine"      # last premise (next to the turnstile)
    yield ("C", c.idx), "fine"             # conclusion formula identity
    yield ("W", _window_key(prem, c, window)), "win"  # the local-window baseline's whole view
    code = sep[TURNSTILE] + (len(prem) - 1) * sep[","] + c.code
    for it in prem:
        code += it.code
    yield ("B", code), "bag"               # exact token multiset
    yield ("M", pm), "coarse"              # models of the premise set
    yield ("mc", cm), "coarse"
    yield ("mck", pm, cm, f[8]), "coarse"
    yield ("mct", pm, cm, c.top), "coarse"
    yield ("mcn", pm, cm, f[7]), "coarse"
    csub, psub = info.csub, info.psub
    yield ("cs", csub), "coarse"
    yield ("ps", psub), "coarse"
    yield ("csp", csub, psub, info.ctop_p), "coarse"
    yield ("cspa", csub, psub, info.ctop_p, info.ctop_any), "coarse"
    for i, v in enumerate(f):
        yield ("f", i, v), "coarse"


def entail_records(n: int = 80000, n_premises: Sequence[int] = (1, 2, 3), max_depth: int = 2,
                   atoms: Sequence[str] = ("p", "q", "r"),
                   ops: Sequence[str] = ("not", "and", "or", "imp"), style: str = "symbolic",
                   seed: int = 0, depth_weights: Sequence[float] = (1.0, 3.0, 6.0), tol: float = 2,
                   tol_bag: float = 2.25, tol_window: float = 8, window: int = 6, scale: int = 100,
                   decorrelate: bool = True, allow_degenerate: bool = False,
                   allow_restatement: bool = False,
                   compute_proofs: bool = True, block: int = 1024,
                   max_stall: int = 200000, relax_every: int = 4000, tol_sqrt: float = 1.0,
                   sqrt_bag: float = 0.3, sqrt_window: float = 0.0, sqrt_fine: float = 0.0) -> Iterator[dict]:
    """Yield ``n`` entailment records. See the module docstring for the method.

    A stratum with ``size`` accepted records tolerates ``|valid - invalid| <=
    base + size // scale + c * sqrt(size) + stall // relax_every``. ``base`` is
    ``tol`` (``tol_bag`` for the token-multiset stratum, ``tol_window`` for the
    local-window one); the global stratum uses the fixed ``tol`` alone. ``c`` is
    ``tol_sqrt`` for the ``coarse`` strata (model counts, structural cues,
    feature strata), ``sqrt_bag`` for the token multiset, and ``sqrt_window`` /
    ``sqrt_fine`` (formula identity) for the others. ``stall`` is the number of
    consecutive rejections: it relaxes a deadlock (every available candidate of
    the needed label sits in some full stratum) by one for that decision and
    resets on the next acceptance, so generation always progresses. A fractional
    limit admits the step beyond its floor with probability equal to the
    fractional part, which lets the tolerances be tuned continuously.

    Why not exact balance everywhere: a stratum balanced exactly makes its
    members anti-predict each other (a held-out item's label opposes its
    train-side majority), pushing lookup baselines *below* chance, and the effect
    grows with corpus size because strata get bigger (nearest-neighbour fell from
    0.49 at 20K to 0.46 at 80K with constant tolerances). The sqrt terms keep the
    tolerance near the sampling noise of an unconstrained stratum. The defaults
    were tuned so that every lookup baseline's mean accuracy is within ~0.02 of
    0.5 on pair-safe random splits of 20K and 80K corpora.

    ``allow_restatement`` keeps conclusions equivalent to a single premise
    (default: rejected). ``decorrelate=False`` skips the stratified acceptance,
    the ``cm >= pm`` restriction and the label-driven proposal (only for the
    test that proves the MI check can fail). ``max_stall`` is the number of
    consecutive rejected candidates after which generation gives up.
    """
    ops = tuple(ops)
    if unknown := set(ops) - {"not", "and", "or", "imp"}:
        raise ValueError(f"unknown ops {sorted(unknown)}; expected a subset of ('not', 'and', 'or', 'imp')")
    if not {"and", "or", "imp"} & set(ops):
        raise ValueError("entail needs at least one binary connective among 'and', 'or', 'imp'; "
                         f"got ops={list(ops)}")
    rng = random.Random(seed)
    levels, sep = _build_items(atoms, max_depth, ops, style)
    weights = list(depth_weights[:len(levels)])
    weights += [weights[-1] if weights else 1.0] * (len(levels) - len(weights))
    full = (1 << (1 << len(atoms))) - 1
    task = "entail" if "not" in ops else "entail_pos"
    ts = turnstile(style)  # the balancing works on the canonical ⊢; only the emitted text differs
    base = {"all": tol, "fine": tol, "coarse": tol, "bag": tol_bag, "win": tol_window}
    sqrt_coef = {"fine": sqrt_fine, "coarse": tol_sqrt, "bag": sqrt_bag, "win": sqrt_window}

    weight = {it.idx: weights[d] / len(level) for d, level in enumerate(levels) for it in level}
    everything = [it for level in levels for it in level]
    prem_pool = _pool(everything, weight)
    concl_items = [it for it in everything if allow_degenerate or it.mask not in (0, full)]
    maskw: dict[int, float] = defaultdict(float)  # total proposal weight per truth table
    for it in concl_items:
        maskw[it.mask] += weight[it.idx]
    by_pop: dict[int, list[_Item]] = defaultdict(list)
    for it in concl_items:
        by_pop[it.pop].append(it)
    pops = sorted(by_pop)
    cell_cache: dict[int, list] = {}
    ks = list(n_premises)

    def cells(m: int) -> list:
        """``[(cm, valid_pool, invalid_pool)]`` for premise models ``m`` (either pool may be None)."""
        if m not in cell_cache:
            out = []
            for pop in pops:
                items = by_pop[pop]
                out.append((pop,
                            _pool([it for it in items if (m & ~it.mask) == 0], weight),
                            _pool([it for it in items if (m & ~it.mask) != 0], weight)))
            cell_cache[m] = out
        return cell_cache[m]

    imbalance: dict[tuple, int] = {}
    size: dict[tuple, int] = {}

    def candidates() -> Iterator[tuple[list[_Item], _Item, bool, int]]:
        """Endless stream of (premises, conclusion, valid, premise models)."""
        while True:
            k = ks[0] if len(ks) == 1 else rng.choice(ks)
            prem = [_draw(rng, prem_pool) for _ in range(k)]
            if len({it.idx for it in prem}) != k:
                continue
            m = full
            for it in prem:
                m &= it.mask
            if m == 0 and not allow_degenerate:
                continue  # premises with no model: everything follows
            pm = m.bit_count()
            # a restatement is a conclusion with a premise's truth table (equal formulas included)
            excl = set() if allow_restatement else {it.mask for it in prem}
            ex_ids = {it.idx for it in prem}
            avail = []
            for pop, vp, ip in cells(m):
                if decorrelate and pop < pm:
                    continue
                av = vp.total if vp else 0.0
                ai = ip.total if ip else 0.0
                for x in excl:
                    if x.bit_count() == pop:
                        if (m & ~x) == 0:
                            av -= maskw.get(x, 0.0)
                        else:
                            ai -= maskw.get(x, 0.0)
                avail.append((pop, vp, ip, av, ai))
            if decorrelate:
                w = [min(a[3], a[4]) for a in avail]
                if not any(x > 1e-12 for x in w):
                    continue
                cell = rng.choices(avail, weights=w)[0]
                kk = ("MC", pm, cell[0])
                d = imbalance.get(kk, 0)
                sz = size.get(kk, 0)
                lim = int(tol + sz // scale + tol_sqrt * sz ** 0.5)
                # a coin flip, unless one label would leave the cell outside its tolerance
                want_valid = d - 1 < -lim or (d + 1 <= lim and rng.random() < 0.5)
            else:
                want_valid = rng.random() < 0.5
                w = [a[3] if want_valid else a[4] for a in avail]
                if not any(x > 1e-12 for x in w):
                    continue
                cell = rng.choices(avail, weights=w)[0]
            pool = cell[1] if want_valid else cell[2]
            for _ in range(12):
                c = _draw(rng, pool)
                if c.mask in excl or c.idx in ex_ids:
                    continue
                yield prem, c, want_valid, m
                break

    pending: list[tuple[list[_Item], _Item, bool, _Info]] = []
    emitted = 0

    def flush() -> Iterator[dict]:
        nonlocal emitted
        rng.shuffle(pending)
        for prem, c, valid, info in pending:
            toks = _input_tokens(prem, c, ts)
            res = prove([it.formula for it in prem], c.formula) if (compute_proofs and valid) else None
            dp = res.depth_parallel if res else None
            feats = info.feats
            yield {
                "id": f"{task}-s{seed}-{emitted:07d}",
                "task": task,
                "input": " ".join(toks),
                "target": "valid" if valid else "invalid",
                "meta": {
                    "min_steps": dp,
                    "depth_parallel": dp,
                    "steps_sequential": res.steps_sequential if res else None,
                    "proved": (res is not None) if compute_proofs else None,
                    "n_premises": len(prem),
                    "conclusion_top": c.top,
                    "negations": feats[2],
                    "atom_overlap": feats[3],
                    "conclusion_length": feats[0],
                    "premise_set_length": feats[1],
                    "n_atoms": feats[7],
                    "premise_models": info.pm,
                    "conclusion_models": info.cm,
                    "equiv_conjunction": info.equiv_conj,
                    "restates_premise": info.restates,
                },
            }
            emitted += 1
        pending.clear()

    seen: set = set()
    n_accepted = 0
    stall = 0
    for prem, c, valid, m in candidates():
        if n_accepted >= n:
            break
        key = (frozenset(it.idx for it in prem), c.idx)
        ok = key not in seen
        info = _info(prem, c, m)
        strata: list[tuple] = []
        if ok and decorrelate:
            sgn = 1 if valid else -1
            relax = stall // relax_every
            for k, kind in _strata(prem, c, info, window, sep):
                lim = base[kind] + relax
                if kind != "all":
                    sz = size.get(k, 0)
                    lim += sz // scale
                    lim += sqrt_coef[kind] * sz ** 0.5
                a = abs(imbalance.get(k, 0) + sgn)
                if a > lim:
                    # a fractional limit admits the next step with probability frac(lim)
                    fl = int(lim)
                    if a > fl + 1 or rng.random() >= lim - fl:
                        ok = False
                        break
                strata.append(k)
        if not ok:
            stall += 1
            if stall > max_stall:
                raise RuntimeError(f"entail generator stalled after {n_accepted} records; relax tol or widen the pool")
            continue
        stall = 0
        seen.add(key)
        if decorrelate:
            sgn = 1 if valid else -1
            for k in strata:
                imbalance[k] = imbalance.get(k, 0) + sgn
                size[k] = size.get(k, 0) + 1
        pending.append((prem, c, valid, info))
        n_accepted += 1
        if len(pending) >= block:
            yield from flush()
    yield from flush()
