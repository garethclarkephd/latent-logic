"""Activation capture over full truth tables (EXP-1 section 5, 5(c) and section 10; plan task 8).

``capture_residuals`` renders each formula on all ``2^n`` assignments in ``character_index`` bit order
(row ``m`` has bit ``i`` = value of ``atoms[i]``), runs a frozen model, and stores the residual stream at
every stage as ``H[f, m, stage, position, d]``.

* Stages: the residual after each layer (arm 1), or h_1..h_T of the looped core without exit (arm 2).
* ``H`` is pre-final-norm, ``H_post`` is ``LN_f(H)`` (decision 3: the logit identity of 5(c) holds on
  ``H_post``). ``logits[f, m, stage]`` is the binary logit (e_1 - e_0) . LN_f(h_sep) at every stage
  (a logit lens at intermediate arm-1 layers; at the last stage it is the model's own readout).
* Inputs are the generator's layout (``formula-tokens ; p = b q = b ...``), built from its own
  ``SEP`` and assignment-token helper, never hand-formatted. Sequences are right-padded to ``seq_len``
  (default the model's position-table length, the run's ``max_len``); the states at padding positions
  are computed but meaningless.
* Full capture is large: ``H`` and ``H_post`` are each ``F * 2^n * stages * positions * d * 4`` bytes
  (500 formulas, 16 iterations, 66 positions, d = 64: 4.3 GB each, 8.6 GB for both, preallocated up
  front), see :func:`capture_bytes`. The default
  ``positions="all"`` follows the spec; pass ``positions="sep"`` (the answer position only, 1 slot) or a
  list of indices when memory matters, ``stages=[...]`` to keep some stages, ``post_norm=False`` to skip
  ``H_post`` (recomputable as ``ln_f(H)``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch
from torch import Tensor

from ..data.tasks import EVALUATE_ATOMS, SEP, _assignment_tokens
from ..logic.formula import Formula, parse, render

# record -> (token ids of ``<bos> input <sep>``, index of ``<sep>``); ``train.data.Vocab.encode`` fits.
EncodeFn = Callable[[dict], "tuple[Sequence[int], int]"]


@dataclass
class ResidualTensor:
    H: Tensor  # [F, 2^n, S, P, d] float32, pre-final-norm
    H_post: Tensor | None  # same shape, after the final LayerNorm (None if ``post_norm=False``)
    logits: Tensor  # [F, 2^n, S] binary logit (e_1 - e_0) . LN_f(h_sep)
    formulas: list[str]  # rendered formula keys, in order
    assignment_order: list[tuple[int, ...]]  # row m -> bits (bit i = value of atoms[i])
    atoms: tuple[str, ...]
    sep_index: Tensor  # [F] position of ``<sep>`` (the answer position) per formula
    truth: Tensor  # [F, 2^n] semantic label of each row, +1 true / -1 false
    position_kind: str  # "all" (P = seq_len), "sep" (P = 1, each formula's own <sep>) or "list"
    positions: list[int] | None  # absolute indices on the P axis when position_kind == "list"
    stages: list[int]  # stage indices stored on the S axis (0-based; arm 1 layer, arm 2 iteration - 1)
    stage_kind: str  # "layer" | "iteration"
    answer_ids: tuple[int, int]  # token ids of the answers (0, 1)

    def answer_states(self, post: bool = False) -> Tensor:
        """States at each formula's ``<sep>``: [F, 2^n, S, d] (needs ``positions`` "all" or to include it)."""
        H = self.H_post if post else self.H
        if H is None:
            raise ValueError("post-norm states were not captured")
        F_ = H.shape[0]
        if self.position_kind == "sep":
            return H[:, :, :, 0]
        if self.position_kind == "all":
            idx = self.sep_index
        else:
            lookup = {p: i for i, p in enumerate(self.positions)}
            idx = torch.tensor([lookup[int(s)] for s in self.sep_index])
        return H[torch.arange(F_), :, :, idx]  # advanced indices on dims 0 and 3 -> [F, 2^n, S, d]


def capture_bytes(n_formulas: int, n_stages: int, n_positions: int, d: int, n_atoms: int = 5,
                  tensors: int = 2) -> int:
    """Bytes held by the stored states (``tensors`` = 2 for pre- plus post-norm)."""
    return n_formulas * (1 << n_atoms) * n_stages * n_positions * d * 4 * tensors


def _formula_tokens(f: "Formula | str", style: str) -> list[str]:
    if isinstance(f, str):
        parse(f)  # fail early on text that is not a formula
        return f.split()
    return render(f, style).split()


def capture_residuals(model, formulas: Sequence["Formula | str"], encode_fn: EncodeFn,
                      answer_ids: tuple[int, int], *, atoms: Sequence[str] = EVALUATE_ATOMS,
                      positions: "str | Sequence[int]" = "all", stages: Sequence[int] | None = None,
                      iterations: int | None = None, seq_len: int | None = None, pad_id: int = 0,
                      style: str = "symbolic", post_norm: bool = True, batch_size: int = 512,
                      device: str | torch.device | None = None) -> ResidualTensor:
    """Run ``model`` on every formula x all ``2^len(atoms)`` assignments and store its residuals.

    ``formulas``: ``Formula`` objects (rendered in ``style``) or the generator's rendered keys
    (``meta.formula``). ``encode_fn(record) -> (ids, sep_index)`` maps ``{"input": ...}`` to the ids of
    ``<bos> input <sep>`` and the index of ``<sep>``. ``answer_ids = (id of "0", id of "1")``.
    ``positions``: "all", "sep" (answer position only) or absolute indices. ``stages``: indices into the
    model's stages (default all). ``iterations``: looped arm only, iterations to run (default ``T_max``).
    The model's train/eval mode is restored on exit.
    """
    atoms = tuple(atoms)
    n = len(atoms)
    n_assign = 1 << n
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    looped = model.cfg.arm == "looped"
    n_stages_all = (iterations or model.cfg.T_max) if looped else model.cfg.n_layers
    stage_ids = list(range(n_stages_all)) if stages is None else [int(s) for s in stages]
    if iterations is not None and not looped:
        raise ValueError("`iterations` applies to the looped arm only")

    assignment_order = [tuple((m >> i) & 1 for i in range(n)) for m in range(n_assign)]
    names, seqs, seps, truth = [], [], [], []
    for f in formulas:
        toks = _formula_tokens(f, style)
        names.append(" ".join(toks))
        parsed = f if isinstance(f, Formula) else parse(toks)
        f_seq, f_sep, f_truth = [], None, []
        for bits in assignment_order:
            asg = {atoms[i]: bool(bits[i]) for i in range(n)}
            record = {"input": " ".join([*toks, SEP, *_assignment_tokens(asg)])}
            ids, sep = encode_fn(record)
            if f_sep is not None and sep != f_sep:
                raise ValueError("`<sep>` position differs between assignments of one formula")
            f_seq.append(list(ids))
            f_sep = sep
            f_truth.append(1.0 if parsed.evaluate(asg) else -1.0)
        seqs.append(f_seq)
        seps.append(f_sep)
        truth.append(f_truth)
    F_ = len(names)
    longest = max((len(s) for fs in seqs for s in fs), default=0)
    seq_len = seq_len or model.cfg.max_len
    if longest > seq_len:
        raise ValueError(f"longest sequence {longest} exceeds seq_len {seq_len}")
    if positions == "all":
        pos_kind, pos_list, P = "all", None, seq_len
    elif positions == "sep":  # one slot: each formula's own <sep> (its length, hence its index, varies)
        pos_kind, pos_list, P = "sep", None, 1
    else:
        pos_kind, pos_list = "list", sorted(int(p) for p in positions)
        P = len(pos_list)

    ids_all = torch.full((F_ * n_assign, seq_len), pad_id, dtype=torch.long)
    for fi, fs in enumerate(seqs):
        for m, s in enumerate(fs):
            ids_all[fi * n_assign + m, : len(s)] = torch.tensor(s)
    pad_all = torch.arange(seq_len)[None, :] >= torch.tensor(
        [len(s) for fs in seqs for s in fs])[:, None]
    sep_all = torch.tensor([seps[fi] for fi in range(F_) for _ in range(n_assign)])

    d = model.cfg.d
    S = len(stage_ids)
    H = torch.empty(F_ * n_assign, S, P, d, dtype=torch.float32)
    H_post = torch.empty_like(H) if post_norm else None
    logits = torch.empty(F_ * n_assign, S, dtype=torch.float32)
    w = (model.tok.weight[answer_ids[1]] - model.tok.weight[answer_ids[0]]).detach().to(device)
    was_training = model.training
    model.eval()
    model.to(device)
    try:
        with torch.no_grad():
            for lo in range(0, F_ * n_assign, batch_size):
                hi = min(lo + batch_size, F_ * n_assign)
                ids = ids_all[lo:hi].to(device)
                pad = pad_all[lo:hi].to(device)
                sep = sep_all[lo:hi].to(device)
                if looped:
                    out = model(ids, pad, sep, T=n_stages_all, return_states=True)
                else:
                    out = model(ids, pad, sep, return_states=True)
                states = [out.states[s] for s in stage_ids]  # each [B, L, d]
                pre = torch.stack(states, dim=1)  # [B, S, L, d]
                post = model.ln_f(pre)
                rows = torch.arange(hi - lo, device=device)
                # binary logit by elementwise product (no matmul: exact in float32, no TF32 rounding)
                logits[lo:hi] = (post[rows, :, sep] * w).sum(-1).float().cpu()
                if pos_kind == "all":
                    sel_pre, sel_post = pre, post
                elif pos_kind == "sep":
                    sel_pre, sel_post = pre[rows, :, sep][:, :, None], post[rows, :, sep][:, :, None]
                else:
                    idx = torch.tensor(pos_list, device=device)
                    sel_pre, sel_post = pre[:, :, idx], post[:, :, idx]
                H[lo:hi] = sel_pre.float().cpu()
                if H_post is not None:
                    H_post[lo:hi] = sel_post.float().cpu()
    finally:
        model.train(was_training)

    shape = (F_, n_assign, S)
    return ResidualTensor(
        H=H.view(*shape, P, d),
        H_post=None if H_post is None else H_post.view(*shape, P, d),
        logits=logits.view(*shape),
        formulas=names,
        assignment_order=assignment_order,
        atoms=atoms,
        sep_index=torch.tensor(seps),
        truth=torch.tensor(truth, dtype=torch.float32),
        position_kind=pos_kind,
        positions=pos_list,
        stages=stage_ids,
        stage_kind="iteration" if looped else "layer",
        answer_ids=(int(answer_ids[0]), int(answer_ids[1])),
    )
