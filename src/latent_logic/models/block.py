"""Pre-norm transformer block and the shared token/position/readout scaffold.

Decision 5: LayerNorm with weight and bias, bias-free attention and MLP linears,
GELU, dropout 0. ``HEAD_VARIANTS`` maps the config's ``head_variant`` to an
attention class; only ``standard`` exists in Tier 1.

Decision 3: tied readout. The answer is read at the ``<sep>`` position as
``LN_f(h) @ tok.weight.T``; the caller restricts the logits to answer tokens.
Inputs are right-padded (positions are ``arange``); ``pad_mask`` is True at padding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import ModelConfig


class Attention(nn.Module):
    """Standard multi-head self-attention, bias-free q/k/v/o."""

    def __init__(self, d: int, n_heads: int) -> None:
        super().__init__()
        self.h = n_heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        B, L, d = x.shape

        def split(t: Tensor) -> Tensor:
            return t.view(B, L, self.h, d // self.h).transpose(1, 2)

        y = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(x)), split(self.v(x)),
                                           attn_mask=attn_mask)
        return self.o(y.transpose(1, 2).reshape(B, L, d))


def _unbuilt(name: str):
    def factory(d: int, n_heads: int) -> nn.Module:
        raise NotImplementedError(f"head_variant {name!r} is built in Tier 2/3, not Tier 1")

    return factory


HEAD_VARIANTS = {
    "standard": Attention,
    **{n: _unbuilt(n) for n in ("extra", "safer", "hrr", "tpr", "diff")},
}


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, mlp_hidden: int, head_variant: str = "standard") -> None:
        super().__init__()
        if head_variant not in HEAD_VARIANTS:
            raise ValueError(f"unknown head_variant {head_variant!r}")
        self.ln1 = nn.LayerNorm(d)
        self.attn = HEAD_VARIANTS[head_variant](d, n_heads)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mlp_hidden, bias=False)
        self.fc2 = nn.Linear(mlp_hidden, d, bias=False)

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x), attn_mask)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


@dataclass
class ModelOutput:
    logits: Tensor  # [B, V] at <sep>, over the full vocabulary
    pre_norm: Tensor  # [B, d] residual at <sep> before the final LayerNorm
    post_norm: Tensor  # [B, d] after the final LayerNorm (EXP-1 5(c) identity)
    # arm 1: residual after each layer; arm 2: h_1..h_T (lists of [B, L, d])
    states: list[Tensor] | None = None
    # arm 2 only
    T: int | None = None
    iter_logits: Tensor | None = None  # [T, B, V]; answer distributions: halting.answer_probs
    iter_pre_norm: Tensor | None = None  # [T, B, d]
    iter_post_norm: Tensor | None = None  # [T, B, d]
    extra: dict = field(default_factory=dict)


class SeqModel(nn.Module):
    """Token + learned absolute position embedding, mask construction, tied readout."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d)
        self.pos = nn.Embedding(cfg.max_len, cfg.d)
        self.ln_f = nn.LayerNorm(cfg.d)
        std = cfg.d ** -0.5  # unit-variance tied logits at init
        nn.init.normal_(self.tok.weight, std=std)
        nn.init.normal_(self.pos.weight, std=std)

    def embed(self, ids: Tensor, pos_offset: Tensor | None = None) -> Tensor:
        """``pos_offset`` [B] (T1-D12) starts row b at position ``pos_offset[b]``; the caller keeps every real token
        inside the table, and positions past it (padding only) are clamped to the last row."""
        L = ids.shape[1]
        if L > self.cfg.max_len:
            raise ValueError(f"sequence length {L} exceeds the position table ({self.cfg.max_len})")
        if pos_offset is None:
            return self.tok(ids) + self.pos(torch.arange(L, device=ids.device))[None]
        pos = (torch.arange(L, device=ids.device)[None] + pos_offset[:, None]).clamp_max(self.cfg.max_len - 1)
        return self.tok(ids) + self.pos(pos)

    def attn_mask(self, pad_mask: Tensor) -> Tensor:
        """Boolean [B, 1, L, L] mask, True = may attend; keys at padding are excluded."""
        L = pad_mask.shape[1]
        ok = (~pad_mask)[:, None, None, :].expand(-1, 1, L, -1)
        if self.cfg.causal:
            ok = ok & torch.ones(L, L, dtype=torch.bool, device=pad_mask.device).tril()[None, None]
        return ok

    def readout(self, h: Tensor, sep_index: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """h [B, L, d] -> (logits [B, V], pre_norm [B, d], post_norm [B, d])."""
        pre = h[torch.arange(h.shape[0], device=h.device), sep_index]
        post = self.ln_f(pre)
        return post @ self.tok.weight.T, pre, post
