"""Arm 2: looped transformer (decision 6; design review 4.3, 4.4).

h_0 = 0, h_{t+1} = core(h_t + e) with e = token + position embedding injected
every iteration. Training samples T ~ round(LogNormal(log 6, 0.5)) clipped to
[1, T_max] per batch and backpropagates through the last 4 iterations only;
earlier ones run under ``no_grad``. Evaluation runs T_max iterations and returns
the per-iteration answer distributions. Exit logic lives in ``halting.py``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .block import Block, ModelOutput, SeqModel
from .config import ModelConfig

GRAD_ITERS = 4
T_LOG_MEAN = math.log(6.0)
T_LOG_STD = 0.5


class Looped(SeqModel):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.core = nn.ModuleList(
            Block(cfg.d, cfg.n_heads, cfg.mlp_hidden, cfg.head_variant) for _ in range(cfg.n_core_blocks)
        )

    def core_step(self, x: Tensor, mask: Tensor) -> Tensor:
        for blk in self.core:
            x = blk(x, mask)
        return x

    def sample_T(self, generator: torch.Generator | None = None) -> int:
        z = torch.randn((), generator=generator).item()
        return int(min(max(round(math.exp(T_LOG_MEAN + T_LOG_STD * z)), 1), self.cfg.T_max))

    def forward(self, ids: Tensor, pad_mask: Tensor, sep_index: Tensor, *, T: int | None = None,
                generator: torch.Generator | None = None, return_states: bool = False,
                return_iters: bool | None = None, grad_iters: int = GRAD_ITERS,
                pos_offset: Tensor | None = None) -> ModelOutput:
        """T=None: sampled when training, ``T_max`` in eval. ``return_iters`` defaults to eval-only."""
        if T is None:
            T = self.sample_T(generator) if self.training else self.cfg.T_max
        if return_iters is None:
            return_iters = not self.training
        mask = self.attn_mask(pad_mask)
        e = self.embed(ids, pos_offset)
        h = torch.zeros_like(e)
        states, iters = [], []
        for t in range(1, T + 1):
            if t <= T - grad_iters:
                with torch.no_grad():
                    h = self.core_step(h + e, mask)
            else:
                h = self.core_step(h + e, mask)
            if return_states:
                states.append(h)
            if return_iters or t == T:
                iters.append(self.readout(h, sep_index))
        logits, pre, post = iters[-1]
        out = ModelOutput(logits, pre, post, states if return_states else None, T=T)
        if return_iters:
            out.iter_logits = torch.stack([x[0] for x in iters])
            out.iter_pre_norm = torch.stack([x[1] for x in iters])
            out.iter_post_norm = torch.stack([x[2] for x in iters])
        return out
