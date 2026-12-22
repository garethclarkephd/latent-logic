"""Arm 1: fixed-depth transformer with L distinct layers (design review 4.3)."""

from __future__ import annotations

from torch import Tensor, nn

from .block import Block, ModelOutput, SeqModel
from .config import ModelConfig


class FixedDepth(SeqModel):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.layers = nn.ModuleList(
            Block(cfg.d, cfg.n_heads, cfg.mlp_hidden, cfg.head_variant) for _ in range(cfg.n_layers)
        )

    def forward(self, ids: Tensor, pad_mask: Tensor, sep_index: Tensor,
                return_states: bool = False, pos_offset: Tensor | None = None) -> ModelOutput:
        mask = self.attn_mask(pad_mask)
        h = self.embed(ids, pos_offset)
        states = []
        for layer in self.layers:
            h = layer(h, mask)
            if return_states:
                states.append(h)
        logits, pre, post = self.readout(h, sep_index)
        return ModelOutput(logits, pre, post, states if return_states else None)
