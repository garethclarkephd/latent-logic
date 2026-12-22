"""Model configuration for the Tier 1 arms (design review 4.3; plan task 3).

One flat dataclass. ``arm`` is ``"fixed"`` (arm 1, ``n_layers`` distinct blocks)
or ``"looped"`` (arm 2, ``n_core_blocks`` blocks applied ``T`` times). ``max_len``
is the length of the learned absolute position table and counts toward the
parameter budget (decision 2).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    arm: str  # "fixed" | "looped"
    d: int
    n_heads: int
    mlp_hidden: int
    vocab_size: int
    max_len: int
    n_layers: int = 0  # arm 1
    n_core_blocks: int = 0  # arm 2
    head_variant: str = "standard"
    causal: bool = False  # decision 4: no causal mask by default
    T_max: int = 16  # looped arms: evaluation iteration count

    def __post_init__(self) -> None:
        if self.arm not in ("fixed", "looped"):
            raise ValueError(f"unknown arm {self.arm!r}")
        if self.d % self.n_heads:
            raise ValueError(f"d={self.d} is not a multiple of n_heads={self.n_heads}")
        if self.n_blocks < 1:
            raise ValueError("a model needs at least one block (n_layers or n_core_blocks)")

    @property
    def n_blocks(self) -> int:
        """Distinct block parameter sets."""
        return self.n_layers if self.arm == "fixed" else self.n_core_blocks
