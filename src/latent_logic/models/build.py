"""Budget rows, parameter matching and model construction (design review 4.3; plan task 3).

A budget is ``sum(p.numel())`` over every parameter, learned positions included
(decision 2). The table's d and head counts are kept; ``match_params`` absorbs
the difference in the integer MLP hidden width and raises if no width lands
within +-2% of the target.
"""

from __future__ import annotations

from dataclasses import replace

from torch import nn

from .config import ModelConfig
from .fixed import FixedDepth
from .looped import Looped

BUDGETS = {"3K": 3_000, "12K": 12_000, "50K": 50_000, "107K": 107_000, "400K": 400_000, "1.5M": 1_500_000}

# design review 4.3: (d, heads, MLP mult, blocks). Looped core blocks = ``blocks``;
# arm 1 uses 1 layer at 3K-12K and ``FIXED_LAYERS`` at >= 50K (decision 7).
TABLE = {
    "3K": (16, 2, 2, 1),
    "12K": (32, 4, 3, 1),
    "50K": (64, 4, 4, 1),
    "107K": (64, 4, 4, 2),
    "400K": (128, 8, 4, 2),
    "1.5M": (256, 8, 4, 2),
}
FIXED_LAYERS = 4
TOL = 0.02

# (vocab_size, max_len) of the pilot corpora, measured on 2026-10-30 from the
# gate-argument corpora (task 6 cross-checks them against the real Vocab); compose_Z2
# re-measured after the Z2 minimal-pair change (longest input 142 tokens, was 143).
PILOT_CORPUS_DIMS = {"evaluate": (18, 66), "compose_R0": (22, 79), "compose_Z2": (22, 144)}  # Z2 was 145 before the re-pairing


def param_count_for(cfg: ModelConfig) -> int:
    """Analytic parameter count (equals ``count_params(build_model(cfg))``)."""
    d, m = cfg.d, cfg.mlp_hidden
    embed = (cfg.vocab_size + cfg.max_len) * d + 2 * d  # tok, pos, final LN
    block = 4 * d * d + 2 * d * m + 4 * d  # q k v o, fc1 fc2, two LNs
    return embed + cfg.n_blocks * block


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def param_breakdown(model: nn.Module) -> dict[str, int]:
    """Exact count per top-level module (for ``params.json``)."""
    out = {name: count_params(mod) for name, mod in model.named_children()}
    out["total"] = count_params(model)
    return out


def match_params(cfg: ModelConfig, target: int, tol: float = TOL) -> ModelConfig:
    """Return ``cfg`` with the integer MLP width whose count is nearest ``target``.

    Raises ValueError when even the best width is more than ``tol`` off.
    """
    base = param_count_for(replace(cfg, mlp_hidden=0))
    per_unit = 2 * cfg.d * cfg.n_blocks
    guess = round((target - base) / per_unit)
    best = None
    for m in range(max(1, guess - 2), max(1, guess + 2) + 1):
        c = replace(cfg, mlp_hidden=m)
        off = abs(param_count_for(c) - target) / target
        if best is None or off < best[0]:
            best = (off, c)
    off, c = best
    if off > tol:
        raise ValueError(
            f"cannot match {target} params within {tol:.0%}: d={cfg.d}, blocks={cfg.n_blocks}, "
            f"vocab={cfg.vocab_size}, max_len={cfg.max_len}; best mlp_hidden={c.mlp_hidden} "
            f"gives {param_count_for(c)} ({off:+.1%})"
        )
    return c


def fixed_d(target: int, n_heads: int, vocab_size: int, max_len: int, n_layers: int = FIXED_LAYERS) -> int:
    """Largest d (multiple of ``n_heads``) whose n_layers blocks at MLP mult 4 fit under ``target``."""
    best = None
    d = n_heads
    while True:
        c = ModelConfig("fixed", d, n_heads, 4 * d, vocab_size, max_len, n_layers=n_layers)
        if param_count_for(c) > target:
            break
        best = d
        d += n_heads
    if best is None:
        raise ValueError(f"no d fits {n_layers} layers under {target} params")
    return best


def budget_config(arm: str, budget: str, vocab_size: int, max_len: int, *, match: bool = True,
                  **overrides) -> ModelConfig:
    """Config for ``arm`` ("fixed" | "looped") at ``budget``, MLP width matched to the budget."""
    d, heads, mult, blocks = TABLE[budget]
    target = BUDGETS[budget]
    if arm == "fixed":
        layers = 1 if budget in ("3K", "12K") else FIXED_LAYERS
        if layers != 1:
            d = fixed_d(target, heads, vocab_size, max_len, layers)
        cfg = ModelConfig("fixed", d, heads, mult * d, vocab_size, max_len, n_layers=layers)
    elif arm == "looped":
        cfg = ModelConfig("looped", d, heads, mult * d, vocab_size, max_len, n_core_blocks=blocks)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    cfg = replace(cfg, **overrides) if overrides else cfg
    return match_params(cfg, target) if match else cfg


def build_model(cfg: ModelConfig) -> nn.Module:
    return FixedDepth(cfg) if cfg.arm == "fixed" else Looped(cfg)


def param_table(arms=("fixed", "looped"), budgets=BUDGETS, corpora=PILOT_CORPUS_DIMS) -> list[dict]:
    """One row per arm x budget x corpus; infeasible cells carry ``error`` instead of a count."""
    rows = []
    for arm in arms:
        for budget in budgets:
            for corpus, (v, p) in corpora.items():
                row = {"arm": arm, "budget": budget, "corpus": corpus, "target": BUDGETS[budget]}
                try:
                    cfg = budget_config(arm, budget, v, p)
                except ValueError as exc:
                    row["error"] = str(exc)
                else:
                    n = param_count_for(cfg)
                    row.update(actual=n, pct_off=100 * (n - row["target"]) / row["target"], d=cfg.d,
                               heads=cfg.n_heads, blocks=cfg.n_blocks, mlp_hidden=cfg.mlp_hidden)
                rows.append(row)
    return rows
