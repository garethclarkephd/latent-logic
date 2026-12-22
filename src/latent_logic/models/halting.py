"""Convergence exit for the looped arm (Tier 1 plan decision 6, task 4).

Per item, exit at the first iteration t >= 2 with KL(p_t || p_{t-1}) < tau over
the answer distribution; an item that never meets tau exits at T_max (the last
iteration given). There is no halting head and nothing here reads ``min_steps``
or any other depth metadata: halting is never supervised by it.

Iteration t = 1..T is row t-1 of ``probs_by_iter`` ([T, N, C]).
"""

from __future__ import annotations

from typing import Sequence

import torch

DEFAULT_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)  # top two added after the Tier 1 pilot, where every run picked 1e-2
_EPS = 1e-12


def answer_probs(logits: torch.Tensor, answer_ids: torch.Tensor) -> torch.Tensor:
    """Softmax over the answer tokens only ([..., V] -> [..., C]); the input ``kl_exit`` and
    ``tune_tau`` expect. A full-vocabulary softmax sliced to the answer columns would not sum to 1."""
    return logits[..., answer_ids].float().softmax(-1)


def _step_kl(probs_by_iter: torch.Tensor) -> torch.Tensor:
    """KL(p_t || p_{t-1}) for t = 2..T: [T-1, N]. Logs are clamped (no log 0)."""
    p = probs_by_iter
    logp = p.clamp_min(_EPS).log()
    return (p[1:] * (logp[1:] - logp[:-1])).sum(-1)


def kl_exit(
    probs_by_iter: torch.Tensor, tau: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(exit_iter, final_probs, converged)``.

    ``exit_iter`` [N] is 1-based (in 2..T when the item converged, T otherwise;
    T = 1 gives all ones). ``final_probs`` [N, C] is each item's distribution at
    its exit iteration. ``converged`` [N] bool is True where tau was met, so an
    item that exits at T_max because it never converged can be told apart from
    one that converged exactly at t = T.
    """
    T, N, _ = probs_by_iter.shape
    if T < 2:
        converged = torch.zeros(N, dtype=torch.bool, device=probs_by_iter.device)
        exit_iter = torch.full((N,), T, dtype=torch.long, device=probs_by_iter.device)
    else:
        below = _step_kl(probs_by_iter) < tau  # [T-1, N]; row j is t = j + 2
        converged = below.any(dim=0)
        first = below.to(torch.uint8).argmax(dim=0) + 2  # first True (0 if none)
        exit_iter = torch.where(converged, first, torch.full_like(first, T))
    final = probs_by_iter[exit_iter - 1, torch.arange(N, device=probs_by_iter.device)]
    return exit_iter, final, converged


def tune_tau(
    probs_by_iter: torch.Tensor,
    labels: torch.Tensor,
    grid: Sequence[float] = DEFAULT_GRID,
    tol: float = 0.005,
) -> tuple[float, list[dict]]:
    """Largest tau in ``grid`` whose exit accuracy is within ``tol`` (absolute)
    of the accuracy at T_max (last iteration).

    ``labels`` [N] are answer-class indices (columns of ``probs_by_iter``).
    Returns ``(tau, table)``; ``table`` has one row per grid value with keys
    ``tau, accuracy, mean_exit_iter, exit_rate`` (fraction exiting before T_max),
    ``converged_rate`` and ``within_tol``. If no grid value qualifies, the
    smallest one is returned (the most conservative) and every ``within_tol``
    is False, so the caller can see it and record it rather than trust it.
    """
    T = probs_by_iter.shape[0]
    acc_tmax = (probs_by_iter[-1].argmax(-1) == labels).float().mean().item()
    table = []
    for tau in grid:
        exit_iter, final, converged = kl_exit(probs_by_iter, tau)
        acc = (final.argmax(-1) == labels).float().mean().item()
        table.append(
            {
                "tau": tau,
                "accuracy": acc,
                "mean_exit_iter": exit_iter.float().mean().item(),
                "exit_rate": (exit_iter < T).float().mean().item(),
                "converged_rate": converged.float().mean().item(),
                "within_tol": acc >= acc_tmax - tol - 1e-12,
            }
        )
    ok = [row["tau"] for row in table if row["within_tol"]]
    return (max(ok) if ok else min(grid)), table
