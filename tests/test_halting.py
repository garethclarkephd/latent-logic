"""Convergence exit (Tier 1 plan task 4; decision 6): per-item KL early exit and tau tuning."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from latent_logic.models.halting import DEFAULT_GRID, kl_exit, tune_tau  # noqa: E402


def _binary(rows: list[list[float]]) -> "torch.Tensor":
    """rows[n][t] = P(class 1) of item n at iteration t+1 -> [T, N, 2]."""
    p1 = torch.tensor(rows, dtype=torch.float64).T  # [T, N]
    return torch.stack([1 - p1, p1], dim=-1)


def _kl(p: float, q: float) -> float:
    import math

    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def test_exits_at_first_small_kl():
    # Item 0: big jump at t=2, then tiny drift -> exits at t=3 (first KL < tau).
    # Item 1: already stable at t=2 -> exits at t=2 (t=1 has no predecessor).
    # Item 2: stable from t=2 on but the first move is large: exits at t=4.
    probs = _binary(
        [
            [0.5, 0.9, 0.9005, 0.9],
            [0.8, 0.8, 0.8, 0.8],
            [0.2, 0.6, 0.9, 0.9],
        ]
    )
    assert _kl(0.9005, 0.9) < 1e-3 < _kl(0.9, 0.5)
    exit_iter, final, converged = kl_exit(probs, tau=1e-3)
    assert exit_iter.tolist() == [3, 2, 4]
    assert converged.tolist() == [True, True, True]
    # final_probs is the distribution at the exit iteration.
    assert torch.allclose(final[0], probs[2, 0])
    assert torch.allclose(final[1], probs[1, 1])
    assert torch.allclose(final[2], probs[3, 2])
    assert exit_iter.shape == (3,) and final.shape == (3, 2)


def test_never_converging_item_hits_t_max():
    probs = _binary(
        [
            [0.1, 0.9, 0.1, 0.9, 0.1],  # oscillates: never below tau
            [0.7, 0.7, 0.7, 0.7, 0.7],  # converges at t=2
        ]
    )
    exit_iter, final, converged = kl_exit(probs, tau=1e-2)
    T = probs.shape[0]
    assert exit_iter.tolist() == [T, 2]
    assert converged.tolist() == [False, True]
    assert torch.allclose(final[0], probs[T - 1, 0])
    # Zero-probability entries must not produce nan/inf.
    sharp = torch.zeros(3, 1, 2, dtype=torch.float64)
    sharp[0, 0] = torch.tensor([1.0, 0.0])
    sharp[1, 0] = torch.tensor([0.0, 1.0])
    sharp[2, 0] = torch.tensor([0.0, 1.0])
    exit_iter, final, converged = kl_exit(sharp, tau=1e-4)
    assert torch.isfinite(final).all()
    assert exit_iter.tolist() == [3] and converged.tolist() == [True]


def test_single_iteration_edge_case():
    probs = _binary([[0.3], [0.6]])  # T = 1
    exit_iter, final, converged = kl_exit(probs, tau=1e-2)
    assert exit_iter.tolist() == [1, 1]
    assert converged.tolist() == [False, False]
    assert torch.allclose(final, probs[0])


def test_tune_tau_picks_largest_within_tolerance():
    # Nine easy items (stable, correct). One creeping item whose label-1 mass
    # only wins at T_max: KL(p2||p1) and KL(p3||p2) are ~8e-4, so any
    # tau >= 1e-3 exits early on the wrong class, tau <= 3e-4 does not.
    creep = [0.45, 0.47, 0.49, 0.9, 0.95]
    assert 3e-4 < _kl(0.47, 0.45) < 1e-3 and 3e-4 < _kl(0.49, 0.47) < 1e-3
    easy = [0.9] * 5
    probs = _binary([easy] * 9 + [creep])
    labels = torch.ones(10, dtype=torch.long)

    tau, table = tune_tau(probs, labels)
    assert tau == 3e-4
    by_tau = {row["tau"]: row for row in table}
    assert set(by_tau) == set(DEFAULT_GRID)
    assert by_tau[3e-4]["accuracy"] == 1.0
    assert by_tau[1e-3]["accuracy"] == pytest.approx(0.9)
    # 9 easy items exit at t=2 < T_max; the creeper only does at tau >= 1e-3.
    assert by_tau[3e-4]["exit_rate"] == pytest.approx(0.9)
    assert by_tau[1e-3]["exit_rate"] == pytest.approx(1.0)
    assert by_tau[3e-4]["mean_exit_iter"] == pytest.approx((9 * 2 + 5) / 10)

    # A tolerance wide enough to forgive the one error picks the top of the grid.
    tau_wide, _ = tune_tau(probs, labels, tol=0.11)
    assert tau_wide == DEFAULT_GRID[-1]


def test_tune_tau_no_tau_within_tolerance_falls_back_to_smallest():
    # The only item is wrong at every early exit and right at T_max; even the
    # smallest tau exits early here, so nothing qualifies.
    probs = _binary([[0.45, 0.4501, 0.4501, 0.9, 0.95]])
    labels = torch.ones(1, dtype=torch.long)
    tau, table = tune_tau(probs, labels)
    assert tau == 1e-4
    assert all(not row["within_tol"] for row in table)


def test_grid_extends_above_1e_2():
    """Every pilot run picked 1e-2, the old grid's top (Tier 1 observations O11), so the grid goes higher."""
    from latent_logic.models.halting import DEFAULT_GRID
    assert list(DEFAULT_GRID) == sorted(DEFAULT_GRID) and DEFAULT_GRID[-3:] == (1e-2, 3e-2, 1e-1)
