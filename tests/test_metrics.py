import math
import random

from latent_logic.eval.metrics import (
    accuracy_by,
    critical_k,
    exit_rate,
    iteration_fit,
    spearman,
    wilson,
)


def test_wilson_known_values():
    lo, hi = wilson(8, 10)  # published Wilson 95% interval for 8/10: 0.490 - 0.943
    assert abs(lo - 0.490) < 0.001 and abs(hi - 0.943) < 0.001
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.278) < 0.001
    lo, hi = wilson(10, 10)
    assert hi == 1.0 and abs(lo - 0.722) < 0.001
    lo, hi = wilson(0, 0)  # documented convention: no data, no interval
    assert math.isnan(lo) and math.isnan(hi)


def test_accuracy_by_strata_and_callable():
    recs = [{"target": "a", "meta": {"k": 1}}, {"target": "b", "meta": {"k": 1}},
            {"target": "a", "meta": {"k": 2}}, {"target": "a", "meta": {"k": 2}}]
    preds = ["a", "a", "a", "a"]
    out = accuracy_by(recs, preds, "k")
    assert out[1]["n"] == 2 and out[1]["k"] == 1 and out[1]["acc"] == 0.5
    assert out[2]["acc"] == 1.0
    out = accuracy_by(recs, preds, lambda r: r["meta"]["k"] > 1, strata=[False, True, "x"])
    assert out[False]["n"] == 2 and out[True]["n"] == 2
    assert out["x"]["n"] == 0 and math.isnan(out["x"]["acc"]) and math.isnan(out["x"]["lo"])
    assert accuracy_by([], [], "k") == {}


def test_iteration_fit_recovers_slope():
    rng = random.Random(1)
    depth = [rng.randint(1, 8) for _ in range(400)]
    iters = [d + rng.gauss(0, 0.5) for d in depth]
    fit = iteration_fit(iters, depth, n_boot=200, seed=0)
    assert abs(fit["slope"] - 1.0) < 0.1
    assert fit["slope_lo"] <= fit["slope"] <= fit["slope_hi"]
    assert fit["slope_hi"] - fit["slope_lo"] < 0.2
    assert fit["rho"] > 0.9 and fit["n"] == 400
    assert iteration_fit(iters, depth, n_boot=200, seed=0) == fit  # deterministic


def test_iteration_fit_drops_none_depths():
    fit = iteration_fit([1.0, 2.0, 3.0, 9.0], [1, 2, 3, None], n_boot=50)
    assert fit["n"] == 3 and abs(fit["slope"] - 1.0) < 1e-9


def test_spearman_of_constant_is_nan_not_error():
    assert math.isnan(spearman([3, 3, 3, 3], [1, 2, 3, 4]))
    assert math.isnan(spearman([1, 2, 3, 4], [5, 5, 5, 5]))
    assert math.isnan(spearman([], []))
    fit = iteration_fit([2, 2, 2], [1, 2, 3], n_boot=20)
    assert math.isnan(fit["rho"]) and fit["slope"] == 0.0
    fit = iteration_fit([1, 2, 3], [4, 4, 4], n_boot=20)
    assert math.isnan(fit["rho"]) and math.isnan(fit["slope"])
    fit = iteration_fit([], [], n_boot=20)
    assert fit["n"] == 0 and math.isnan(fit["slope"])


def test_spearman_ties_and_monotone():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-12
    assert abs(spearman([1, 1, 2, 2], [1, 2, 3, 4]) - 0.894427) < 1e-5


def test_critical_k_on_step_curve():
    # perfect to k = 4, chance after: Wilson lower bound at 200/200 is 0.981, at 100/200 is 0.43
    acc = {k: (200, 200) if k <= 4 else (100, 200) for k in range(1, 9)}
    out = critical_k(acc, threshold=0.9)
    assert out["k_star"] == 4 and out["k_run"] == 4
    # a logistic is linear in logit space, so across a step it crosses 0.9 well before 4.5; the
    # value (3.63) was checked against a grid-search MLE, it is not a weighting or solver artefact
    assert 3.5 < out["k_interp"] < 3.75
    assert math.isnan(out["k_star_lo"])  # no per-seed results, no CI
    flat = critical_k({k: (200, 200) for k in range(1, 9)})
    assert flat["k_star"] == 8 and flat["k_interp"] == math.inf
    none = critical_k({k: (10, 20) for k in range(1, 5)})
    assert none["k_star"] is None and math.isnan(none["k_run"])


def test_critical_k_interp_recovers_a_true_logistic():
    n = 400  # counts are n-weighted: a true logistic with slope 0.8, centre 5 crosses 0.9 at 2.25
    acc = {k: (round(n / (1 + math.exp(0.8 * (k - 5)))), n) for k in range(1, 9)}
    assert abs(critical_k(acc)["k_interp"] - (5 - math.log(9) / 0.8)) < 0.1


def test_critical_k_interp_nan_outside_measured_range():
    assert math.isnan(critical_k({1: (201, 400), 2: (199, 400), 3: (200, 400)})["k_interp"])
    assert math.isnan(critical_k({1: (300, 400), 2: (200, 400), 3: (200, 400)})["k_interp"])


def test_critical_k_non_monotone_literal_vs_run():
    acc = {1: (200, 200), 2: (100, 200), 3: (200, 200)}
    out = critical_k(acc)
    assert out["k_star"] == 3 and out["k_run"] == 1


def test_critical_k_bootstrap_over_seeds():
    seeds = []
    for s in range(5):
        cut = 4 if s < 4 else 5  # four seeds break after k=4, one after k=5
        seeds.append({k: (200, 200) if k <= cut else (100, 200) for k in range(1, 9)})
    out = critical_k(None, per_seed=seeds, n_boot=200, seed=0)
    assert out["k_star_lo"] <= out["k_star"] <= out["k_star_hi"] + 1
    assert 4 <= out["k_star_lo"] and out["k_star_hi"] <= 5
    assert critical_k(None, per_seed=seeds, n_boot=200, seed=0) == out


def test_exit_rate():
    out = exit_rate([2, 3, 16, 5, 16], 16)
    assert out["n"] == 5 and out["n_early"] == 3 and out["rate"] == 0.6
    assert abs(out["mean_iter"] - 8.4) < 1e-12
    assert out["lo"] < 0.6 < out["hi"]
    empty = exit_rate([], 16)
    assert empty["n"] == 0 and math.isnan(empty["rate"])
