"""Walsh analysis of captured residuals and logits (EXP-1 sections 5(a)-(c), (e), 7.9; plan task 8).

The transform runs over the assignment axis of ``probes.activations`` tensors, in the bitmask order of
``logic.walsh.character_index`` (coefficient index m = the set S with bit i <-> atoms[i]) and with the
same normalisation, f^(S) = 2^-n sum_x f(x) chi_S(x), so ``walsh_residuals(v, dim=0)`` equals
``logic.walsh.walsh_transform(v)`` on a length-2^n vector. Linearity gives the identity of 5(c):
for post-final-norm states, l^(S) = w . h^(S) with w = e_1 - e_0 (decision 3).
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch
from torch import Tensor

_EPS = 1e-12


def walsh_residuals(H: Tensor, dim: int = 1) -> Tensor:
    """Normalised Walsh-Hadamard transform of ``H`` along ``dim`` (length 2^n); output has the same shape.

    Default ``dim=1`` for ``[F, 2^n, stages, pos, d]`` residuals. Butterfly, O(n 2^n) per fibre.
    """
    dim = dim % H.ndim
    size = H.shape[dim]
    n = size.bit_length() - 1
    if size < 1 or size != 1 << n:
        raise ValueError(f"axis {dim} has length {size}, not a power of two")
    pre, post = H.shape[:dim], H.shape[dim + 1:]
    x = H
    for i in range(n):  # bit i of the index: (a, b) -> (a + b, a - b)
        y = x.reshape(*pre, size >> (i + 1), 2, 1 << i, *post)
        a, b = y.select(len(pre) + 1, 0), y.select(len(pre) + 1, 1)
        x = torch.stack((a + b, a - b), dim=len(pre) + 1)
    return x.reshape(H.shape) / size


def logit_spectrum(logits: Tensor, dim: int = 1) -> Tensor:
    """Walsh coefficients of the binary logit over the assignment axis: ``[F, 2^n, stages]`` -> same shape."""
    return walsh_residuals(logits, dim=dim)


def energy_spectrum(coeffs: Tensor, exclude_empty: bool = False) -> Tensor:
    """s(S) = ||h^(S)||^2 over trailing dims, ``[F, 2^n, ...]`` -> ``[F, 2^n]`` (unnormalised).

    ``exclude_empty`` zeroes S = {} (the assignment-independent part of the state).
    """
    s = coeffs.double().pow(2)
    s = s.reshape(s.shape[0], s.shape[1], -1).sum(-1)
    if exclude_empty:
        s = s.clone()
        s[:, 0] = 0.0
    return s


def degree_profile(coeffs: Tensor, exclude_empty: bool = False, normalise: bool = True) -> Tensor:
    """W^0..W^n per formula, ``[F, 2^n, ...]`` -> ``[F, n + 1]`` (EXP-1 5(e)'s coarser metric).

    ``normalise`` divides each row by its total energy (zero energy stays zero).
    """
    s = energy_spectrum(coeffs, exclude_empty)
    n = s.shape[1].bit_length() - 1
    deg = torch.tensor([bin(m).count("1") for m in range(s.shape[1])], device=s.device)
    W = torch.stack([s[:, deg == k].sum(-1) for k in range(n + 1)], dim=-1)
    return W / W.sum(-1, keepdim=True).clamp_min(_EPS) if normalise else W


def per_formula_cosine(coeffs_a: Tensor, coeffs_b: Tensor, exclude_empty: bool = False) -> Tensor:
    """cos(s_f^A, s_f^B) for every formula f (H3, EXP-1 section 2); ``[F]``. Zero energy gives 0.

    The cosine of the *normalised* spectra equals the cosine of the raw energies, so no explicit
    normalisation is needed.
    """
    a = energy_spectrum(coeffs_a, exclude_empty)
    b = energy_spectrum(coeffs_b, exclude_empty)
    dot = (a * b).sum(-1)
    return dot / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(_EPS)


def bootstrap_mean_ci(values: Tensor, n_boot: int = 1000, alpha: float = 0.05,
                      seed: int = 0) -> tuple[float, tuple[float, float]]:
    """Mean over the last axis (formulas) of ``values`` ``[..., F]`` (further leading axes, e.g. model
    pairs, are averaged), with a percentile bootstrap CI that resamples formulas."""
    v = values.double().reshape(-1, values.shape[-1])
    F_ = v.shape[1]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, F_, (n_boot, F_), generator=g)
    boots = v[:, idx].mean(-1).mean(0)  # [n_boot]: resample formulas, average over pairs and formulas
    lo, hi = torch.quantile(boots, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.double))
    return float(v.mean()), (float(lo), float(hi))


def spectrum_cosine(spec_a: Tensor, spec_b: Tensor, *, exclude_empty: bool = False, n_boot: int = 1000,
                    alpha: float = 0.05, seed: int = 0) -> tuple[float, tuple[float, float]]:
    """H3: mean over formulas of cos(s_f^A, s_f^B) with a bootstrap CI over formulas.

    ``spec_*`` are Walsh coefficients ``[F, 2^n, ...]`` of the answer-position residual (trailing dims,
    e.g. d, are reduced by energy) or plain ``[F, 2^n]`` spectra. Formulas must line up across the two.
    """
    cos = per_formula_cosine(spec_a, spec_b, exclude_empty)
    return bootstrap_mean_ci(cos, n_boot, alpha, seed)


def random_init_cosine_floor(formulas: Sequence, encode_fn: Callable, answer_ids: tuple[int, int], *,
                             vocab_size: int, max_len: int, budget: str = "50K", n_models: int = 5,
                             arms: Sequence[str] = ("fixed", "looped"), seed: int = 0,
                             atoms: Sequence[str] | None = None, device: str | None = None,
                             batch_size: int = 512, n_boot: int = 1000, pad_id: int = 0) -> dict:
    """The H3 floor (EXP-1 7.9): cross-model cosine between untrained models of the same arm and budget.

    For each arm, ``n_models`` random-init models (seeds ``seed .. seed + n_models - 1``) are captured on
    ``formulas`` x 32 assignments, the final-stage pre-norm residual at ``<sep>`` is Walsh-transformed,
    and cos(s_f^A, s_f^B) is averaged over formulas and over all model pairs, with a bootstrap CI over
    formulas. Two readings are returned: as specified (S = {} included) and ``*_excl_empty``; the empty
    set carries the assignment-independent part of the state, so it can lift the floor on its own.

    Finding (50K, evaluate dims, 200 depth <= 2 formulas): the floor is 1.000 as specified and ~0.96 with
    S = {} excluded, because an untrained network reads the five value tokens almost additively, so its
    spectrum is ~99% on S = {} and, beyond that, near-uniform on the five singletons whatever the formula
    or seed. ``mean_mismatched_excl_empty`` pairs formula f of model A with formula f+1 of model B
    (cyclic shift): a floor that survives this carries no formula-specific information, and a trained
    model's cosine is only informative against it. ``mean_degree_profile`` is the cosine of the degree
    profiles W^0..W^n (EXP-1 5(e)), S = {} excluded; ``degree_profile`` the mean profile (S = {} included).
    """
    from ..models.build import budget_config, build_model
    from .activations import capture_residuals

    kw = {} if atoms is None else {"atoms": tuple(atoms)}
    out: dict[str, dict] = {}
    for arm in arms:
        coeffs = []
        for k in range(n_models):
            torch.manual_seed(seed + k)
            model = build_model(budget_config(arm, budget, vocab_size, max_len)).eval()
            res = capture_residuals(model, formulas, encode_fn, answer_ids, positions="sep",
                                    stages=[-1 % (model.cfg.n_layers if arm == "fixed" else model.cfg.T_max)],
                                    post_norm=False, device=device, batch_size=batch_size, pad_id=pad_id, **kw)
            coeffs.append(walsh_residuals(res.H[:, :, -1, 0]))  # [F, 2^n, d]
        pairs = [(i, j) for i in range(n_models) for j in range(i + 1, n_models)]
        row: dict = {"arm": arm, "budget": budget, "n_models": n_models, "n_formulas": len(formulas),
                     "stage": "final", "position": "answer", "pairwise": {}}
        for tag, excl in (("", False), ("_excl_empty", True)):
            cos = torch.stack([per_formula_cosine(coeffs[i], coeffs[j], excl) for i, j in pairs])  # [pairs, F]
            mean, ci = bootstrap_mean_ci(cos, n_boot=n_boot, seed=seed)
            row["mean" + tag], row["ci" + tag] = mean, ci
            if not excl:
                row["pairwise"] = cos.mean(-1).tolist()
        if len(formulas) > 1:  # control: the same pair of models on different formulas
            shift = torch.roll(torch.arange(len(formulas)), 1)
            row["mean_mismatched_excl_empty"] = float(torch.stack(
                [per_formula_cosine(coeffs[i], coeffs[j][shift], True) for i, j in pairs]).mean())
        prof = [degree_profile(c, exclude_empty=True) for c in coeffs]
        pc = torch.stack([(prof[i] * prof[j]).sum(-1) / (prof[i].norm(dim=-1) * prof[j].norm(dim=-1)).clamp_min(_EPS)
                          for i, j in pairs])
        row["mean_degree_profile"] = float(pc.mean())
        row["degree_profile"] = degree_profile(torch.cat(coeffs)).mean(0).tolist()
        out[arm] = row
    return out
