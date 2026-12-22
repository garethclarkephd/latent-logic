"""Pure binding primitives for the V3 (HRR) and V4 (TPR) heads (EXP-3 section 4).

All functions act on the last axis (the head width ``d_h``) and are batched
over any leading dimensions. No parameters; heads that own projections come
later with ``models/block.py``.

HRR binding is circular convolution with a *unitary* role, so circular
correlation with the same unitary role is its exact inverse. TPR binding is
the outer product; unbinding contracts the role axis with the unit query.
"""

from __future__ import annotations

import torch

_EPS = 1e-8


def unitary(r: torch.Tensor) -> torch.Tensor:
    """Project ``r`` onto vectors whose Fourier coefficients all have modulus 1.

    ``irfft(rfft(r) / |rfft(r)|)`` along the last axis: the phases of ``r``
    are kept and the magnitudes are set to 1. Real in, real out; idempotent;
    the result has unit L2 norm.
    """
    d = r.shape[-1]
    R = torch.fft.rfft(r, dim=-1)
    mag = R.abs()
    # A bin that is exactly zero (e.g. DC of a mean-centred role) has no phase; use +1.
    R = torch.where(mag > _EPS, R / mag.clamp_min(_EPS), torch.ones_like(R))
    return torch.fft.irfft(R, n=d, dim=-1)


def hrr_bind(r: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Circular convolution of the unitary role with the filler: ``F^-1(r̂ ⊙ F f)``."""
    d = r.shape[-1]
    R = torch.fft.rfft(unitary(r), dim=-1)
    return torch.fft.irfft(R * torch.fft.rfft(f, dim=-1), n=d, dim=-1)


def hrr_unbind(m: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Circular correlation of ``m`` with the unitary query: ``F^-1(û* ⊙ F m)``."""
    d = m.shape[-1]
    U = torch.fft.rfft(unitary(u), dim=-1)
    return torch.fft.irfft(U.conj() * torch.fft.rfft(m, dim=-1), n=d, dim=-1)


def tpr_bind(r: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Outer product ``r fᵀ``: shape ``[..., d_h, d_h]``."""
    return r.unsqueeze(-1) * f.unsqueeze(-2)


def tpr_unbind(M: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Contract the role axis of ``M`` with ``u / |u|``: ``Mᵀ u / ‖u‖``."""
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(_EPS)
    return torch.einsum("...ij,...i->...j", M, u)
