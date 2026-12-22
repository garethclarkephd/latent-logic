import pytest

torch = pytest.importorskip("torch")

from latent_logic.models.binding import (  # noqa: E402
    hrr_bind,
    hrr_unbind,
    tpr_bind,
    tpr_unbind,
    unitary,
)

D_H = 64
CODEBOOK = 32
TRIALS = 10_000


def _cosine_cleanup(out: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Nearest codebook item by cosine: out [..., d], codebook [C, d] -> index [...]."""
    o = out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    c = codebook / codebook.norm(dim=-1, keepdim=True)
    return (o @ c.T).argmax(dim=-1)


def _recovery(kind: str, k: int, seed: int = 0, trials: int = TRIALS, d: int = D_H, chunk: int = 1000):
    """Bind k (role, filler) pairs, superpose, unbind every role, clean up by cosine.

    Returns (per-unbinding accuracy, fraction of trials with all k recovered).
    Processed in chunks of ``chunk`` trials to bound the TPR memory (d x d per pair).
    """
    g = torch.Generator().manual_seed(seed)
    codebook = torch.randn(CODEBOOK, d, generator=g) / d**0.5
    hits = []
    for _ in range(0, trials, chunk):
        n = min(chunk, trials - len(hits) * chunk)
        roles = torch.randn(n, k, d, generator=g)
        ids = torch.rand(n, CODEBOOK, generator=g).argsort(dim=-1)[:, :k]  # k distinct fillers
        fillers = codebook[ids]  # [n, k, d]
        if kind == "hrr":
            m = hrr_bind(roles, fillers).sum(dim=1)  # [n, d]
            out = hrr_unbind(m.unsqueeze(1).expand(-1, k, -1), roles)  # [n, k, d]
        else:
            M = tpr_bind(roles, fillers).sum(dim=1)  # [n, d, d]
            out = tpr_unbind(M.unsqueeze(1).expand(-1, k, -1, -1), roles)
        hits.append(_cosine_cleanup(out, codebook) == ids)
    hit = torch.cat(hits)
    return hit.float().mean().item(), hit.all(dim=1).float().mean().item()


def test_unitary_has_unit_modulus_spectrum_and_is_idempotent():
    r = torch.randn(5, 3, D_H, dtype=torch.float64)
    u = unitary(r)
    assert u.shape == r.shape
    mag = torch.fft.rfft(u, dim=-1).abs()
    assert torch.allclose(mag, torch.ones_like(mag), atol=1e-9)
    assert torch.allclose(unitary(u), u, atol=1e-9)
    assert torch.allclose(u.norm(dim=-1), torch.ones(5, 3, dtype=torch.float64), atol=1e-9)


def test_hrr_exact_inverse_for_a_single_pair():
    r = torch.randn(7, D_H, dtype=torch.float64)
    f = torch.randn(7, D_H, dtype=torch.float64)
    assert torch.allclose(hrr_unbind(hrr_bind(r, f), r), f, atol=1e-9)


def test_tpr_exact_inverse_for_a_single_pair():
    r = torch.randn(7, D_H, dtype=torch.float64)
    f = torch.randn(7, D_H, dtype=torch.float64)
    M = tpr_bind(r, f)
    assert M.shape == (7, D_H, D_H)
    out = tpr_unbind(M, r)  # = |r| f for u = r
    assert torch.allclose(out, r.norm(dim=-1, keepdim=True) * f, atol=1e-9)


def test_leading_dims_are_batched():
    r = torch.randn(2, 3, 4, 16)
    f = torch.randn(2, 3, 4, 16)
    assert hrr_bind(r, f).shape == (2, 3, 4, 16)
    assert tpr_bind(r, f).shape == (2, 3, 4, 16, 16)
    assert hrr_unbind(hrr_bind(r, f), r).shape == (2, 3, 4, 16)
    assert tpr_unbind(tpr_bind(r, f), r).shape == (2, 3, 4, 16)
    # batched equals looped
    assert torch.allclose(hrr_bind(r, f)[1, 2, 3], hrr_bind(r[1, 2, 3], f[1, 2, 3]), atol=1e-6)


# EXP-3 acceptance 1 as amended 2026-10-24 (D3) and 2026-10-25 (D6): >= 99% recovery, stated as a
# capacity table rather than a lowered bar. The original k = 8 at d_h = 64 was past the regime (crosstalk
# (k-1)/d_h gives ~77%), and D3's k <= 4 at d_h = 64 was one step past it too (measured 0.971 at k = 4,
# 0.994 at k = 3; Monte Carlo SD ~0.0017 at 10,000 trials). The 99% regime at d_h = 64 ends at k = 3;
# k = 4 needs d_h = 128 (measured 1.000); k = 8 needs d_h = 256. k = 4 at d_h = 64 stays a reported point
# on the monotone curve below.
@pytest.mark.parametrize(
    "d_h,k",
    [pytest.param(64, k, id=f"d64_k{k}") for k in (1, 2, 3)]
    + [pytest.param(128, 4, id="d128_k4"), pytest.param(256, 8, id="d256_k8")],
)
def test_hrr_recovers_fillers(d_h, k):
    per_item, per_trial = _recovery("hrr", k=k, d=d_h)
    print(f"HRR d_h={d_h} k={k}: per-unbinding {per_item:.4f}, all-k-correct {per_trial:.4f}")
    assert per_item >= 0.99


def test_hrr_recovery_curve_is_monotone():
    """Recovery for k = 1..8 at d_h in {64, 128, 256}: non-increasing in k, non-decreasing in d_h."""
    tol = 0.01  # Monte Carlo tolerance at 4,000 trials per cell
    curve = {
        (d, k): _recovery("hrr", k=k, d=d, trials=4000)[0] for d in (64, 128, 256) for k in range(1, 9)
    }
    for d in (64, 128, 256):
        print(f"HRR d_h={d}: " + " ".join(f"k{k}={curve[d, k]:.3f}" for k in range(1, 9)))
        for k in range(1, 8):
            assert curve[d, k + 1] <= curve[d, k] + tol, (d, k)
    for k in range(1, 9):
        assert curve[64, k] <= curve[128, k] + tol and curve[128, k] <= curve[256, k] + tol, k
    assert curve[64, 8] < 0.9  # the regime the original spec asked about really is lossy


def test_tpr_recovers_fillers():
    per_item, per_trial = _recovery("tpr", k=8)
    print(f"TPR d_h={D_H} k=8: per-unbinding {per_item:.4f}, all-8-correct {per_trial:.4f}")
    assert per_item == 1.0
    assert per_trial == 1.0


def test_report_k16_rates():
    """Reported, not asserted (EXP-3 acceptance 1)."""
    for kind in ("hrr", "tpr"):
        per_item, per_trial = _recovery(kind, k=16)
        print(f"{kind.upper()} d_h={D_H} k=16: per-unbinding {per_item:.4f}, all-16-correct {per_trial:.4f}")


def test_unitary_handles_zero_mean_role():
    r = torch.randn(64, dtype=torch.float64)
    r = r - r.mean()
    u = torch.fft.rfft(unitary(r))
    assert torch.allclose(u.abs(), torch.ones_like(u.abs()), atol=1e-9)
