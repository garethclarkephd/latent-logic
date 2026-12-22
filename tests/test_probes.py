"""Tests for activation capture and the Walsh identity (plan task 8; EXP-1 sections 5(c), 7.7, 7.9)."""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")

from latent_logic.data.tasks import evaluate_records  # noqa: E402
from latent_logic.logic.walsh import character_index, walsh_transform  # noqa: E402
from latent_logic.models.build import PILOT_CORPUS_DIMS, budget_config, build_model  # noqa: E402
from latent_logic.probes.activations import capture_bytes, capture_residuals  # noqa: E402
from latent_logic.probes.walsh import (  # noqa: E402
    degree_profile,
    logit_spectrum,
    random_init_cosine_floor,
    spectrum_cosine,
    walsh_residuals,
)

ATOMS = ("p", "q", "r", "s", "t")
EVAL_V, EVAL_L = PILOT_CORPUS_DIMS["evaluate"]
ARMS = ("fixed", "looped")
SPECIALS = ("<pad>", "<bos>", "<sep>")


@pytest.fixture(scope="module")
def full_tables():
    """Depth <= 1 evaluate corpus with full truth tables (balance_cells=False): records by formula."""
    by_formula: dict[str, list[dict]] = {}
    for r in evaluate_records(max_depth=1, balance_cells=False, seed=0):
        by_formula.setdefault(r["meta"]["formula"], []).append(r)
    return by_formula


@pytest.fixture(scope="module")
def vocab(full_tables):
    toks = sorted({t for recs in full_tables.values() for r in recs for t in r["input"].split(" ")})
    index = {t: i for i, t in enumerate([*SPECIALS, *toks])}
    assert len(index) == EVAL_V  # the pilot corpus dims are for this vocabulary
    return index


def make_encode(index):
    def encode(record):
        ids = [index["<bos>"], *(index[t] for t in record["input"].split(" ")), index["<sep>"]]
        return ids, len(ids) - 1

    return encode


@pytest.fixture(scope="module")
def formulas(full_tables):
    names = sorted(full_tables)
    random.Random(0).shuffle(names)
    return names[:6]


def tiny_model(arm: str, seed: int = 0, budget: str = "50K"):
    torch.manual_seed(seed)
    cfg = budget_config(arm, budget, EVAL_V, EVAL_L)
    return build_model(cfg).eval()


def capture(model, formulas, vocab, **kw):
    kw.setdefault("device", "cpu")
    kw.setdefault("batch_size", 64)
    return capture_residuals(model, formulas, make_encode(vocab), (vocab["0"], vocab["1"]), **kw)


@pytest.mark.parametrize("arm", ARMS)
def test_capture_shape(arm, formulas, vocab):
    model = tiny_model(arm)
    cfg = model.cfg
    res = capture(model, formulas, vocab)
    stages = cfg.n_layers if arm == "fixed" else cfg.T_max
    F = len(formulas)
    assert res.H.shape == (F, 32, stages, EVAL_L, cfg.d)  # seq_len = the run's max_len, not 64
    assert res.H_post.shape == res.H.shape
    assert res.H.dtype == torch.float32
    assert res.logits.shape == (F, 32, stages)
    assert res.formulas == list(formulas)
    assert len(res.assignment_order) == 32
    for m, bits in enumerate(res.assignment_order):  # character_index bit order: bit i <-> atoms[i]
        assert len(bits) == 5
        assert sum(b << i for i, b in enumerate(bits)) == m
    assert res.assignment_order[character_index(frozenset({"q", "t"}), ATOMS)] == (0, 1, 0, 0, 1)
    assert not torch.isnan(res.H).any()
    # restricting positions or stages shrinks only those axes
    sep = capture(model, formulas, vocab, positions="sep", stages=[stages - 1])
    assert sep.H.shape == (F, 32, 1, 1, cfg.d)
    assert torch.allclose(sep.H[:, :, 0, 0], res.answer_states()[:, :, -1], atol=1e-5)


@pytest.mark.parametrize("arm", ARMS)
def test_capture_matches_model_forward_and_generator(arm, formulas, vocab, full_tables):
    """Inputs are the generator's own (full tables, bit order) and the final-stage logit is the model's."""
    model = tiny_model(arm)
    res = capture(model, formulas, vocab, positions="sep")
    enc = make_encode(vocab)
    for fi, name in enumerate(formulas):
        by_mask = {character_index(frozenset(a for a, b in zip(ATOMS, bits) if b), ATOMS): bits
                   for bits in res.assignment_order}
        assert len(full_tables[name]) == 32
        for r in full_tables[name]:  # generator record -> mask via its own input tokens
            vals = r["input"].split(" ")[-15:]
            bits = tuple(int(vals[3 * i + 2]) for i in range(5))
            m = sum(b << i for i, b in enumerate(bits))
            assert by_mask[m] == bits
            ids, sep = enc(r)
            with torch.no_grad():
                out = model(torch.tensor([ids]), torch.zeros(1, len(ids), dtype=torch.bool), torch.tensor([sep]))
            want = (out.logits[0, vocab["1"]] - out.logits[0, vocab["0"]]).item()
            assert res.logits[fi, m, -1].item() == pytest.approx(want, abs=1e-4)
            assert res.truth[fi, m].item() == (1.0 if r["target"] == "1" else -1.0)
    # the sequence the capture builds is the generator's: same tokens, so same encoded ids
    assert res.sep_index.shape == (len(formulas),)


@pytest.mark.parametrize("arm", ARMS)
def test_logit_identity(arm, formulas, vocab):
    """EXP-1 5(c): l^(S) = w . h^(S) on post-final-norm states, w = e_1 - e_0, to 1e-4."""
    model = tiny_model(arm)
    res = capture(model, formulas, vocab)
    w = (model.tok.weight[vocab["1"]] - model.tok.weight[vocab["0"]]).detach().double()
    post = res.answer_states(post=True).double()  # [F, 32, stages, d]
    lhat = logit_spectrum(res.logits.double())
    rhs = torch.einsum("fmsd,d->fms", walsh_residuals(post), w)
    assert (lhat - rhs).abs().max().item() < 1e-4
    # the identity is not vacuous: the spectra are not all ~0
    assert lhat.abs().max().item() > 1e-3
    # and the stored logits are the readout of the stored post-norm state
    assert torch.allclose(res.logits.double(), torch.einsum("fmsd,d->fms", post, w), atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("arm", ARMS)
def test_logit_identity_cuda(arm, formulas, vocab):
    model = tiny_model(arm)
    cpu = capture(model, formulas, vocab, positions="sep")
    gpu = capture(model.cuda(), formulas, vocab, positions="sep", device="cuda")
    w = (model.tok.weight[vocab["1"]] - model.tok.weight[vocab["0"]]).detach().cpu().double()
    post = gpu.answer_states(post=True).double()
    lhat = logit_spectrum(gpu.logits.double())
    rhs = torch.einsum("fmsd,d->fms", walsh_residuals(post), w)
    assert (lhat - rhs).abs().max().item() < 1e-4
    assert torch.allclose(cpu.logits, gpu.logits, atol=1e-3)


def test_walsh_matches_logic_walsh():
    g = torch.Generator().manual_seed(0)
    for _ in range(100):
        v = torch.randn(32, generator=g, dtype=torch.float64)
        want = torch.tensor(walsh_transform(v.tolist()), dtype=torch.float64)
        assert torch.allclose(walsh_residuals(v, dim=0), want, atol=1e-12)
    # batched along a middle axis, trailing dims untouched
    x = torch.randn(3, 32, 2, 4, 5, generator=g, dtype=torch.float64)
    y = walsh_residuals(x)
    for idx in [(0, 0, 0), (2, 1, 3)]:
        f, s, p = idx
        want = torch.tensor(walsh_transform(x[f, :, s, p, 0].tolist()), dtype=torch.float64)
        assert torch.allclose(y[f, :, s, p, 0], want, atol=1e-12)
    assert walsh_residuals(torch.ones(32, dtype=torch.float64), dim=0)[0] == 1.0  # constant: only S = {}


def test_spectrum_cosine_basics():
    g = torch.Generator().manual_seed(1)
    a = torch.randn(40, 32, 8, generator=g)
    mean, (lo, hi) = spectrum_cosine(a, a)
    assert mean == pytest.approx(1.0, abs=1e-6) and lo <= mean <= hi
    b = torch.zeros(40, 32, 8)
    b[:, 0] = 1.0  # all energy on the empty set
    c = torch.zeros(40, 32, 8)
    c[:, 5] = 1.0
    assert spectrum_cosine(b, c)[0] == pytest.approx(0.0, abs=1e-9)
    assert spectrum_cosine(b, c, exclude_empty=True)[0] == pytest.approx(0.0, abs=1e-9)
    lo_, hi_ = spectrum_cosine(a, torch.randn(40, 32, 8, generator=g))[1]
    assert lo_ < hi_


def test_random_init_cosine_floor(formulas, vocab):
    """H3 floor (EXP-1 7.9): 5 random-init models per arm at 50K on evaluate dims; the pilot report calls this."""
    out = random_init_cosine_floor(
        formulas, make_encode(vocab), (vocab["0"], vocab["1"]), vocab_size=EVAL_V, max_len=EVAL_L,
        budget="50K", n_models=5, device="cpu", batch_size=64, n_boot=200)
    assert set(out) == set(ARMS)
    for arm, r in out.items():
        assert r["n_models"] == 5 and len(r["pairwise"]) == 10
        for key in ("mean", "mean_excl_empty"):
            assert -1e-6 <= r[key] <= 1.0 + 1e-6
        lo, hi = r["ci"]
        assert lo <= r["mean"] <= hi
        lo, hi = r["ci_excl_empty"]
        assert lo <= r["mean_excl_empty"] <= hi
        assert r["budget"] == "50K" and r["stage"] == "final" and r["position"] == "answer"
        # controls: formula-mismatched pairing and the degree-profile metric are in [0, 1]; the profile sums to 1
        assert 0.0 <= r["mean_mismatched_excl_empty"] <= 1.0 + 1e-6 and 0.0 <= r["mean_degree_profile"] <= 1.0 + 1e-6
        assert len(r["degree_profile"]) == 6 and sum(r["degree_profile"]) == pytest.approx(1.0, abs=1e-6)
    print("H3 random-init floor:", {a: (round(r["mean"], 3), round(r["mean_excl_empty"], 3)) for a, r in out.items()})


def test_degree_profile_and_capture_bytes():
    c = torch.zeros(2, 32, 3)
    c[0, 0, 0] = 2.0  # S = {}: degree 0
    c[0, 0b00101, 1] = 1.0  # |S| = 2
    c[1, 0b11111, 2] = 3.0  # |S| = 5
    W = degree_profile(c, normalise=False)
    assert W.shape == (2, 6)
    assert W[0].tolist() == [4.0, 0, 1.0, 0, 0, 0] and W[1].tolist() == [0, 0, 0, 0, 0, 9.0]
    assert degree_profile(c, exclude_empty=True)[0].tolist() == [0, 0, 1.0, 0, 0, 0]
    assert degree_profile(c).sum(-1).tolist() == pytest.approx([1.0, 1.0])
    # EXP-1 5: 500 formulas, 16 iterations, 66 positions, d = 64, one tensor of float32
    assert capture_bytes(500, 16, 66, 64, tensors=1) == 500 * 32 * 16 * 66 * 64 * 4 == 4_325_376_000
