"""Tests for the Tier 1 block, arms and parameter matching (plan task 3)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from latent_logic.models.block import HEAD_VARIANTS  # noqa: E402
from latent_logic.models.build import (  # noqa: E402
    BUDGETS,
    PILOT_CORPUS_DIMS,
    budget_config,
    build_model,
    count_params,
    match_params,
    param_count_for,
)
from latent_logic.models.config import ModelConfig  # noqa: E402
from latent_logic.models.fixed import FixedDepth  # noqa: E402
from latent_logic.models.halting import answer_probs  # noqa: E402
from latent_logic.models.looped import Looped  # noqa: E402

# (vocab_size, max_len) measured on 2026-10-30 from the gate-argument corpora;
# task 6 cross-checks these against the real Vocab.
EVALUATE = (18, 66)
COMPOSE_R0 = (22, 79)
COMPOSE_Z2 = (22, 144)  # 142 input tokens since the 2026-10-30 Z2 re-pairing (was 143)

DIMS = {"evaluate": EVALUATE, "compose_R0": COMPOSE_R0, "compose_Z2": COMPOSE_Z2}
ARMS = ("fixed", "looped")

# The 3K budget cannot hold the Z2 position table: 144 * 16 = 2304 parameters in
# positions plus 352 in embeddings leave nothing for even one block at d = 16.
_3K_Z2 = pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="3K budget infeasible with a 144-position table at d = 16 (>= 3.7K params before the MLP)",
)


def test_pilot_dims_constants_match():
    assert PILOT_CORPUS_DIMS == DIMS


def _cases():
    for arm in ARMS:
        for budget in BUDGETS:
            for corpus in DIMS:
                marks = [_3K_Z2] if (budget == "3K" and corpus == "compose_Z2") else []
                yield pytest.param(arm, budget, corpus, marks=marks, id=f"{arm}-{budget}-{corpus}")


@pytest.mark.parametrize("arm,budget,corpus", list(_cases()))
def test_param_counts_within_2pct(arm, budget, corpus):
    vocab, max_len = DIMS[corpus]
    cfg = budget_config(arm, budget, vocab, max_len)
    model = build_model(cfg)
    n = count_params(model)
    target = BUDGETS[budget]
    assert abs(n - target) / target <= 0.02, (n, target)
    assert n == param_count_for(cfg)
    if arm == "fixed":
        assert cfg.n_layers == (1 if budget in ("3K", "12K") else 4)
    else:
        assert cfg.n_core_blocks == (1 if budget in ("3K", "12K", "50K") else 2)


def test_match_params_raises_when_impossible():
    cfg = budget_config("looped", "12K", 22, 144)
    with pytest.raises(ValueError):
        match_params(cfg, 3000)


def test_counts_include_positions():
    cfg = budget_config("looped", "50K", 18, 66)
    model = build_model(cfg)
    names = dict(model.named_parameters())
    assert "pos.weight" in names and names["pos.weight"].shape == (66, cfg.d)
    assert count_params(model) == sum(p.numel() for p in model.parameters())
    longer = ModelConfig(**{**cfg.__dict__, "max_len": 76})
    assert count_params(build_model(longer)) - count_params(model) == 10 * cfg.d


def test_unbuilt_head_variants_raise():
    assert "standard" in HEAD_VARIANTS
    for name in ("extra", "safer", "hrr", "tpr", "diff"):
        assert name in HEAD_VARIANTS
        cfg = ModelConfig(arm="fixed", d=16, n_heads=2, mlp_hidden=32, n_layers=1,
                          vocab_size=18, max_len=20, head_variant=name)
        with pytest.raises(NotImplementedError):
            build_model(cfg)


def _small(arm, **kw):
    base = dict(arm=arm, d=16, n_heads=2, mlp_hidden=24, vocab_size=18, max_len=20)
    if arm == "fixed":
        base["n_layers"] = 2
    else:
        base["n_core_blocks"] = 2
    base.update(kw)
    return ModelConfig(**base)


def _batch(B=3, L=12, V=18, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, V, (B, L), generator=g)
    sep = torch.tensor([L - 1, L - 3, L - 5][:B])
    pad = torch.arange(L)[None, :] > sep[:, None]
    ids = ids.masked_fill(pad, 0)
    return ids, pad, sep


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("causal", [False, True])
def test_padding_does_not_change_answer(arm, causal):
    torch.manual_seed(0)
    model = build_model(_small(arm, causal=causal)).eval()
    ids, pad, sep = _batch()
    with torch.no_grad():
        out = model(ids, pad, sep)
        for i in range(ids.shape[0]):
            n = int(sep[i]) + 1
            solo = model(ids[i : i + 1, :n], pad[i : i + 1, :n], sep[i : i + 1])
            assert torch.allclose(solo.logits[0], out.logits[i], atol=1e-5)
            assert torch.allclose(solo.post_norm[0], out.post_norm[i], atol=1e-5)


@pytest.mark.parametrize("arm", ARMS)
def test_tied_readout_and_states(arm):
    torch.manual_seed(1)
    model = build_model(_small(arm)).eval()
    ids, pad, sep = _batch()
    with torch.no_grad():
        out = model(ids, pad, sep)
    assert out.logits.shape == (3, 18)
    assert out.pre_norm.shape == out.post_norm.shape == (3, 16)
    expected = model.ln_f(out.pre_norm) @ model.tok.weight.T
    assert torch.allclose(out.logits, expected, atol=1e-6)
    assert torch.allclose(out.post_norm, model.ln_f(out.pre_norm), atol=1e-6)
    assert out.states is None


def test_fixed_returns_per_layer_states():
    model = build_model(_small("fixed")).eval()
    assert isinstance(model, FixedDepth)
    ids, pad, sep = _batch()
    with torch.no_grad():
        out = model(ids, pad, sep, return_states=True)
    assert len(out.states) == 2 and all(s.shape == (3, 12, 16) for s in out.states)
    assert torch.allclose(out.pre_norm, out.states[-1][torch.arange(3), sep])


def test_causal_flag_changes_output():
    torch.manual_seed(2)
    a = build_model(_small("fixed", causal=False)).eval()
    b = build_model(_small("fixed", causal=True)).eval()
    b.load_state_dict(a.state_dict())
    ids, pad, sep = _batch()
    with torch.no_grad():
        assert not torch.allclose(a(ids, pad, sep).logits, b(ids, pad, sep).logits, atol=1e-4)


def test_looped_first_iteration_is_core_of_embedding():
    torch.manual_seed(3)
    model = build_model(_small("looped")).eval()
    assert isinstance(model, Looped)
    ids, pad, sep = _batch()
    with torch.no_grad():
        out = model(ids, pad, sep, T=3, return_states=True)
        e = model.embed(ids)
        mask = model.attn_mask(pad)
        h = torch.zeros_like(e)
        for t in range(3):
            h = model.core_step(h + e, mask)
            assert torch.allclose(out.states[t], h, atol=1e-6)
    assert len(out.states) == 3


def test_looped_eval_returns_per_iteration_distributions():
    model = build_model(_small("looped", T_max=16)).eval()
    ids, pad, sep = _batch()
    with torch.no_grad():
        out = model(ids, pad, sep)
    assert out.iter_logits.shape == (16, 3, 18)
    probs = answer_probs(out.iter_logits, torch.tensor([3, 4]))
    assert probs.shape == (16, 3, 2)
    assert torch.allclose(probs.sum(-1), torch.ones(16, 3), atol=1e-5)
    assert torch.allclose(out.iter_logits[-1], out.logits, atol=1e-6)
    assert out.iter_post_norm.shape == (16, 3, 16)
    with torch.no_grad():
        short = model(ids, pad, sep, T=5)
    assert short.iter_logits.shape[0] == 5
    assert torch.allclose(short.iter_logits, out.iter_logits[:5], atol=1e-6)


def test_sample_T_is_deterministic_and_clipped():
    model = build_model(_small("looped"))
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    a = [model.sample_T(g1) for _ in range(200)]
    b = [model.sample_T(g2) for _ in range(200)]
    assert a == b
    assert min(a) >= 1 and max(a) <= 16
    assert 4 <= sorted(a)[100] <= 8  # median near 6


def test_looped_backprops_last_four_only():
    torch.manual_seed(4)
    model = build_model(_small("looped")).train()
    ids, pad, sep = _batch()
    T = 9
    out = model(ids, pad, sep, T=T, return_states=True)
    st = out.states  # st[t-1] = h_t
    for t in range(1, T - 4 + 1):
        assert not st[t - 1].requires_grad, t  # h_1 .. h_{T-4}: no grad
    for t in range(T - 3, T + 1):
        assert st[t - 1].requires_grad, t  # h_{T-3} .. h_T: last four iterations
    out.logits.sum().backward()
    g_trunc = {n: p.grad.clone() for n, p in model.named_parameters()}
    assert all(g is not None for g in g_trunc.values())

    # Full backprop gives different gradients for the same T, so truncation is real.
    model.zero_grad()
    full = model(ids, pad, sep, T=T, grad_iters=T)
    full.logits.sum().backward()
    diff = max((g_trunc[n] - p.grad).abs().max().item() for n, p in model.named_parameters())
    assert diff > 1e-8

    # T <= 4: everything has grad.
    short = model(ids, pad, sep, T=3, return_states=True)
    assert all(s.requires_grad for s in short.states)


def test_looped_training_uses_sampled_T_with_generator():
    model = build_model(_small("looped")).train()
    ids, pad, sep = _batch()
    g1 = torch.Generator().manual_seed(11)
    g2 = torch.Generator().manual_seed(11)
    a = model(ids, pad, sep, generator=g1, return_states=True)
    b = model(ids, pad, sep, generator=g2, return_states=True)
    assert len(a.states) == len(b.states) == a.T
    assert torch.allclose(a.logits, b.logits)


@pytest.mark.parametrize("T", [2, 4, 5, 9, 16])
def test_looped_gradient_equals_detach_after_T_minus_4_reference(T):
    """Numerical check that the gradient flows through exactly 4 iterations (not 3, not 5)."""
    torch.manual_seed(4)
    model = build_model(_small("looped")).train()
    ids, pad, sep = _batch()

    def grads(fn):
        model.zero_grad()
        fn().pow(2).sum().backward()
        return {n: p.grad.clone() for n, p in model.named_parameters()}

    def reference():
        mask, e = model.attn_mask(pad), model.embed(ids)
        h = torch.zeros_like(e)
        for t in range(1, T + 1):
            h = model.core_step(h + e, mask)
            if t == T - 4:
                h = h.detach()
        return model.readout(h, sep)[0]

    got = grads(lambda: model(ids, pad, sep, T=T).logits)
    ref = grads(reference)
    assert all(torch.allclose(got[n], ref[n], atol=1e-6) for n in got)
    if T > 4:  # an off-by-one in either direction must change the gradient
        for gi in (3, 5):
            other = grads(lambda: model(ids, pad, sep, T=T, grad_iters=gi).logits)
            assert max((got[n] - other[n]).abs().max().item() for n in got) > 1e-6, gi


def test_sample_T_distribution_matches_lognormal():
    model = build_model(_small("looped"))
    g = torch.Generator().manual_seed(5)
    s = torch.tensor([model.sample_T(g) for _ in range(5000)])
    assert s.min() >= 1 and s.max() <= 16
    assert abs((s == 16).float().mean() - 0.029) < 0.01  # P(LogNormal(log 6, .5) >= 15.5)
    assert abs((s <= 3).float().mean() - 0.14) < 0.03  # short T occurs and is handled


def test_looped_padding_content_irrelevant_all_iterations():
    torch.manual_seed(6)
    model = build_model(_small("looped")).eval()
    ids, pad, sep = _batch()
    ids2 = ids.masked_fill(pad, 9)
    with torch.no_grad():
        a, b = model(ids, pad, sep), model(ids2, pad, sep)
    assert torch.equal(a.iter_logits, b.iter_logits)


def test_binary_logit_is_embedding_difference_on_post_norm():
    """Decision 3: l = (e1 - e0) . LN_f(h); no separate head or bias."""
    torch.manual_seed(7)
    model = build_model(_small("looped")).eval()
    assert not [n for n, _ in model.named_parameters() if "head" in n or n.endswith("bias") and "ln" not in n]
    ids, pad, sep = _batch()
    with torch.no_grad():
        out = model(ids, pad, sep)
    w = model.tok.weight[5] - model.tok.weight[4]
    assert torch.allclose(out.logits[:, 5] - out.logits[:, 4], out.post_norm @ w, atol=1e-5)


def test_unbuilt_head_variants_raise_looped_too():
    cfg = ModelConfig(arm="looped", d=16, n_heads=2, mlp_hidden=32, n_core_blocks=1,
                      vocab_size=18, max_len=20, head_variant="safer")
    with pytest.raises(NotImplementedError):
        build_model(cfg)


def test_block_has_no_linear_bias_and_layernorm_has_bias():
    for arm in ARMS:
        model = build_model(_small(arm))
        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear):
                assert mod.bias is None
            if isinstance(mod, torch.nn.LayerNorm):
                assert mod.weight is not None and mod.bias is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("arm", ARMS)
def test_padding_does_not_change_answer_cuda(arm):
    torch.manual_seed(0)
    model = build_model(_small(arm)).eval().cuda()
    ids, pad, sep = (t.cuda() for t in _batch())
    with torch.no_grad():
        out = model(ids, pad, sep)
        for i in range(ids.shape[0]):
            n = int(sep[i]) + 1
            solo = model(ids[i : i + 1, :n], pad[i : i + 1, :n], sep[i : i + 1])
            assert torch.allclose(solo.logits[0], out.logits[i], atol=1e-5)
        other = model(ids.masked_fill(pad, 9), pad, sep)
    assert torch.allclose(other.logits, out.logits, atol=1e-6)


@pytest.mark.parametrize("arm", ARMS)
def test_pos_offset_shifts_position_embeddings(arm):
    """T1-D12: ``pos_offset`` [B] moves each row's positions to ``offset + arange(L)``; zero offsets are the
    default path exactly, and positions past the table (padding only) are clamped to its last row."""
    torch.manual_seed(5)
    model = build_model(_small(arm)).eval()
    ids, pad, sep = _batch()
    B, L = ids.shape
    zero = torch.zeros(B, dtype=torch.long)
    off = torch.tensor([0, 1, 2])
    with torch.no_grad():
        assert torch.equal(model.embed(ids, zero), model.embed(ids))
        want = model.tok(ids) + model.pos(torch.arange(L)[None] + off[:, None])
        assert torch.allclose(model.embed(ids, off), want)
        assert torch.allclose(model(ids, pad, sep, pos_offset=zero).logits, model(ids, pad, sep).logits)
        assert not torch.allclose(model(ids, pad, sep, pos_offset=off + 1).logits, model(ids, pad, sep).logits,
                                  atol=1e-5)
        far = model.embed(ids, torch.full((B,), 15))  # 15 + 11 > max_len 20: the tail is clamped
        assert torch.allclose(far[:, -1], model.tok(ids[:, -1]) + model.pos.weight[-1])
