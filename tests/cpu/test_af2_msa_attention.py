"""The AlphaFold 2 MSA attentions' reference against a literal transcription of AlphaFold 2's own statements.

``modules/msa.py``: ``MSARowAttentionWithPairBias`` (Suppl. Alg. 7), ``MSAColumnAttention`` (Alg. 8) and
``MSAColumnGlobalAttention`` (Alg. 19). The transcription below follows ``alphafold/model/modules.py`` einsum for einsum, on one
sample, so it is an independent statement of the same function.
"""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.modules.msa import (
    AF2_MASK_BIAS,
    MSAColumnAttention,
    MSAColumnGlobalAttention,
    MSARowAttentionWithPairBias,
    load_af2_msa_attention_state_dict,
)

DT = torch.float64


def _ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, eps)


def _af2_attention(m, q_data, bias, nonbatched_bias=None):
    """``modules.Attention.__call__`` on ``q_data`` ``[batch, N, c]`` with the module's weights."""
    H, D = m.n_head, m.d_hidden
    qw = m.to_query.weight.t().reshape(-1, H, D)
    kw = m.to_key.weight.t().reshape(-1, H, D)
    vw = m.to_value.weight.t().reshape(-1, H, D)
    gw = m.to_gate.weight.t().reshape(-1, H, D)
    gb = m.to_gate.bias.reshape(H, D)
    ow = m.to_out.weight.t().reshape(H, D, -1)
    q = torch.einsum("bqa,ahc->bqhc", q_data, qw) * D**-0.5
    k = torch.einsum("bka,ahc->bkhc", q_data, kw)
    v = torch.einsum("bka,ahc->bkhc", q_data, vw)
    logits = torch.einsum("bqhc,bkhc->bhqk", q, k) + bias
    if nonbatched_bias is not None:
        logits = logits + nonbatched_bias[None]
    weights = logits.softmax(-1)
    avg = torch.einsum("bhqk,bkhc->bqhc", weights, v)
    gate = torch.sigmoid(torch.einsum("bqc,chv->bqhv", q_data, gw) + gb)
    return torch.einsum("bqhc,hco->bqo", avg * gate, ow) + m.to_out.bias


def _af2_row(m, msa, msa_mask, pair):
    bias = (AF2_MASK_BIAS * (msa_mask - 1.0))[:, None, None, :]
    x = _ln(msa, m.ln_msa.weight, m.ln_msa.bias)
    z = _ln(pair, m.ln_pair.weight, m.ln_pair.bias)
    nb = torch.einsum("qkc,ch->hqk", z, m.to_bias.weight.t())
    return _af2_attention(m, x, bias, nb)


def _af2_column(m, msa, msa_mask):
    x = msa.transpose(-2, -3)
    mm = msa_mask.transpose(-1, -2)
    bias = (AF2_MASK_BIAS * (mm - 1.0))[:, None, None, :]
    return _af2_attention(m, _ln(x, m.ln_msa.weight, m.ln_msa.bias), bias).transpose(-2, -3)


def _af2_global(m, msa, msa_mask):
    x = _ln(msa.transpose(-2, -3), m.ln_msa.weight, m.ln_msa.bias)  # [L, M, c]
    q_mask = msa_mask.transpose(-1, -2)[..., None]  # [L, M, 1]
    H, D = m.n_head, m.d_hidden
    qw = m.to_query.weight.t().reshape(-1, H, D)
    kw, vw = m.to_key.weight.t(), m.to_value.weight.t()
    gw = m.to_gate.weight.t().reshape(-1, H, D)
    gb = m.to_gate.bias.reshape(H, D)
    ow = m.to_out.weight.t().reshape(H, D, -1)
    v = torch.einsum("bka,ac->bkc", x, vw)
    q_avg = (q_mask * x).sum(1) / (q_mask.sum(1) + 1e-10)
    q = torch.einsum("ba,ahc->bhc", q_avg, qw) * D**-0.5
    k = torch.einsum("bka,ac->bkc", x, kw)
    bias = AF2_MASK_BIAS * (q_mask[:, None, :, 0] - 1.0)
    weights = (torch.einsum("bhc,bkc->bhk", q, k) + bias).softmax(-1)
    avg = torch.einsum("bhk,bkc->bhc", weights, v)
    gate = torch.sigmoid(torch.einsum("bqc,chv->bqhv", x, gw) + gb)
    return (torch.einsum("bqhc,hco->bqo", avg[:, None] * gate, ow) + m.to_out.bias).transpose(-2, -3)


def _inputs(M=5, L=9, C=16, Z=12, seed=0, dead_row=False):
    g = torch.Generator().manual_seed(seed)
    msa = torch.randn(M, L, C, generator=g, dtype=DT)
    pair = torch.randn(L, L, Z, generator=g, dtype=DT)
    mask = torch.ones(M, L, dtype=DT)
    mask[:, -2:] = 0.0
    if dead_row:  # a row with no real key at all: AlphaFold 2's -1e9 leaves it the softmax of its raw logits
        mask[-1, :] = 0.0
    return msa, pair, mask


def _draw(module):
    """AlphaFold 2 zero-initialises the out-projection, which would make every update zero: draw it instead."""
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=DT) * p.shape[-1] ** -0.5)
    return module


@pytest.mark.parametrize("n_head", [2, 4])
def test_row_attention_matches_af2_statements(n_head):
    msa, pair, mask = _inputs()
    m = _draw(MSARowAttentionWithPairBias(msa.shape[-1], pair.shape[-1], n_head, p_drop=0.0).to(DT).eval())
    got = m(msa[None], pair[None], mask.bool()[None])[0] - msa
    assert torch.allclose(got, _af2_row(m, msa, mask, pair), atol=1e-11, rtol=0)


def test_column_attention_matches_af2_statements():
    msa, _, mask = _inputs()
    m = _draw(MSAColumnAttention(msa.shape[-1], 4, p_drop=0.0).to(DT).eval())
    got = m(msa[None], mask.bool()[None])[0] - msa
    assert torch.allclose(got, _af2_column(m, msa, mask), atol=1e-11, rtol=0)


def test_column_global_attention_matches_af2_statements():
    msa, _, mask = _inputs(C=16)
    m = _draw(MSAColumnGlobalAttention(msa.shape[-1], 4, p_drop=0.0).to(DT).eval())
    got = m(msa[None], mask.bool()[None])[0] - msa
    assert torch.allclose(got, _af2_global(m, msa, mask), atol=1e-11, rtol=0)


def test_fully_masked_row_is_finite_and_follows_af2():
    """Every key of a row masked: AlphaFold 2 adds -1e9 to all of them, so the softmax is that of the raw logits -- finite, no NaN.
    The 1e9 scale costs about 7 digits of an fp64 logit, so the two statement orders agree only to that."""
    msa, pair, mask = _inputs(dead_row=True)
    m = _draw(MSARowAttentionWithPairBias(msa.shape[-1], pair.shape[-1], 4, p_drop=0.0).to(DT).eval())
    got = m(msa[None], pair[None], mask.bool()[None])[0] - msa
    assert torch.isfinite(got).all()
    assert torch.allclose(got, _af2_row(m, msa, mask, pair), atol=1e-6, rtol=0)


def test_mask_forms_and_no_mask():
    msa, pair, _ = _inputs()
    m = _draw(MSARowAttentionWithPairBias(msa.shape[-1], pair.shape[-1], 4, p_drop=0.0).to(DT).eval())
    keep = torch.ones(1, msa.shape[0], msa.shape[1], dtype=torch.bool)
    keep[..., -3:] = False
    row = keep[:, 0]
    assert torch.equal(m(msa[None], pair[None], row), m(msa[None], pair[None], keep))
    full = torch.ones_like(keep)
    assert torch.allclose(m(msa[None], pair[None], full), m(msa[None], pair[None], None), atol=1e-12, rtol=0)


def test_residual_and_dropout_shape():
    msa, pair, mask = _inputs()
    m = MSARowAttentionWithPairBias(msa.shape[-1], pair.shape[-1], 4, p_drop=0.15).to(DT)
    assert m.drop_msa.broadcast_dim == 1  # AlphaFold 2's per_row shared dropout, over the MSA rows
    assert MSAColumnAttention(msa.shape[-1], 4).drop_msa.broadcast_dim == 2  # per_column
    with torch.no_grad():  # zero-initialised out-projection: the module is the identity
        assert torch.equal(m.eval()(msa[None], pair[None], mask.bool()[None]), msa[None])


def test_backends_and_dead_flag():
    assert MSARowAttentionWithPairBias.backends == ("pytorch", "cuda", "triton")
    assert MSAColumnAttention.backends == ("pytorch", "cuda", "triton")
    assert MSAColumnGlobalAttention.backends == ("pytorch",)
    msa, pair, mask = _inputs()
    m = _draw(MSARowAttentionWithPairBias(msa.shape[-1], pair.shape[-1], 4, p_drop=0.0).to(DT).eval())
    m.dead = True
    with torch.no_grad():
        assert torch.equal(m(msa[None], pair[None], mask.bool()[None]), msa[None])


def test_af2_state_dict_loader_shapes():
    C, Z, H, D = 16, 12, 4, 4
    params = {
        "msa_row_attention_with_pair_bias/query_norm": {"scale": torch.ones(C), "offset": torch.zeros(C)},
        "msa_row_attention_with_pair_bias/feat_2d_norm": {"scale": torch.ones(Z), "offset": torch.zeros(Z)},
        "msa_row_attention_with_pair_bias": {"feat_2d_weights": torch.randn(Z, H)},
        "msa_row_attention_with_pair_bias/attention": {
            "query_w": torch.randn(C, H, D),
            "key_w": torch.randn(C, H, D),
            "value_w": torch.randn(C, H, D),
            "gating_w": torch.randn(C, H, D),
            "gating_b": torch.randn(H, D),
            "output_w": torch.randn(H, D, C),
            "output_b": torch.randn(C),
        },
    }
    sd = load_af2_msa_attention_state_dict(params, kind="row")
    m = MSARowAttentionWithPairBias(C, Z, H, D, p_drop=0.0)
    m.load_state_dict(sd, strict=True)
    assert sd["to_query.weight"].shape == (H * D, C)
    assert sd["to_out.weight"].shape == (C, H * D)
    assert sd["to_bias.weight"].shape == (H, Z)
    assert sd["to_gate.bias"].shape == (H * D,)


def test_bias_free_build_is_a_build_and_leaves_the_biased_one_alone():
    """``BIAS_FREE=1`` is a compile-time parameter of the sm_90a core, not a runtime flag: the biased define set -- which the token DiT
    and AttentionPairBias also build with -- must be exactly what it was, or their artifacts would be rebuilt and their cells move."""
    from foldjet_engine.kernels.msa_attention.cuda import h100

    assert h100._defs(8, 32, 32) == ("DHP=32", "ROW_WIDTH=256", "NWG=2")
    assert h100._defs(8, 32, 32, dq=True) == ("DHP=32", "ROW_WIDTH=256", "NWG=2", f"RSQDV={32**-0.5!r}f")
    assert h100._defs(8, 32, 32, bias_free=True) == ("DHP=32", "ROW_WIDTH=256", "NWG=2", "BIAS_FREE=1")
    # the backward's dK / dV pass of a bias-free attention has no bias gradient to write (the kernel's own static_assert)
    assert h100._defs(8, 32, 32, bias_free=True, extra=("DBIAS=0",))[-2:] == ("BIAS_FREE=1", "DBIAS=0")


def test_column_attention_cuda_floor_is_a_reason():
    """The H100 core attends over the MSA ROWS in tiles of 128, so a shallower stack is refused -- with a reason, never an exception
    (``modules/primitives.BackendModule``), and the module runs on ``pytorch`` / ``triton`` there."""
    from foldjet_engine.modules.msa import COLUMN_CUDA_MIN_DEPTH

    m = MSAColumnAttention(32, 4, p_drop=0.0)
    why = m._supports_cuda(torch.zeros(1, COLUMN_CUDA_MIN_DEPTH - 1, 8, 32))
    assert why and "MSA depth" in why and str(COLUMN_CUDA_MIN_DEPTH) in why
