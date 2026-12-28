"""The token DiT attention forward's 64-query-row build (``TILE64_DEFS``: one consumer warpgroup per CTA, four CTAs an SM) against the 128-row
builds it replaces where ``_tile64`` (inference) and ``forward`` (training) route it.

Same math, precision and accumulation order: every output is bit-identical to the 128-row build's, for the inference core (with a padded key
mask, with several bias groups, at an odd multiple of 64) and the training forward (og and the row LSE, with and without the additive key
mask), at the three head widths. A CUDA graph replay equals the eager call, and the training og stays within bf16 rounding of an fp64 softmax."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]

LOG2E = 1.4426950408889634


@pytest.fixture(autouse=True)
def _hopper():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("H100 (sm_90a) only")


def _rand(gen, *s, sc=1.0):
    return (torch.randn(*s, device="cuda", generator=gen) * sc).to(torch.bfloat16)


def _replayed(run, outs):
    """``outs`` after one replay of a CUDA graph of ``run`` (cleared before it)."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for o in outs:
        o.zero_()
    graph.replay()
    torch.cuda.synchronize()
    return [o.clone() for o in outs]


@pytest.mark.parametrize("nh,dh", [(16, 48), (24, 32), (12, 64)])
@pytest.mark.parametrize("L,S,groups", [(128, 5, 1), (320, 5, 1), (256, 6, 3), (512, 1, 1)])
def test_inference_core_is_bit_identical(monkeypatch, nh, dh, L, S, groups):
    from foldjet_engine.kernels.augmented_attention import cuda as sm90

    gen = torch.Generator(device="cuda").manual_seed(L + S)
    W = nh * dh
    qkvg0 = _rand(gen, S * L, 4 * W)
    bias = _rand(gen, 2 * nh, groups, L, L, sc=0.5)
    kmask = torch.ones(groups, L, dtype=torch.bool, device="cuda")
    for g in range(groups):
        kmask[g, L - 37 * (g + 1) :] = False
    bias.masked_fill_(~kmask[None, :, None, :], float("-inf"))
    out = []
    for tile64 in (True, False):
        monkeypatch.setattr(sm90, "_tile64", lambda *_, on=tile64: on)
        qkvg = qkvg0.clone()
        sm90.gated_inference(qkvg, bias, 1, S, nh, dh, groups, kmask=kmask)
        assert torch.equal(qkvg[:, W:], qkvg0[:, W:])  # only q is written
        out.append(qkvg[:, :W].clone())
    assert torch.isfinite(out[0]).all()
    assert torch.equal(out[0], out[1])


@pytest.mark.parametrize("nh,dh", [(16, 48), (24, 32), (12, 64)])
@pytest.mark.parametrize("L,A", [(128, 6), (384, 5)])
@pytest.mark.parametrize("masked", [False, True])
def test_training_forward_is_bit_identical_and_accurate(monkeypatch, nh, dh, L, A, masked):
    from foldjet_engine.kernels.augmented_attention import cuda as sm90

    gen = torch.Generator(device="cuda").manual_seed(L + A)
    W = nh * dh
    q, k, v = (_rand(gen, A * L, W) for _ in range(3))
    qs = (q.float() * (LOG2E / dh**0.5)).to(torch.bfloat16)
    bias, qkvg = _rand(gen, nh, L, L, sc=0.5), _rand(gen, A * L, 4 * W)
    km = None
    if masked:
        km = torch.zeros(A, L, device="cuda")
        km[:, -L // 4 :] = -1e30
    monkeypatch.setattr(sm90, "_tile64_train", lambda *_: True)
    og, lse = sm90.forward(qs, k, v, bias, km, A, L, qkvg, nh, dh)
    og0, lse0 = torch.empty_like(og), torch.empty_like(lse)
    sm90._ext("attn_fwd", sm90.fwd_defs(nh, dh)).attn_fwd_og(qs, k, v, bias, km, qkvg, og0, lse0)
    assert torch.equal(og, og0)
    assert torch.equal(lse, lse0)

    ext = sm90._ext("attn_fwd", sm90.fwd_defs(nh, dh) + sm90.TILE64_DEFS)
    og1, lse1 = torch.empty_like(og), torch.empty_like(lse)
    for a, b in zip(_replayed(lambda: ext.attn_fwd_og(qs, k, v, bias, km, qkvg, og1, lse1), (og1, lse1)), (og, lse), strict=True):
        assert torch.equal(a, b)

    def heads(x):
        return x.double().view(A, L, nh, dh).transpose(1, 2)

    s = heads(qs) @ heads(k).transpose(-1, -2) + bias.double()  # log2 units
    if masked:
        s = s + km.double()[:, None, None, :]
    ref = (torch.softmax(s / LOG2E, -1) @ heads(v)).transpose(1, 2).reshape(A * L, W) * torch.sigmoid(qkvg[:, 3 * W :].double())
    err = (og.double() - ref).square().mean().sqrt() / ref.square().mean().sqrt()
    assert err < 6e-3, float(err)
    lref = torch.logsumexp(s / LOG2E, -1) * LOG2E
    assert (lse.double() - lref).abs().max() < 2e-2
