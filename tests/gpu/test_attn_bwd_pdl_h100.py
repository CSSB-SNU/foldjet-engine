"""The H100 attention backward's dQ pass and dK / dV pass as a programmatic dependent pair (``augmented_attention.cuda.ATTN_PDL``).

``attn_dqb -DPDLT=1`` (token DiT) / ``attn_dq -DPDLT=1`` (AttentionPairBias) lets ``attn_dkv -DPDLW=1`` launch at its start; dK / dV reads only
what the dQ pass's predecessors wrote, writes nothing the dQ pass touches, and waits (griddepcontrol.wait) once, before it exits. The idea is
colabfold-cuda's (tok90.cuh 9c4de55c #1217: everything that does not depend on the kernel before runs before the wait). Scheduling only:
every output must be bit-identical to the ordinary launches, eagerly and in a CUDA graph (where the overlap is real), at chunk counts 1 and
more than 1 (the chunk sum is queued after dK / dV), with and without a key mask, and stay at the fp64 error of the base kernels.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90a) only"),
]

LOG2E = 1.4426950408889634


def _token_case(A, L, heads, d, masked, seed=3):
    import foldjet_engine.kernels.augmented_attention.cuda as m

    g = torch.Generator(device="cuda").manual_seed(seed)
    w = heads * d

    def r(*s, sc=1.0):
        return (torch.randn(*s, device="cuda", generator=g) * sc).to(torch.bfloat16)

    q, k, v, do = r(A * L, w), r(A * L, w), r(A * L, w), r(A * L, w, sc=0.1)
    bias = r(heads, L, L, sc=2.0)
    qs = (q.float() * (LOG2E / d**0.5)).to(torch.bfloat16).contiguous()
    km = None
    if masked:
        km = torch.zeros(A, L, device="cuda")
        km[:, -L // 8 :] = -1e30
    o, lse = m.forward(qs, k, v, bias, km, A, L, nh=heads, dh=d)
    dd = (do.float() * o).view(A, L, heads, d).sum(-1).permute(0, 2, 1).contiguous()
    return (qs, k, v, do, bias, km, lse, dd), q


def _run(m, pdl, args, A, L, heads, d):
    m.ATTN_PDL = pdl
    return [t.clone() for t in m.backward(*args, A, L, nh=heads, dh=d)]


@pytest.mark.parametrize("heads,d", [(16, 48), (12, 64), (24, 32), (16, 64)])
@pytest.mark.parametrize("A,L", [(6, 128), (6, 384), (48, 256), (48, 512)])
@pytest.mark.parametrize("masked", [False, True])
def test_token_backward_pdl_bitwise(heads, d, A, L, masked):
    import foldjet_engine.kernels.augmented_attention.cuda as m

    saved = m.ATTN_PDL
    try:
        args, _ = _token_case(A, L, heads, d, masked)
        ref = _run(m, False, args, A, L, heads, d)
        got = _run(m, True, args, A, L, heads, d)
        for a, b in zip(ref, got, strict=True):
            assert torch.equal(a, b)
        # in a graph, after a node that writes the operands (so the pair really overlaps a chain), replayed twice
        m.ATTN_PDL = True
        outs = None
        gr = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            m.backward(*args, A, L, nh=heads, dh=d)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(gr):
            args[3].mul_(1.0)  # dO rewritten by the node before the dQ pass
            outs = m.backward(*args, A, L, nh=heads, dh=d)
        for _ in range(2):
            for t in outs:
                t.fill_(float("nan"))
            gr.replay()
            torch.cuda.synchronize()
            for a, b in zip(ref, outs, strict=True):
                assert torch.equal(a, b)
    finally:
        m.ATTN_PDL = saved


@pytest.mark.parametrize("heads,d", [(16, 48), (12, 64)])
def test_token_backward_pdl_fp64(heads, d):
    """dQ, dK, dV, dbias with the pair against fp64 (bf16 operands, bf16 P / dS: relative rms at the 1e-3 level)."""
    import foldjet_engine.kernels.augmented_attention.cuda as m

    A, L = 6, 256
    saved = m.ATTN_PDL
    try:
        args, q = _token_case(A, L, heads, d, True)
        _, k, v, do, bias, km, _, _ = args
        dq, dk, dv, db = _run(m, True, args, A, L, heads, d)
    finally:
        m.ATTN_PDL = saved

    def split(t):
        return t.double().view(A, L, heads, d).transpose(1, 2)

    q6 = split(q)  # natural units: scores = q k^T / sqrt(d) + bias / log2 e (+ the mask / log2 e)
    k6, v6, do6 = split(k), split(v), split(do)
    for t in (q6, k6, v6):
        t.requires_grad_(True)
    b6 = bias.double().clone().requires_grad_(True)
    s = q6 @ k6.transpose(-1, -2) / d**0.5 + b6 / LOG2E + km.double()[:, None, None] / LOG2E
    o6 = torch.softmax(s, -1) @ v6
    o6.backward(do6)

    def rel(x, y):
        return ((x.double() - y).norm() / y.norm()).item()

    for got, want in ((dq, q6.grad), (dk, k6.grad), (dv, v6.grad)):
        assert rel(got.view(A, L, heads, d).transpose(1, 2), want) < 1e-2
    assert rel(db, b6.grad * LOG2E) < 1e-2  # (natural units of the score: d / d(bias / log2 e))


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("L", [128, 384])
def test_apb_backward_pdl_bitwise(heads, L):
    import foldjet_engine.kernels.augmented_attention.cuda as m
    from foldjet_engine.kernels.augmented_attention.cuda.apb import GEOMETRY, width

    d = 384
    real, _ = GEOMETRY[(heads, d)]
    W = width(heads, d)
    g = torch.Generator(device="cuda").manual_seed(L + heads)
    qkvg = (torch.randn(L, 4 * W, device="cuda", generator=g) * real**-0.25).to(torch.bfloat16)
    bias = torch.randn(heads, L, L, device="cuda", generator=g).to(torch.bfloat16)
    q, k, v = (qkvg[:, i * W : (i + 1) * W] for i in range(3))
    O, LSE = m.apb_forward(q, k, v, bias, L, heads, d)
    dob = (torch.randn(L, W, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
    dd = (dob.float() * O).view(L, heads, W // heads).sum(-1).t().contiguous()
    saved = m.ATTN_PDL
    try:
        m.ATTN_PDL = False
        ref = [t.clone() for t in m.apb_backward(q, k, v, dob, bias, LSE, dd, L, heads, d)]
        m.ATTN_PDL = True
        got = [t.clone() for t in m.apb_backward(q, k, v, dob, bias, LSE, dd, L, heads, d)]
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            outs = m.apb_backward(q, k, v, dob, bias, LSE, dd, L, heads, d)
        gr.replay()
        torch.cuda.synchronize()
    finally:
        m.ATTN_PDL = saved
    for a, b, c in zip(ref, got, outs, strict=True):
        assert torch.equal(a, b)
        assert torch.equal(a, c)
