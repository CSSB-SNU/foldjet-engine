"""H100 TriangleAttention training backward, query side: the window kernel (``triattn_bwd_qw_sm90``, S = 256 .. 512: the task's whole dbias
partial stays in shared memory) against the reduce-add kernel (``TB_Q8=0``) and an fp64 reference: dq bitwise the same, dbias within
fp32 summation order and no further from fp64, deterministic, any slab count, partial last groups, graph replay == eager."""

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
SC = 32**-0.5


def _ref64(q, k, v, sb, do):
    qf, kf, vf, dof = (t.double() for t in (q, k, v, do))
    p = torch.softmax((torch.einsum("bnqhd,bnkhd->bnhqk", qf, kf) + sb.double()[:, None]) * SC, -1)
    dp = torch.einsum("bnqhd,bnkhd->bnhqk", dof, vf)
    ds = p * (dp - (p * dp).sum(-1, keepdim=True))
    return torch.einsum("bnhqk,bnkhd->bnqhd", ds, kf) * SC, ds.sum(1)


def _rms(a, b):
    return ((a.double() - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


def _inputs(length, heads, pair_rows, batch=1):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    torch.manual_seed(0)
    shp = (batch, pair_rows, length, heads, 32)
    q, k, v, do = (torch.randn(shp, device="cuda", dtype=torch.bfloat16) for _ in range(4))
    sb = torch.randn(batch, heads, length, length, device="cuda", dtype=torch.bfloat16)
    o, lse, _, _ = hs._core().triattn_fwd(q, k, v, sb, SC, True)
    return q, k, v, sb, do, lse, hs._bwd().triattn_delta(do, o.view(shp))


def _run(e, inp, slabs=0, start=0.0):
    q, k, v, sb, do, lse, delta = inp
    d = torch.full((q.shape[0], q.shape[3], q.shape[2], q.shape[2]), start, device="cuda")
    return e.triattn_bwd_q(q, k, v, sb, do, lse, delta, SC, d, None, slabs), d


# pair_rows: 4 = one group; 5 / 7 / 11 = a partial last group (its padding rows are not part of dbias and not written to dq)
@pytest.mark.parametrize(
    "length,heads,slabs,pair_rows,batch",
    [
        (256, 4, 0, 32, 1),
        (256, 4, 1, 5, 1),
        (256, 2, 3, 11, 2),
        (384, 4, 0, 24, 1),
        (384, 4, 2, 7, 1),
        (512, 4, 0, 16, 1),
        (512, 2, 1, 5, 1),
        (512, 4, 3, 11, 1),
    ],
)
def test_window_matches(length, heads, slabs, pair_rows, batch):
    inp = _inputs(length, heads, pair_rows, batch)
    new, old = hs._bwd(), hs._bwd(("TB_Q8=0",))
    (dq, db), (dq2, db2), (dqo, dbo) = _run(new, inp, slabs), _run(new, inp, slabs), _run(old, inp, slabs)
    assert torch.equal(dq, dq2) and torch.equal(db, db2), "not deterministic"
    assert torch.equal(dq, dqo), "dq must not change"
    assert _rms(db, dbo.double()) <= 1e-6
    rq, rd = _ref64(*inp[:5])
    assert _rms(db, rd) <= 1.001 * _rms(dbo, rd) <= 2e-3
    assert _rms(dq, rq) <= 1e-2


@pytest.mark.parametrize("slabs", [1, 3])
def test_window_adds_into_dbias(slabs):
    """The partials are added into the caller's dbias, as with the reduce-add kernels."""
    inp = _inputs(256, 4, 12)
    zero, one = _run(hs._bwd(), inp, slabs)[1], _run(hs._bwd(), inp, slabs, start=1.0)[1]
    assert (one - (zero + 1.0)).abs().max() <= 1e-6 * (1.0 + zero.abs().max())


@pytest.mark.parametrize("length", [256, 384, 512])
def test_window_graph_replay(length):
    inp = _inputs(length, 4, 24)
    new = hs._bwd()
    eager = _run(new, inp)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _run(new, inp)
    for t in out:
        t.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(eager, out, strict=True))
