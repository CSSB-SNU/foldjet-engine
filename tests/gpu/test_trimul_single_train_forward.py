"""H100 TriMul single-direction D128 training forward (``h100_single_forward``): the merged weight preparation equals the separate cast, pack
and fold launches bit for bit; K1 (x_n stored by TMA from the pair tile) equals ``h100_native.Front`` bit for bit on the planes and x_n; K3
(folded LayerNorm affines, register-held dropout scale) is as close to float64 as ``h100_single_output.Output``; the module's captured graph
replays the eager step, with the weights as they are at replay time."""

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as K
from foldjet_engine.kernels.trimul_inproj.cuda import h100_single as S
from foldjet_engine.kernels.trimul_inproj.cuda import h100_single_forward as FWD
from foldjet_engine.kernels.trimul_inproj.cuda.h100_native import Front
from foldjet_engine.kernels.trimul_inproj.cuda.h100_single_output import Output
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


@pytest.fixture(autouse=True)
def _h100() -> None:
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _inputs(length, batch, master, scale=1.0):
    g = torch.Generator("cuda").manual_seed(length + batch)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    x = r(batch, length, length, 128)
    x[..., 7] *= scale  # an outlier channel
    weights = [r(128, 128) * 128**-0.5 for _ in range(6)]
    if not master:
        weights = [w.bfloat16() for w in weights]
    affine = [1 + 0.2 * r(128), 0.2 * r(128), 1 + 0.2 * r(128), 0.2 * r(128)]  # gi, bi, go, bo
    rows = batch * length
    mask = (torch.rand(rows, length, device="cuda", generator=g) > 0.1).bfloat16()
    ds = ((torch.rand(rows, 128, device="cuda", generator=g) > 0.25).float() / 0.75).bfloat16()
    return x.bfloat16(), weights, affine, mask, ds


@pytest.mark.parametrize("layout", ["bf16", "fp32", "mixed_transposed"])
def test_prepare_equals_cast_pack_and_fold(layout: str) -> None:
    _, weights, (gi, bi, go, bo), _, _ = _inputs(128, 1, True)
    if layout == "bf16":
        weights = [w.bfloat16() for w in weights]
    elif layout == "mixed_transposed":
        weights = [w.t() if i % 2 else w.bfloat16() for i, w in enumerate(weights)]
    dense, (w1, wpf, wgf, vec) = FWD.prepare(weights, gi, bi, go, bo)
    want = [w.bfloat16().contiguous() for w in weights]
    assert all(torch.equal(a, b) and a.is_contiguous() for a, b in zip(dense, want, strict=True))
    packed = torch.empty_like(w1)
    T.pack_into(packed, *want[:4])
    assert torch.equal(w1, packed)
    fp, fg, fv = torch.empty_like(wpf), torch.empty_like(wgf), torch.empty_like(vec)
    K._aux().fold(want[5], go, bo, want[4], gi, bi, fp, fg, fv)
    assert torch.equal(wpf, fp) and torch.equal(wgf, fg)
    # the row sums are formed in another order than the fold launch's
    assert (vec - fv).abs().max() <= 1e-5 * fv.abs().max()


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("length", [128, 256, 384, 640])
def test_front_and_output_against_the_kernels_they_replace(length: int, batch: int) -> None:
    x, weights, (gi, bi, go, bo), mask, ds = _inputs(length, batch, False, scale=40.0)
    n, rows = length, batch * length
    _, (w1, wpf, wgf, vec) = FWD.prepare(weights, gi, bi, go, bo)
    ab, xn, xs = x.new_empty((256, rows, n)), torch.empty_like(x), x.new_empty((rows * n, 2), dtype=torch.float32)
    FWD.front(x.view(rows, n, 128), w1, mask, gi, bi, ab, xn, xs)
    old_ab, old_xn = Front(x.view(rows, n, 128), w1, mask.float(), gi, bi, (1, 64, 4, 2, 2), hidden=128)()
    assert torch.equal(ab, old_ab)
    assert torch.equal(xn.view(rows, n, 128), old_xn)

    left, right = ab[:128].reshape(-1, n, n).float(), ab[128:].reshape(-1, n, n).float()
    tri = (left @ right.transpose(1, 2)).bfloat16().view(128, rows, n)
    y = FWD.output(x, tri, xs, wpf, wgf, vec, ds)
    old = Output(x, tri, weights[5], weights[4], gi, bi, go, bo, ds, cfg=(2, 64, 8, 1))()

    def norm(v, g, b):
        v = v - v.mean(-1, keepdim=True)
        return v / torch.sqrt((v * v).mean(-1, keepdim=True) + 1e-5) * g.double() + b.double()

    errors = {"new": [0.0, 0.0], "old": [0.0, 0.0]}
    for b in range(batch):  # one sample at a time: float64 at L640 is 0.4 GB per tensor
        at = slice(b * n, (b + 1) * n)
        gate = torch.sigmoid(norm(x[b].double(), gi, bi) @ weights[4].double().t())
        proj = norm(tri[:, at].permute(1, 2, 0).double(), go, bo) @ weights[5].double().t()
        gold = x[b].double() + ds[at].double()[None] * gate * proj
        for tag, got in (("new", y), ("old", old)):
            e = (got[b].double() - gold).abs()
            errors[tag][0] += float((e * e).mean())
            errors[tag][1] = max(errors[tag][1], float(e.max() / gold.abs().max()))
    print(f"ACC L{length} B{batch} mean e^2, max e / max y: {errors}")
    assert errors["new"][0] <= 1.02 * errors["old"][0]
    assert errors["new"][1] <= 1.25 * errors["old"][1] + 1e-5


@pytest.mark.parametrize("master", [True, False])
@pytest.mark.parametrize(("length", "batch"), [(128, 1), (256, 2), (640, 1)])
@pytest.mark.parametrize("outgoing", [True, False])
def test_graph_replay_equals_eager_with_live_weights(outgoing: bool, length: int, batch: int, master: bool) -> None:
    x, weights, affine, mask, ds = _inputs(length, batch, master)
    leaves = [t.detach().clone().requires_grad_() for t in (x, *weights, *affine)]
    dy = torch.randn(x.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(9)).bfloat16()

    def step():
        y = S.single_trimul(outgoing, *leaves, mask, ds)
        return [y.detach(), *torch.autograd.grad(y, leaves, dy)]

    eager = [t.clone() for t in step()]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    graph.replay()
    assert all(torch.equal(a, b) for a, b in zip(out, eager, strict=True))
    with torch.no_grad():
        for w in leaves[1:]:
            w.mul_(1.25)
    graph.replay()
    replayed = [t.clone() for t in out]
    updated = step()
    assert not torch.equal(updated[0], eager[0])
    assert all(torch.equal(a, b) for a, b in zip(replayed, updated, strict=True))


@pytest.mark.parametrize("outgoing", [True, False])
def test_module_uses_the_forward(outgoing: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    launched = []
    front = FWD.front
    monkeypatch.setattr(FWD, "front", lambda *a: (launched.append(a[0].shape), front(*a))[1])
    m = TriangleMultiplication(128, outgoing=outgoing, backend="cuda").cuda().train()
    x = torch.randn(1, 256, 256, 128, device="cuda").bfloat16().requires_grad_()
    m(x, torch.ones(1, 256, device="cuda", dtype=torch.bool)).sum().backward()
    assert launched == [(256, 256, 128)]
    assert x.grad.isfinite().all()
