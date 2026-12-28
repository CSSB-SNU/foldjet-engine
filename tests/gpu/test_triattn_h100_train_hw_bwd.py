"""H100 TriangleAttention training backward at d_pair 128 x 4 heads: the head backward and the parameter gradients in one launch
(``h100_sm90.TRAIN_HW``, ``tri_hw_bwd``) against the two launches it replaces: the output and the pair gradient bit for bit (the
residual's gradient is added with the reduce-add's roundings), the parameter gradients (the same sums over other groups of tiles) no
further from an fp64 PyTorch gold, two runs bitwise equal, a CUDA-graph replay bitwise equal to eager."""

import copy

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
from foldjet_engine.modules.triangle import TriangleAttentionAF3

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
P_DROP = 0.25


def _module(starting: bool) -> TriangleAttentionAF3:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    torch.manual_seed(0)
    m = TriangleAttentionAF3(128, 4, starting=starting, p_drop=P_DROP, master_weights=True, backend="cuda").cuda().train()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, p.shape[1] ** -0.5 if p.dim() == 2 else 0.3)
        m.ln_pair.weight.uniform_(0.5, 1.5)
    return m


def _run(m, x, mask, up):
    x = x.clone().requires_grad_(True)
    torch.manual_seed(7)
    out = m(x, mask)
    grads = torch.autograd.grad(out, [x, *m.parameters()], up)
    return [out.detach(), *grads]


def _gold(m, x, mask, up):
    ref = copy.deepcopy(m).double()
    ref.set_backend("pytorch")
    ref.eval()  # the cuda module's own dropout draw is applied here
    torch.manual_seed(7)
    s = m._make_drop_scale(x, P_DROP).double()
    xd = x.double().requires_grad_(True)
    out = xd + s * (ref(xd, mask) - xd)
    return [out.detach(), *torch.autograd.grad(out, [xd, *ref.parameters()], up.double())]


def _rel(a, b):
    return ((a.double() - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30)).item()


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize(("B", "L"), [(1, 128), (2, 128), (1, 256), (1, 384), (1, 512)])
def test_one_launch_matches_two(B: int, L: int, starting: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _module(starting)
    g = torch.Generator(device="cuda").manual_seed(1)
    # rows of very different size, so dy + dx meets every exponent gap of the bf16 add
    size = torch.exp2(torch.randint(-12, 6, (B, L, L, 1), device="cuda", generator=g).float())
    x = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    up = (size * torch.randn(B, L, L, 128, device="cuda", generator=g)).bfloat16()
    mask = torch.rand(B, L, device="cuda", generator=g) > 0.15
    runs = {}
    for one in (False, True):
        monkeypatch.setattr(hs, "TRAIN_HW", one)
        runs[one] = _run(m, x, mask, up)
        again = _run(m, x, mask, up)
        assert all(torch.equal(a, b) for a, b in zip(runs[one], again, strict=True)), f"one launch={one}: not deterministic"
    assert torch.equal(runs[True][0], runs[False][0])
    assert torch.equal(runs[True][1], runs[False][1])
    gold = _gold(m, x, mask, up)
    names = ["out", "pair", *(n for n, _ in m.named_parameters())]
    for n, a, b, r in zip(names, runs[True], runs[False], gold, strict=True):
        new, old = _rel(a, r), _rel(b, r)
        print(f"B{B} L{L} starting={starting} {n:24s} two launches {old:.4e} one launch {new:.4e} one vs two {_rel(a, b.double()):.2e}")
        assert new <= 1.02 * old + 1e-6, n


@pytest.mark.parametrize("starting", [True, False])
def test_graph_replay_matches_eager(starting: bool) -> None:
    m = _module(starting).eval()  # no draw: the replay's inputs are the eager run's
    L = 256
    x = torch.randn(1, L, L, 128, device="cuda", generator=torch.Generator(device="cuda").manual_seed(2)).bfloat16()
    up = torch.randn(1, L, L, 128, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3)).bfloat16()
    eager = [t.clone() for t in _run(m, x, None, up)]
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=side):
        out = _run(m, x, None, up)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(out, eager, strict=True))
