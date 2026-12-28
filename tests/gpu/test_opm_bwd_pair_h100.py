"""The H100 OuterProductMean training route: ``opm_bwd_pair`` (dO + dWo + dbo in one kernel, d_pair 128) against the two kernels it replaces and
fp64, the grouped product through a named cuBLASLt algorithm against torch.mm, and the module step (graph replay == eager; gradients vs fp64)."""

from __future__ import annotations

import copy

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 (sm_90)"),
]


def _rel(x: torch.Tensor, gold: torch.Tensor) -> float:
    return float((x.double() - gold).pow(2).mean().sqrt() / gold.pow(2).mean().sqrt())


@pytest.mark.parametrize("length", [64, 128, 192, 256, 384])
@pytest.mark.parametrize("after", [0, 1])
def test_pair_kernel(length: int, after: int) -> None:
    from foldjet_engine.kernels.integrations import opm_train

    ext = opm_train._ext(torch.device("cuda"), native=True)
    g = torch.Generator(device="cuda").manual_seed(length)
    n, bf = length, torch.bfloat16
    dz = torch.randn(n, n, 128, device="cuda", generator=g).to(bf)
    norm = torch.randint(1, 1024, (n, n), device="cuda", generator=g).float()
    wot = (torch.randn(1024, 128, device="cuda", generator=g) * 0.03).to(bf)
    o = (torch.randn(n * 32, n * 32, device="cuda", generator=g) * 30).to(bf)
    dO, dWo, dbo = ext.opm_bwd_pair(dz, norm, wot, o, n, n, after)
    dO0, dzp, dbo0 = ext.opm_dgrad(dz, norm, wot, n, n, after)
    dWo0 = ext.opm_dwo(dzp, o, n, n)
    assert torch.equal(dO, dO0)
    q = dzp.double().view(n * n, 128)
    gold = q.t() @ o.double().view(n, 32, n, 32).permute(0, 2, 1, 3).reshape(n * n, 1024)
    raw = (dz.double() / norm.double()[..., None] if after else dz.double()).sum((0, 1))
    # fp32 sums of bf16 products: far below the rounding of the operands (2 ** -9)
    assert _rel(dWo, gold) < 5e-5
    assert _rel(dWo0, gold) < 5e-5
    assert _rel(dbo, raw) < 1e-5
    assert _rel(dbo0, raw) < 1e-5


def test_named_products_are_torch_mm() -> None:
    from foldjet_engine.kernels.integrations import opm_train

    g = torch.Generator(device="cuda").manual_seed(0)
    lt = opm_train._lt_ext()
    for kind, n, s in opm_train._LT_CFG:
        assert kind == "o"
        a2, bt = (torch.randn(n * 32, s, device="cuda", generator=g).bfloat16() for _ in range(2))
        out = torch.empty(n * 32, n * 32, device="cuda", dtype=torch.bfloat16)
        assert lt.opm_lt_cfg_mm(a2, bt.t(), out, list(opm_train._LT_CFG[kind, n, s])), (n, s)
        assert torch.equal(out, torch.mm(a2, bt.t())), (n, s)
    assert not lt.opm_lt_cfg_mm(a2, bt.t(), out, [1, 2, 3, 4, 5, 6])  # not offered: refused, nothing launched


@pytest.mark.parametrize(
    ("d_msa", "d_pair", "length", "depth", "kw"),
    [
        (64, 128, 128, 1024, {}),
        (64, 128, 256, 384, {}),
        (64, 128, 128, 512, {"normalize_before_proj": False, "count_offset": 1e-3}),
        (64, 128, 128, 1024, {"projection_bias": True}),
        (128, 256, 128, 512, {}),
        (256, 512, 128, 1024, {}),
    ],
)
def test_module_step(d_msa: int, d_pair: int, length: int, depth: int, kw: dict) -> None:
    from foldjet_engine.measure import config as C
    from foldjet_engine.modules import OuterProductMean

    gen = torch.Generator(device="cuda").manual_seed(1)
    m = OuterProductMean(d_msa, d_pair, 32, **kw).cuda()
    C.randomize(m, gen)
    inp = m.make_inputs(length=length, samples=1, depth=depth, dtype=torch.bfloat16, device="cuda", generator=gen)
    x = inp["msa"].detach().clone().requires_grad_(True)
    dz = torch.randn((1, length, length, d_pair), device="cuda", generator=gen).bfloat16()

    def step(mod, x, dz, autocast=True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            z = mod(x, inp["mask"])
        return [z.detach(), *torch.autograd.grad(z, [x, *mod.parameters()], dz)]

    def reference(dtype):
        r = copy.deepcopy(m).to(dtype)
        r.set_backend("pytorch")
        y = x.detach().to(dtype if dtype == torch.float64 else x.dtype).requires_grad_(True)
        return step(r, y, dz.to(dtype if dtype == torch.float64 else dz.dtype), dtype != torch.float64)

    gold, ref = reference(torch.float64), reference(torch.float32)
    m.set_backend("cuda")
    assert m.unsupported(x, inp["mask"]) is None
    eager = [t.clone() for t in step(m, x, dz)]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            step(m, x, dz)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        held = step(m, x, dz)
    graph.replay()
    torch.cuda.synchronize()
    names = ["z", "msa", *(k for k, _ in m.named_parameters())]
    for name, a, b, r, t in zip(names, eager, held, ref, gold, strict=True):
        assert torch.equal(a, b), f"{name}: graph replay differs from eager"
        assert _rel(a, t) <= max(1.5 * _rel(r, t), 8e-3), (name, _rel(a, t), _rel(r, t))
