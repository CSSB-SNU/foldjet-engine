"""H100 small-S fused OuterProductMean training (S % 64 == 0 unpadded, Zero-O opm16FusedK forward + opm_bwd_dwo_prescaled backward):
FP64 oracle accuracy across multiple seeds, odd/non-aligned shapes, both normalization orders, pair residual fusion, and CUDA graph replay."""

from __future__ import annotations

import copy

import pytest
import torch

from foldjet_engine.kernels.integrations import opm_train
from foldjet_engine.measure import config as C
from foldjet_engine.modules import OuterProductMean

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 (sm_90)"),
]


def _rel(x: torch.Tensor, gold: torch.Tensor) -> float:
    return float((x.double() - gold).pow(2).mean().sqrt() / gold.pow(2).mean().sqrt().clamp_min(1e-12))


@pytest.mark.parametrize(
    ("depth", "length", "seed", "kw", "with_res"),
    [
        (64, 64, 0, {}, False),
        (64, 384, 1, {}, False),
        (64, 384, 2, {"normalize_before_proj": False, "count_offset": 1e-3}, False),
        (64, 768, 5, {}, True),
        (128, 256, 6, {}, False),
        (64, 128, 3, {}, True),
        (37, 100, 4, {}, False),
    ],
)
def test_opm_fused_train_fp64_and_graph(depth: int, length: int, seed: int, kw: dict, with_res: bool) -> None:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    m = OuterProductMean(64, 128, 32, master_weights=True, **kw).cuda().train()
    C.randomize(m, gen)
    inp = m.make_inputs(length=length, samples=1, depth=depth, dtype=torch.bfloat16, device="cuda", generator=gen)
    x = inp["msa"].detach().clone().requires_grad_(True)
    mask = inp["mask"]
    res = torch.randn((1, length, length, 128), device="cuda", generator=gen).bfloat16().requires_grad_(True) if with_res else None
    dz = torch.randn((1, length, length, 128), device="cuda", generator=gen).bfloat16()

    def run_step(mod, xin, resin, dzin, autocast=True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            z = mod(xin, mask, residual=resin) if resin is not None else mod(xin, mask)
        targets = [xin, *([resin] if resin is not None else []), *mod.parameters()]
        return [z.detach(), *torch.autograd.grad(z, targets, dzin)]

    r64 = copy.deepcopy(m).double()
    r64.set_backend("pytorch")
    gold = run_step(
        r64,
        x.detach().double().requires_grad_(True),
        res.detach().double().requires_grad_(True) if res is not None else None,
        dz.double(),
        autocast=False,
    )

    r16 = copy.deepcopy(m).float()
    r16.set_backend("pytorch")
    ref = run_step(
        r16,
        x.detach().clone().requires_grad_(True),
        res.detach().clone().requires_grad_(True) if res is not None else None,
        dz,
        autocast=True,
    )

    m.set_backend("cuda")
    assert m.unsupported(x, mask) is None
    saved_flag = opm_train.FUSED_TRAIN
    try:
        opm_train.FUSED_TRAIN = True
        eager = [t.clone() for t in run_step(m, x, res, dz, autocast=True)]

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                run_step(m, x, res, dz, autocast=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            held = run_step(m, x, res, dz, autocast=True)
        graph.replay()
        torch.cuda.synchronize()
    finally:
        opm_train.FUSED_TRAIN = saved_flag

    names = ["z", "msa", *(["res"] if with_res else []), *(k for k, _ in m.named_parameters())]
    for name, a, b, r, t in zip(names, eager, held, ref, gold, strict=True):
        assert torch.equal(a, b), f"{name}: graph replay differs from eager"
        assert _rel(a, t) <= max(1.5 * _rel(r, t), 8e-3), (name, _rel(a, t), _rel(r, t))
