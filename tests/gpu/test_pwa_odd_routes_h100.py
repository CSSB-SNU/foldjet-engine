"""MSAPairWeightedAveraging inference on H100 at the odd multiples of 64 (192 / 320 / 448): the 4-warp pair softmax (pair3.cu), the routes of N 192 and
N 448 and the measured cuBLASLt configurations of the contraction at N 448 (pwa_lt). The pair kernel and the configurations are bit-identical to what
they replace. Training is not covered: it runs on 128-multiple buckets."""

from __future__ import annotations

import typing

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules.msa import MSAPairWeightedAveraging

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 (sm_90)"),
]


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


@pytest.mark.parametrize("length", [64, 192, 320, 448])
def test_pair_softmax_four_warps_is_bit_identical(length: int) -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k(True)["pair3"]
    g = _gen()
    z = torch.randn(length, length, 128, device="cuda", generator=g).bfloat16()
    keep = torch.rand(length, device="cuda", generator=g) > 0.2
    keep[0] = True
    mask = keep.bfloat16()[None].expand(length, length).contiguous()
    lnw = torch.rand(128, device="cuda", generator=g) + 0.5
    wb = (torch.randn(8, 128, device="cuda", generator=g) * 0.1).bfloat16()
    assert torch.equal(k.pair_fwd3(z, mask, lnw, 1e-5, wb, -1, True), k.pair_fwd3(z, mask, lnw, 1e-5, wb))


def test_wide_pair_448_configuration_is_bit_identical() -> None:
    from foldjet_engine.kernels.integrations import pwa_wide as W

    n, g = 448, _gen()
    z = torch.randn(n, n, 256, device="cuda", generator=g).bfloat16()
    mask = (torch.rand(n, device="cuda", generator=g) > 0.2).bfloat16()
    args = (z, mask, torch.rand(256, device="cuda", generator=g) + 0.5, torch.zeros(256, device="cuda"), 1e-5, (torch.randn(8, 256, device="cuda", generator=g) * 0.1).bfloat16())
    assert W._pair(256, n) is not W._pair(256)
    assert torch.equal(W._pair(256, n).pair_fwd3(*args), W._pair(256).pair_fwd3(*args))


@pytest.mark.parametrize("sc", [8192, 12288, 16384, 32768, 65536])
def test_lt_configurations_at_448_are_bit_identical(sc: int) -> None:
    from foldjet_engine.kernels.integrations import pwa_lt as L

    n, g = 448, _gen()
    w = torch.softmax(torch.randn(8, n, n, device="cuda", generator=g), -1).bfloat16()
    v = torch.randn(8, n, sc, device="cuda", generator=g).bfloat16()
    assert torch.equal(L.bmm(w, v), torch.bmm(w, v))
    assert [plan is not None for key, plan in L._plans.items() if key[2:4] == (n, sc)] == [True]  # the configuration ran: no fallback to torch.bmm


def test_routes() -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k(True)
    assert P._split_inference(512, 6) and P._split_inference(448, 1024) and P._split_inference(448, 2048)
    assert not P._split_inference(448, 512) and not P._split_inference(384, 1024) and not P._split_inference(320, 1024)
    assert not P._split_contraction(448)  # training keeps its routes
    assert P._native64(k, 192, 512) and not P._native64(k, 192, 384)
    assert P._native64(k, 320, 384) and P._native64(k, 448, 512) and not P._native64(k, 448, 1024)
    assert P._gate64(k, 448, 1024) and not P._gate64(k, 320, 1024) and not P._gate64(k, 448, 512)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12))


@pytest.mark.parametrize(
    "length,depth,d_msa,d_pair,d_hidden",
    [(192, 512, 64, 128, 32), (320, 384, 64, 128, 32), (448, 384, 64, 128, 32), (448, 1024, 64, 128, 32), (448, 1024, 64, 256, 32), (448, 1024, 128, 256, 8), (448, 1024, 128, 256, 16)],
)
def test_module_inference_on_the_new_routes_matches_pytorch(length: int, depth: int, d_msa: int, d_pair: int, d_hidden: int) -> None:
    module: typing.Any = MSAPairWeightedAveraging(d_msa=d_msa, d_pair=d_pair, n_head=8, d_hidden=d_hidden, p_drop=0.0).cuda().float()
    C.randomize(module, _gen())
    m: typing.Any = C.cast(module, "master")
    m.eval()
    inp = m.make_inputs(length=length, samples=1, depth=depth, dtype=torch.bfloat16, device="cuda", generator=_gen(1))
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for backend in ("cuda", "pytorch"):
            m.set_backend(backend)
            if backend == "cuda":
                assert m.unsupported(**inp) is None
            out[backend] = m(**inp)
    assert torch.isfinite(out["cuda"].float()).all() and _rel(out["cuda"], out["pytorch"]) < 0.02
