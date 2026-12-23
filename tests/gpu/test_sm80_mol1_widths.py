"""A100 (sm_80) inference at the Mol-1 widths: Transition D 192 / 320 / 448 (``fused_wide_sm80.XWIDTHS``: the LayerNorm row pass of
``transition_xw_sm80.cu``, the wide chain's dual GEMM and its 64-column squeeze) and OuterProductMean d_msa 192 / d_pair 448
(``sm80/ops_x.cu``), with and without a mask and ``count_offset``, against the float64 reference (at least as accurate as the pytorch
backend, or within the fixed bf16 standard 8e-3); Transition training at these widths; an OPM gradient is refused with a reason."""

from __future__ import annotations

import copy

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules import OuterProductMean
from foldjet_engine.modules.transition import Transition

pytestmark = [pytest.mark.gpu, pytest.mark.a100]

FIXED = 8e-3


def _a100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 0)


def _master(module: torch.nn.Module) -> torch.nn.Module:
    module = module.cuda().float()
    C.randomize(module, torch.Generator(device="cuda").manual_seed(0))
    return C.cast(module, "master").eval()


def _err(x: torch.Tensor, gold: torch.Tensor) -> float:
    return float((x.double() - gold).abs().max() / gold.abs().max())


def _check(m: torch.nn.Module, args: tuple) -> None:
    gold_m = copy.deepcopy(m).double()
    gold_m.set_backend("pytorch")
    with torch.no_grad():
        gold = gold_m(*(a.double() if torch.is_tensor(a) and a.is_floating_point() else a for a in args))
    out = {}
    for be in ("pytorch", "cuda"):
        m.set_backend(be)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            assert m.unsupported(*args) is None, m.unsupported(*args)
            out[be] = m(*args)
    e_cuda, e_ref = _err(out["cuda"], gold), _err(out["pytorch"], gold)
    assert bool(torch.isfinite(out["cuda"]).all())
    assert e_cuda <= max(e_ref, FIXED), (e_cuda, e_ref)


@pytest.mark.skipif(not _a100(), reason="A100 (sm_80)")
@pytest.mark.parametrize(("d", "shape"), [(448, (384, 384)), (320, (200, 200)), (192, (256, 96))])  # (ragged rows included)
def test_transition_xw_inference(d: int, shape: tuple[int, int]) -> None:
    m = _master(Transition(d_hidden=d, n=4))
    x = torch.randn(*shape, d, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)).bfloat16()
    _check(m, (x,))


@pytest.mark.skipif(not _a100(), reason="A100 (sm_80)")
@pytest.mark.parametrize(("d", "shape"), [(448, (160, 160)), (320, (130, 130)), (192, (128, 96))])
def test_transition_xw_training(d: int, shape: tuple[int, int]) -> None:
    """Forward + backward at the extra widths: the output and every gradient (x and the parameters, fp32 masters) vs the float64 reference."""
    m = _master(Transition(d_hidden=d, n=4)).train()
    gen = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(*shape, d, device="cuda", generator=gen).bfloat16()
    gout = torch.randn(*shape, d, device="cuda", generator=gen).bfloat16()

    def run(mod, xin, cast):
        mod.zero_grad(set_to_none=True)
        xi = xin.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cast):
            y = mod(xi)
        y.backward(gout.to(y.dtype))
        return [y.detach().double(), xi.grad.double()] + [p.grad.double() for p in mod.parameters()]

    gold_m = copy.deepcopy(m).double()
    gold_m.set_backend("pytorch")
    gold = run(gold_m, x.double(), False)
    out = {}
    for be in ("pytorch", "cuda"):
        m.set_backend(be)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert m.unsupported(x.requires_grad_(True)) is None
        out[be] = run(m, x, True)
    for g, a, r in zip(gold, out["cuda"], out["pytorch"], strict=True):
        assert bool(torch.isfinite(a).all())
        assert _err(a, g) <= max(_err(r, g), FIXED), (_err(a, g), _err(r, g))

@pytest.mark.skipif(not _a100(), reason="A100 (sm_80)")
@pytest.mark.parametrize("count_offset", [None, 1e-3])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(("d_msa", "d_pair", "length"), [(192, 448, 160), (192, 256, 128), (128, 448, 96)])
def test_opm_x_inference(d_msa: int, d_pair: int, length: int, masked: bool, count_offset: float | None) -> None:
    m = _master(OuterProductMean(d_msa, d_pair, 32, normalize_before_proj=False, count_offset=count_offset))
    gen = torch.Generator(device="cuda").manual_seed(2)
    msa = torch.randn(1, 64, length, d_msa, device="cuda", generator=gen).bfloat16()
    mask = None
    if masked:
        mask = torch.rand(1, 64, length, device="cuda", generator=gen) > 0.2
        mask[..., -7:] = False  # padded tokens
    _check(m, (msa, mask))


@pytest.mark.skipif(not _a100(), reason="A100 (sm_80)")
@pytest.mark.parametrize("count_offset", [None, 1e-3])
@pytest.mark.parametrize(("d_msa", "d_pair", "length"), [(192, 448, 96), (192, 256, 64), (128, 448, 64)])
def test_opm_x_training(d_msa: int, d_pair: int, length: int, count_offset: float | None) -> None:
    """Forward + backward at the extra widths (masked, padded tokens included): the output and every gradient vs the float64 reference."""
    m = _master(OuterProductMean(d_msa, d_pair, 32, normalize_before_proj=False, count_offset=count_offset)).train()
    gen = torch.Generator(device="cuda").manual_seed(4)
    msa = torch.randn(1, 64, length, d_msa, device="cuda", generator=gen).bfloat16()
    mask = torch.rand(1, 64, length, device="cuda", generator=gen) > 0.2
    mask[..., -5:] = False
    gout = torch.randn(1, length, length, d_pair, device="cuda", generator=gen).bfloat16()

    def run(mod, x, cast):
        mod.zero_grad(set_to_none=True)
        xi = x.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cast):
            y = mod(xi, mask)
        y.backward(gout.to(y.dtype))
        return [y.detach().double(), xi.grad.double()] + [p.grad.double() for p in mod.parameters()]

    gold_m = copy.deepcopy(m).double()
    gold_m.set_backend("pytorch")
    gold = run(gold_m, msa.double(), False)
    out = {}
    for be in ("pytorch", "cuda"):
        m.set_backend(be)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert m.unsupported(msa.detach().requires_grad_(True), mask) is None
        out[be] = run(m, msa, True)
    for g, a, r in zip(gold, out["cuda"], out["pytorch"], strict=True):
        assert bool(torch.isfinite(a).all())
        assert _err(a, g) <= max(_err(r, g), FIXED), (_err(a, g), _err(r, g))
