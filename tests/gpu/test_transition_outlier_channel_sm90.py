"""H100 ``Transition`` (d 384, n 4: the trunk single track) on the activations that cost Mol-1's 1UBQ fold its pLDDT: the ``cuda`` backend
must be as accurate as the ``pytorch`` backend against the float64 gold, measured on the transition's UPDATE ``y - x`` (the residual would
hide an error in it), and exact where the module is numerically dead.

What the Mol-1 fold showed (H100, engine 1.0.3, captured inputs of the 48 trunk single transitions, 10 recycles):

* 45 of the 48 modules are numerically dead (LayerNorm gamma ~1e-29 .. 1e-8): both backends return ``x`` exactly, also on the trunk single
  of rms 6.6e4 the late blocks carry. The large-magnitude inputs are not where the backends differ.
* One module (trunk pairformer block 35) makes that rms: one input channel is an outlier (|x| ~ 44 against ~0.8 elsewhere; LayerNorm z ~
  19.55 = sqrt(D) saturated) with gamma 7.6 where every other channel has ~0.03, so its LayerNorm output (~149) carries 99.98 % of the
  expand GEMMs and the update (rms 6.6e4) is quadratic in it. Rounding that one LayerNorm output to bf16 (ulp 1 at 149) is the error that
  moves the fold: fp64 math 92.4 pLDDT, the release's fp32 92.3, the engine ``cuda`` backend on fp32 activations 92.4, every bf16 route
  between 74 and 88 (``pytorch`` 87.6, ``cuda`` 74.3, fp64 math with only the LayerNorm output rounded to bf16 79.7). Per module the bf16
  ``cuda`` update error (3.85e-3 of the fp64 update's norm) equals the ``pytorch`` backend's (3.90e-3): no kernel defect, a bf16 limit.

The synthetic cases reproduce those three regimes: ``outlier`` (block 35's structure), ``large_mean`` (rms ~6e4 with |row mean| >> row std:
a single-pass variance would cancel catastrophically) and ``dead`` (gamma 1e-29 on a 6e4 input: the output must be ``x`` bit for bit).
"""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.modules.transition import Transition

pytestmark = [pytest.mark.gpu]

needs_h100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90) Transition kernels"
)

D, N = 384, 4


def _module(regime: str, gen: torch.Generator) -> Transition:
    m = Transition(D, N, master_weights=True).cuda().eval()
    with torch.no_grad():
        for w in (m.expand_a.weight, m.expand_b.weight, m.squeeze.weight):
            w.copy_(torch.randn(w.shape, device="cuda", generator=gen) * w.shape[1] ** -0.5)
        if regime == "dead":
            m.ln_in.weight.copy_(torch.randn(D, device="cuda", generator=gen) * 1e-29)
            m.ln_in.bias.copy_(torch.randn(D, device="cuda", generator=gen) * 1e-30)
            for w in (m.expand_a.weight, m.expand_b.weight, m.squeeze.weight):
                w.mul_(1e-29)
        else:
            m.ln_in.weight.copy_(0.03 * torch.randn(D, device="cuda", generator=gen))
            m.ln_in.bias.copy_(0.01 * torch.randn(D, device="cuda", generator=gen))
            if regime == "outlier":
                m.ln_in.weight[25] = 7.6163
                m.ln_in.bias[25] = 0.3873
    return m


def _input(regime: str, rows: int, gen: torch.Generator) -> torch.Tensor:
    x = torch.randn(1, rows, D, device="cuda", generator=gen)
    if regime == "outlier":
        x = 0.8 * x
        x[..., 25] = 44.0 + torch.randn(1, rows, device="cuda", generator=gen)
    elif regime == "large_mean":
        x = 1e5 + 6e4 * x / 10  # |row mean| 1e5 against a row std of 6e3
    else:  # dead
        x = 6.6e4 * x
    return x.to(torch.bfloat16)


@torch.no_grad()
def _gold(m: Transition, x: torch.Tensor) -> torch.Tensor:
    xd = x.double()
    h = torch.nn.functional.layer_norm(xd, (D,), m.ln_in.weight.double(), m.ln_in.bias.double(), m.ln_in.eps)
    a, b = h @ m.expand_a.weight.double().t(), h @ m.expand_b.weight.double().t()
    return xd + (torch.nn.functional.silu(a) * b) @ m.squeeze.weight.double().t()


def _run(m: Transition, backend: str, x: torch.Tensor) -> torch.Tensor:
    m.set_backend(backend)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return m(x.clone())


@needs_h100
@pytest.mark.parametrize("rows", [76, 128, 1000])
@pytest.mark.parametrize("regime", ["outlier", "large_mean"])
def test_update_error_within_pytorch(regime: str, rows: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(rows)
    m = _module(regime, gen)
    x = _input(regime, rows, gen)
    m.set_backend("cuda")
    assert m.unsupported(x) is None, m.unsupported(x)
    gold = _gold(m, x)
    d64 = gold - x.double()
    errs = {}
    for be in ("pytorch", "cuda"):
        y = _run(m, be, x)
        assert torch.isfinite(y).all(), be
        d = y.double() - x.double()
        errs[be] = (float((d - d64).norm() / d64.norm()), float((d - d64).abs().max() / d64.abs().max()))
    # the engine accuracy standard: within the pytorch backend's own error (a margin for the bf16 output rounding of other rows)
    assert errs["cuda"][0] <= 1.25 * errs["pytorch"][0] + 1e-4, errs
    assert errs["cuda"][1] <= 1.5 * errs["pytorch"][1] + 1e-3, errs


@needs_h100
@pytest.mark.parametrize("rows", [76, 128])
def test_dead_module_is_exact_identity(rows: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(7)
    m = _module("dead", gen)
    x = _input("dead", rows, gen)
    for be in ("pytorch", "cuda"):
        assert torch.equal(_run(m, be, x), x), be


@needs_h100
def test_outlier_fp32_activations_match_gold() -> None:
    """The remedy for a model whose fold is this sensitive: the same module on fp32 activations (the cuda backend's IEEE fp32 chain with
    TF32 off) is accurate to fp32 on the update; bf16 cannot be (the LayerNorm output of the outlier channel alone is off by up to 2^-9)."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    m = _module("outlier", gen)
    x = _input("outlier", 128, gen).float()
    m.set_backend("cuda")
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.no_grad():
            y = m(x.clone())
    finally:
        torch.set_float32_matmul_precision(old)
    d64 = _gold(m, x) - x.double()
    d = y.double() - x.double()
    assert float((d - d64).norm() / d64.norm()) < 1e-5
