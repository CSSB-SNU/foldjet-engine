"""The H100 wgmma + TMA d_pair 448 OuterProductMean epilogue (outer_product_mean/cuda/sm80/ops_x_wgmma.cu) against the mma.sync kernel it replaces and fp64."""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.kernels.outer_product_mean.cuda import sm80

pytestmark = [pytest.mark.gpu]
needs_h100 = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 (sm_90)")


@needs_h100
@pytest.mark.parametrize("length", [64, 128, 192, 320])
@pytest.mark.parametrize("norm_first", [True, False])
@pytest.mark.parametrize("residual", [False, True])
def test_wgmma_epilogue_bit_identical_and_accurate(length, norm_first, residual):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(length)
    o = torch.randn(32 * length, 32 * length, device=dev, generator=g).bfloat16()
    norm = (torch.rand(length, length, device=dev, generator=g) * 7 + 1).float()
    wo = (torch.randn(448, 1024, device=dev, generator=g) * 0.05).bfloat16()
    bias = torch.randn(448, device=dev, generator=g).float()
    res = torch.randn(length, length, 448, device=dev, generator=g).bfloat16() if residual else None
    saved = sm80.X_EPILOGUE_VARIANT
    try:
        out = {}
        for v in (2, 7):
            sm80.X_EPILOGUE_VARIANT = v
            out[v] = sm80.epilogue(o, norm, 1.0, wo, bias, res, norm_first)
    finally:
        sm80.X_EPILOGUE_VARIANT = saved
    assert torch.equal(out[7], out[2])
    # fp64 reference: out = (sum_k O[(i, c), (j, e)] Wo[:, (c, e)]) / n (+ bias), the pair residual added after the bf16 rounding
    pair = o.double().reshape(length, 32, length, 32).permute(0, 2, 1, 3).reshape(length * length, 1024)
    acc = pair @ wo.double().t()
    n = norm.double().reshape(-1, 1)
    ref = acc / n + bias.double() if norm_first else (acc + bias.double()) / n
    ref = ref.reshape(length, length, 448)
    if residual:
        ref = ref + res.double()
    rms = float((out[7].double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
    assert rms < 1e-2, rms
