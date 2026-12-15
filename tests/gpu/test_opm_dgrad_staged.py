"""The cp.async-staged 128-pair OuterProductMean dgrad (csrc/opm_dgrad_st2.cuh) against the shipped kernel: same bits."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]
needs_h100 = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 (sm_90)")


def _ext(cm, cz, **kw):
    from foldjet_engine.kernels.integrations import opm_train as T

    return T._ext(torch.device("cuda"), native=True, tma=False, cm=cm, cz=cz, **kw)


def _inputs(n, cz):
    g = torch.Generator(device="cuda").manual_seed(n)
    dz = torch.randn(n, n, cz, device="cuda", generator=g).bfloat16()
    norm = (torch.rand(n, n, device="cuda", generator=g) * 5 + 1).float()
    bw = (torch.randn(1024, cz, device="cuda", generator=g) * 0.1).bfloat16()
    return dz, norm, bw


@needs_h100
@pytest.mark.parametrize(("cm", "cz"), [(128, 384), (256, 512)])
@pytest.mark.parametrize("n", [64, 128, 192, 256, 320, 384, 448, 512, 640])
@pytest.mark.parametrize("after", [0, 1])
def test_staged_dgrad_bit_identical(cm, cz, n, after):
    ext = _ext(cm, cz)
    dz, norm, bw = _inputs(n, cz)
    ref = ext.opm_dgrad(dz, norm, bw, n, n, after, 0)
    new = ext.opm_dgrad(dz, norm, bw, n, n, after, 1)
    default = ext.opm_dgrad(dz, norm, bw, n, n, after)  # variant -1: the staged kernel in this build
    for a, b, c in zip(ref, new, default, strict=True):
        assert torch.equal(a, b)
        assert torch.equal(a, c)


@needs_h100
def test_fp8_build_keeps_the_shipped_dgrad():
    ext = _ext(128, 384, fp8=True)
    dz, norm, bw = _inputs(128, 384)
    ref = ext.opm_dgrad(dz, norm, bw, 128, 128, 0, 0)
    default = ext.opm_dgrad(dz, norm, bw, 128, 128, 0)
    for a, b in zip(ref, default, strict=True):
        assert torch.equal(a, b)
    with pytest.raises(RuntimeError):
        ext.opm_dgrad(dz, norm, bw, 128, 128, 0, 1)
