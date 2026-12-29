"""H100 atom DiT forward post kernel: the one-warpgroup and two-warpgroup builds (``sm90_atom.post_warps``) write the same bits, and the
choice follows the wave count (two warpgroups only where they make fewer waves of CTAs: a step's 27 k atoms, not 1 - 2 k)."""

from __future__ import annotations

import typing

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules import atom_dit as ad

pytestmark = [pytest.mark.gpu]


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


@pytest.mark.skipif(not _h100(), reason="H100 only")
def test_post_warps_by_wave_count() -> None:
    from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as sa

    sm = torch.cuda.get_device_properties(0).multi_processor_count
    wave = 2 * sm
    for tf32 in (False, True):
        assert sa.post_warps(1024, tf32, 0) == sa.NWARP
        assert sa.post_warps(8192, tf32, 0) == sa.NWARP
        assert sa.post_warps(wave * 64, tf32, 0) == sa.NWARP  # exactly one wave of one-warpgroup CTAs
        big = wave * 64 * 3 // 2  # 1.5 waves of 4-warp CTAs: one wave of 8-warp CTAs
        big -= big % 128
        assert sa.post_warps(big, tf32, 0) == 8
        assert sa.post_warps(big + 64, tf32, 0) == sa.NWARP  # not whole 128-row tiles


@pytest.mark.skipif(not _h100(), reason="H100 only")
@pytest.mark.parametrize("cls", ["AtomDiTBoltz2", "AtomDiTProtenix"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("length", [1024, 32768 // 2])
def test_post_builds_bitwise_equal(cls: str, dtype: torch.dtype, length: int) -> None:
    from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as sa

    m = getattr(ad, cls)().cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(0))
    m = typing.cast("ad._LocalAtomDiT", m.eval())
    if dtype is torch.bfloat16:
        m = typing.cast("ad._LocalAtomDiT", m.bfloat16())
    inputs = m.make_inputs(
        length=length, samples=1, depth=None, dtype=dtype, device=torch.device("cuda"), generator=torch.Generator("cuda").manual_seed(0)
    )
    m.set_backend("cuda")
    why = m.unsupported(**inputs)
    if why is not None:
        pytest.skip(f"cuda refuses: {why}")
    outs = []
    real = sa.post_warps
    try:
        for nw in (4, 8):
            sa.post_warps = lambda M, tf32, dev, _nw=nw: _nw if M % (_nw * 16) == 0 else 4
            sa.kernel.cache_clear()
            with torch.no_grad():
                outs.append(m(inputs["single"], inputs["cond"], inputs["pair"], inputs["mask"]).clone())
    finally:
        sa.post_warps = real
        sa.kernel.cache_clear()
    assert torch.equal(outs[0], outs[1])
