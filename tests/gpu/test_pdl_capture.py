"""``kernels/_pdl.cuh``: programmatic dependent launch is scheduling only.

A chain of PDL-aware kernels (pre-wait weight load, ``griddepcontrol.wait``, ``launch_dependents``) interleaved with cuBLAS and torch ops:

- PDL on == PDL off, bitwise, eager;
- a ``torch.cuda.CUDAGraph`` capture of the chain replays to the eager result, PDL on and off, replayed several times with new inputs;
- the previous op being cuBLAS (the first kernel's predecessor is a matmul, another one follows) is ordinary stream order.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.gpu]

N = 1 << 18


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)


@pytest.fixture(scope="module")
def probe():
    from foldjet_engine.kernels import _pdl
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name="pdl_probe",
        sources=[str(Path(__file__).parent / "_pdl_probe.cu")],
        extra_cuda_cflags=[*host_flags(), "-O3", "-std=c++17", *gencodes("90a"), f"-I{_pdl.INCLUDE}"],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


def _chain(probe, a, b, w, pdl, bad=False):
    """cuBLAS -> PDL kernel -> PDL kernel -> torch op -> PDL kernel -> cuBLAS -> PDL kernel."""
    x = (a @ b).reshape(-1)[:N].contiguous()  # cuBLAS
    y1, y2, y3, y4 = (torch.empty_like(x) for _ in range(4))
    probe.step(x, w, y1, pdl, bad)  # attribute after cuBLAS
    probe.step(y1, w, y2, pdl, bad)  # attribute after a PDL kernel
    z = torch.tanh(y2)  # torch op (ordinary)
    probe.step(z, w, y3, pdl, bad)
    m = (y3.reshape(512, -1)[:, :512] @ b[:512, :512]).reshape(-1)  # cuBLAS again
    m = m.contiguous()[:N] if m.numel() >= N else torch.nn.functional.pad(m, (0, N - m.numel()))
    probe.step(m, w, y4, pdl, bad)
    return y4


def _inputs(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(1024, 512, device="cuda", generator=g) * 0.05
    b = torch.randn(512, 512, device="cuda", generator=g) * 0.05
    w = torch.rand(4096, device="cuda", generator=g) + 0.5
    return a, b, w


@pytest.mark.skipif(not _h100(), reason="Hopper")
def test_pdl_on_equals_off_eager(probe):
    a, b, w = _inputs(0)
    off = _chain(probe, a, b, w, False)
    for _ in range(5):
        torch.testing.assert_close(_chain(probe, a, b, w, True), off, rtol=0, atol=0)


@pytest.mark.skipif(not _h100(), reason="Hopper")
@pytest.mark.parametrize("pdl", [False, True])
def test_graph_replay_equals_eager(probe, pdl):
    a, b, w = _inputs(1)
    _chain(probe, a, b, w, pdl)  # warm
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    sa, sb = a.clone(), b.clone()
    with torch.cuda.graph(g):
        out = _chain(probe, sa, sb, w, pdl)
    for seed in (2, 3, 4):
        na, nb, _ = _inputs(seed)
        sa.copy_(na)
        sb.copy_(nb)
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        ref = _chain(probe, na, nb, w, False)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
