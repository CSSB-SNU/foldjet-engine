"""Programmatic dependent launch in the H100 bf16 token DiT step (``kernels/_pdl.cuh``; ``conditioned_transition.cuda._PDL``).

PDL is scheduling only: a stack of blocks run with every launch ordinary (``_PDL = False``, ``FOLDJET_ENGINE_H100_PDL=0``) and with the row
passes, the SwiGLU GEMM and the attention core launched as programmatic dependents gives the SAME BITS, eager and as a CUDA-graph replay,
at one, five and 48 samples, L 128 .. 768. The step's other kernels (cuBLAS GEMMs, torch ops) are ordinary launches: the PDL kernel after
them just sees an ordinary stream predecessor (``tests/gpu/test_pdl_capture.py`` runs that on a probe extension).
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]

NB = 3


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _stack(model: str, dc: int, dp: int, L: int, A: int):
    from foldjet_engine.modules import TokenDiT

    torch.manual_seed(0)
    blocks = []
    for _ in range(NB):
        b = TokenDiT(model, 768, dc, dp, 16, 2)
        for p in b.parameters():
            torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else torch.nn.init.normal_(p, mean=0.3, std=0.2)
        b = b.float().cuda().eval().requires_grad_(False)
        b.set_backend("cuda")
        blocks.append(b)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(A, 1, L, 768, device="cuda", generator=g).bfloat16()
    c = (torch.randn(1, 1, L, dc, device="cuda", generator=g) * 2 + 0.7).bfloat16()
    pair = torch.randn(1, L, L, dp, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, device="cuda", dtype=torch.bool)
    mask[0, -7:] = False
    return blocks, x, c, pair, mask


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) path")
@pytest.mark.parametrize(("model", "dc", "dp"), [("protenix", 384, 128), ("boltz2", 768, 128)])
@pytest.mark.parametrize(("A", "L"), [(1, 128), (5, 128), (5, 256), (48, 128), (5, 384), (48, 512), (5, 768), (1, 768)])
def test_pdl_on_equals_off_eager_and_graph(model, dc, dp, A, L):
    from foldjet_engine.capture import static_inputs, static_weights
    from foldjet_engine.kernels.conditioned_transition import cuda as C

    blocks, x, c, pair, mask = _stack(model, dc, dp, L, A)
    x_buf = x.clone()

    def stack():
        h = x_buf
        cnd = c.expand(A, 1, L, dc)
        for b in blocks:
            h = b(h, cnd, pair, mask)
        return h

    saved = C._PDL
    try:
        with torch.no_grad(), static_weights(), static_inputs():
            C._PDL = False
            off = stack().clone()
            C._PDL = True
            on = stack().clone()
            assert torch.isfinite(on.float()).all()
            assert torch.equal(on, off), float((on.float() - off.float()).abs().max())
            graphs = {}
            for mode in (False, True):
                C._PDL = mode
                stack()
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    stack()
                torch.cuda.current_stream().wait_stream(side)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    out = stack()
                graphs[mode] = (gr, out)
            for mode, (gr, out) in graphs.items():
                for _ in range(3):
                    gr.replay()
                torch.cuda.synchronize()
                assert torch.equal(out, off), (mode, float((out.float() - off.float()).abs().max()))
    finally:
        C._PDL = saved
