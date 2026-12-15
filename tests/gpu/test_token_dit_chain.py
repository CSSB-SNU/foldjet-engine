"""The chained row pass of ``TokenDiTStack`` on H100 (``conditioned_transition.cuda.chained``).

A bf16 inference stack hands each block's output pass (``resgate_out_cf``) to the next block's first row pass (``adaln_in_cf``): one kernel,
``resgate_out_adaln_in_cf``. It does the same fp32 operations in the same order and rounds the block output to bf16 before the LayerNorm reads
it, so the stack's result is the unchained stack's, bit for bit -- eager and under a CUDA graph -- and no deferred pass outlives the call.
"""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.kernels.conditioned_transition import cuda as ct
from foldjet_engine.modules.dit_stack import TokenDiTStack

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

A, L, BLOCKS = 3, 256, 4


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _stack() -> TokenDiTStack:
    torch.manual_seed(5)
    stack = TokenDiTStack("boltz2", BLOCKS, 768, 768, 128, 16, backend="cuda").cuda().to(torch.bfloat16).eval()
    for p in stack.parameters():
        if p.ndim > 1:
            torch.nn.init.normal_(p, std=p.shape[1] ** -0.5)
    return stack


def _inputs():
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    g = torch.Generator(device="cuda").manual_seed(2)
    single = torch.randn(A, 1, L, 768, generator=g, **kw)
    cond = torch.randn(1, 1, L, 768, generator=g, **kw)
    pair = torch.randn(1, L, L, 128, generator=g, **kw)
    return single, cond, pair, torch.ones(1, L, dtype=torch.bool, device="cuda")


@pytest.mark.skipif(not _h100(), reason="H100 only")
def test_chained_stack_is_the_unchained_stack_bitwise() -> None:
    stack, args = _stack(), _inputs()
    with torch.no_grad():
        ct.CHAIN = True
        try:
            chained = stack(*args)
            ct.CHAIN = False
            plain = stack(*args)
        finally:
            ct.CHAIN = True
    assert ct._CHAIN["pending"] is None
    assert torch.equal(chained, plain)


@pytest.mark.skipif(not _h100(), reason="H100 only")
def test_chained_stack_under_a_cuda_graph_replays_the_eager_result() -> None:
    stack, args = _stack(), _inputs()
    with torch.no_grad():
        eager = stack(*args)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                stack(*args)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = stack(*args)
        graph.replay()
        torch.cuda.synchronize()
    assert ct._CHAIN["pending"] is None
    assert torch.equal(out, eager)


@pytest.mark.skipif(not _h100(), reason="H100 only")
def test_a_block_called_alone_after_a_chained_stack_sees_no_pending_pass() -> None:
    stack, args = _stack(), _inputs()
    with torch.no_grad():
        stack(*args)
        assert ct._CHAIN["pending"] is None
        single, cond, pair, mask = args
        one = stack.blocks[0](single, cond, pair, mask)
        assert ct._CHAIN["pending"] is None
        assert torch.isfinite(one).all()
