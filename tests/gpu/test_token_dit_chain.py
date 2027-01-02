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


def _train_stack(model: str, n_blocks: int = 4, seed: int = 11) -> TokenDiTStack:
    from foldjet_engine.measure import config as C

    torch.manual_seed(seed)
    stack = TokenDiTStack(model, n_blocks, d_single=768, d_cond=384, d_pair=128, n_head=16, n=2).cuda().float()
    C.randomize(stack, torch.Generator(device="cuda").manual_seed(seed))
    stack = C.cast(stack, "master")  # type: ignore[assignment]
    return stack.train().set_backend("cuda")


def _train_inputs(A: int, L: int, *, shared_cond: bool = True, seed: int = 23):
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    g = torch.Generator(device="cuda").manual_seed(seed)
    single = torch.randn(A, 1, L, 768, generator=g, **kw)
    cond_base = torch.randn(1 if shared_cond else A, 1, L, 384, generator=g, **kw)
    pair = torch.randn(1, L, L, 128, generator=g, **kw)
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    dout = torch.randn(A, 1, L, 768, generator=g, **kw)
    return single, cond_base, pair, mask, dout


def _run_train_stack(stack: TokenDiTStack, single, cond_base, pair, mask, dout, *, shared_cond: bool):
    s = single.detach().clone().requires_grad_(True)
    cb = cond_base.detach().clone().requires_grad_(True)
    c = cb.expand(single.shape[0], -1, -1, -1) if shared_cond else cb
    p = pair.detach().clone().requires_grad_(True)
    stack.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = stack(s, c, p, mask)
    out.backward(dout)
    grads = {"single": s.grad.detach().clone(), "cond": cb.grad.detach().clone(), "pair": p.grad.detach().clone()}
    for n, param in stack.named_parameters():
        if param.requires_grad and param.grad is not None:
            grads[n] = param.grad.detach().clone()
    return out.detach().clone(), grads


def _rel_err(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x.detach().float() - ref.detach().float()).norm() / ref.detach().float().norm().clamp_min(1e-30))


@pytest.mark.skipif(not _h100(), reason="H100 only")
@pytest.mark.parametrize("model", ["protenix", "miniworld"])
@pytest.mark.parametrize("A,L,shared", [(1, 193, False), (8, 384, True), (8, 384, False), (48, 384, True)])
def test_token_dit_train_stack_boundary_fusion_matches_unchained(model: str, A: int, L: int, shared: bool) -> None:
    from foldjet_engine.kernels.integrations import token_dit_train as TT

    stack = _train_stack(model, n_blocks=4, seed=13)
    single, cb, pair, mask, dout = _train_inputs(A, L, shared_cond=shared, seed=29)
    old = TT.TRAIN_CHAIN
    try:
        TT.TRAIN_CHAIN = False
        out_ref, g_ref = _run_train_stack(stack, single, cb, pair, mask, dout, shared_cond=shared)
        TT.TRAIN_CHAIN = True
        out_fused, g_fused = _run_train_stack(stack, single, cb, pair, mask, dout, shared_cond=shared)
    finally:
        TT.TRAIN_CHAIN = old
    assert torch.equal(out_fused, out_ref), "forward output must be bitwise identical"
    assert torch.equal(g_fused["single"], g_ref["single"]), "d_single must be bitwise identical"
    for name, ref in g_ref.items():
        got = g_fused[name]
        assert torch.isfinite(got).all(), name
        if name in ("cond", "pair"):
            assert _rel_err(got, ref) < 5e-3, (name, _rel_err(got, ref))
        else:
            assert torch.equal(got, ref), f"param grad {name} must be bitwise identical"


@pytest.mark.skipif(not _h100(), reason="H100 only")
@pytest.mark.parametrize("A,L,shared", [(1, 384, False), (8, 384, True), (48, 384, True)])
def test_bias_only_train_stack_boundary_fusion_matches_unchained(A: int, L: int, shared: bool) -> None:
    from foldjet_engine.kernels.integrations import bias_only_dit_train as BT

    stack = _train_stack("miniworld_bias_only", n_blocks=4, seed=17)
    single, cb, pair, mask, dout = _train_inputs(A, L, shared_cond=shared, seed=31)
    old = BT.TRAIN_CHAIN
    try:
        BT.TRAIN_CHAIN = False
        out_ref, g_ref = _run_train_stack(stack, single, cb, pair, mask, dout, shared_cond=shared)
        BT.TRAIN_CHAIN = True
        out_fused, g_fused = _run_train_stack(stack, single, cb, pair, mask, dout, shared_cond=shared)
    finally:
        BT.TRAIN_CHAIN = old
    assert _rel_err(out_fused, out_ref) < 5e-3
    for name, ref in g_ref.items():
        got = g_fused[name]
        assert torch.isfinite(got).all(), name
        assert _rel_err(got, ref) < 1e-2, (name, _rel_err(got, ref))


@pytest.mark.skipif(not _h100(), reason="H100 only")
def test_token_dit_train_stack_fp8_all_matches_unchained() -> None:
    from foldjet_engine.kernels.conditioned_transition.cuda import token_dit_fp8_train as F8
    from foldjet_engine.kernels.integrations import token_dit_train as TT

    stack = _train_stack("protenix", n_blocks=4, seed=19)
    single, cb, pair, mask, dout = _train_inputs(8, 256, shared_cond=True, seed=37)
    old_chain = TT.TRAIN_CHAIN
    old_f8 = F8.PLACES, F8.GRAD_E5M2, F8.MIN_ROWS
    F8.PLACES, F8.GRAD_E5M2, F8.MIN_ROWS = F8.parse("all"), False, 0
    try:
        TT.TRAIN_CHAIN = False
        out_ref, g_ref = _run_train_stack(stack, single, cb, pair, mask, dout, shared_cond=True)
        TT.TRAIN_CHAIN = True
        out_fused, g_fused = _run_train_stack(stack, single, cb, pair, mask, dout, shared_cond=True)
    finally:
        TT.TRAIN_CHAIN = old_chain
        F8.PLACES, F8.GRAD_E5M2, F8.MIN_ROWS = old_f8
    assert torch.equal(out_fused, out_ref)
    assert torch.equal(g_fused["single"], g_ref["single"])
    for name, ref in g_ref.items():
        got = g_fused[name]
        assert torch.isfinite(got).all(), name
        if name in ("cond", "pair"):
            assert _rel_err(got, ref) < 5e-3, (name, _rel_err(got, ref))
        elif name.endswith(("transition.to_scale.weight", "transition.to_scale.bias")):
            # res_c_bwd_q8_shared_k sums samples across 4 warps; fused adaln_a_res_c_bwd_shared_k sums in canonical order
            assert _rel_err(got, ref) < 1e-4, (name, _rel_err(got, ref))
        else:
            assert torch.equal(got, ref), f"fp8 param grad {name} must be bitwise identical"


@pytest.mark.skipif(not _h100(), reason="H100 only")
@pytest.mark.parametrize("model", ["protenix", "miniworld_bias_only"])
def test_train_stack_matches_fp64_oracle(model: str) -> None:
    """4-block H100 bf16 fused training stack against an fp64 PyTorch reference oracle."""
    stack = _train_stack(model, n_blocks=4, seed=41)
    single, cb, pair, mask, dout = _train_inputs(4, 128, shared_cond=True, seed=43)
    out_fused, g_fused = _run_train_stack(stack, single, cb, pair, mask, dout, shared_cond=True)

    # Build fp64 reference stack with identical weights
    ref_stack = TokenDiTStack(model, 4, d_single=768, d_cond=384, d_pair=128, n_head=16, n=2, backend="pytorch").cuda().double()
    ref_stack.load_state_dict({k: v.detach().double() for k, v in stack.state_dict().items()})
    s64 = single.detach().double().requires_grad_(True)
    cb64 = cb.detach().double().requires_grad_(True)
    p64 = pair.detach().double().requires_grad_(True)
    out64 = ref_stack(s64, cb64.expand(4, -1, -1, -1), p64, mask)
    out64.backward(dout.double())

    assert _rel_err(out_fused, out64) < 2e-2
    assert _rel_err(g_fused["single"], s64.grad) < 3e-2
    assert _rel_err(g_fused["cond"], cb64.grad) < 3e-2
    assert _rel_err(g_fused["pair"], p64.grad) < 3e-2
    for n, p in ref_stack.named_parameters():
        if p.grad is not None and n in g_fused:
            assert _rel_err(g_fused[n], p.grad) < 3e-2, (n, _rel_err(g_fused[n], p.grad))


@pytest.mark.skipif(not _h100(), reason="H100 only")
@pytest.mark.parametrize("model", ["protenix", "miniworld_bias_only"])
def test_train_stack_under_cuda_graph_matches_eager(model: str) -> None:
    stack = _train_stack(model, n_blocks=4, seed=53)
    single, cb, pair, mask, dout = _train_inputs(8, 256, shared_cond=True, seed=59)
    out_eager, g_eager = _run_train_stack(stack, single, cb, pair, mask, dout, shared_cond=True)

    s = single.detach().clone().requires_grad_(True)
    cb_g = cb.detach().clone().requires_grad_(True)
    p = pair.detach().clone().requires_grad_(True)

    def step():
        stack.zero_grad(set_to_none=False)
        if s.grad is not None:
            s.grad.zero_()
        if cb_g.grad is not None:
            cb_g.grad.zero_()
        if p.grad is not None:
            p.grad.zero_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = stack(s, cb_g.expand(8, -1, -1, -1), p, mask)
        o.backward(dout)
        return o

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = step()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, out_eager)
    assert torch.equal(s.grad, g_eager["single"])
    assert torch.equal(cb_g.grad, g_eager["cond"])
    assert torch.equal(p.grad, g_eager["pair"])
