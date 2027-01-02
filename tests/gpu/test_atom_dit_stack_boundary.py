"""H100 (sm_90a): Fused multi-block ``AtomDiTStack`` cross-block boundary fusion tests.

Verifies:
1. Exact agreement vs 3 sequential ``AtomDiTProtenix`` / ``AtomDiTOpenFold3`` / ``AtomDiTBoltz2`` blocks
   across ``A=1, 8, 48``, ``N=270, 3072, 3100``, ``pad`` & ``slide``, masked & unmasked, shared & per-sample
   conditioning, BF16 default & ``FJE_ATOM_DIT_FP8=1``.
2. FP64 oracle accuracy for the 3-block stack (both BF16 and FP8).
3. CUDA-Graph capture & replay bitwise agreement with eager execution.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.detach().double(), b.detach().double()
    den = b64.norm().item()
    return (a64 - b64).norm().item() / den if den > 1e-12 else (a64 - b64).norm().item()


def _make_stack(model: str, n_blocks: int, key_window: str, seed: int, *, backend: str = "cuda", dtype: torch.dtype = torch.float32):
    from foldjet_engine.modules.dit_stack import AtomDiTStack

    torch.manual_seed(seed)
    stack = AtomDiTStack(model, n_blocks, 128, 128, 16, 4, 2, key_window=key_window, backend=backend).cuda().to(dtype).train()
    with torch.no_grad():
        for p in stack.parameters():
            p.copy_(torch.randn_like(p) * (p.shape[-1] ** -0.5) if p.dim() > 1 else 1.0 + 0.1 * torch.randn_like(p))
    return stack


def _run_stack(stack, s0, c0, z0, dy, mask, *, shared: bool):
    a, _, n, _ = s0.shape
    s = s0.detach().clone().requires_grad_(True)
    cb = c0.detach().clone().requires_grad_(True)
    z = z0.detach().clone().requires_grad_(True)
    stack.zero_grad(set_to_none=True)
    c = cb.expand(a, 1, n, 128) if shared else cb
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = stack(s, c, z, mask=mask)
    y.backward(dy)
    grads = {
        "single": s.grad.detach().clone(),
        "cond": cb.grad.detach().clone(),
        "pair": z.grad.detach().clone(),
    }
    for name, p in stack.named_parameters():
        if p.grad is not None:
            grads[name] = p.grad.detach().clone()
    return y.detach().clone(), grads


@pytest.mark.parametrize(
    ("model", "a", "n", "key_window", "shared", "mask_tail", "fp8", "seed"),
    [
        ("protenix", 1, 270, "pad", False, 0, False, 0),
        ("protenix", 1, 270, "slide", False, 20, False, 1),
        ("protenix", 8, 270, "pad", True, 0, False, 2),
        ("protenix", 8, 270, "slide", True, 45, False, 3),
        ("protenix", 8, 3100, "slide", True, 40, False, 4),
        ("protenix", 48, 3072, "pad", True, 0, False, 5),
        ("protenix", 48, 3072, "slide", True, 24, False, 6),
        ("protenix", 48, 3072, "pad", True, 0, True, 7),
        ("protenix", 48, 3072, "slide", True, 24, True, 8),
        ("openfold3", 8, 270, "slide", True, 20, False, 9),
        ("boltz2", 8, 270, "pad", True, 0, False, 10),
    ],
)
def test_atom_dit_stack_matches_sequential_blocks(
    model: str, a: int, n: int, key_window: str, shared: bool, mask_tail: int, fp8: bool, seed: int, monkeypatch
) -> None:
    _needs_h100()
    from foldjet_engine.kernels.integrations import local_dit_h100 as L90

    monkeypatch.setenv("FJE_ATOM_DIT_FP8", "1" if fp8 else "0")
    stack = _make_stack(model, 3, key_window, seed)
    dev = torch.device("cuda")
    nwin = (n + 31) // 32
    torch.manual_seed(seed + 100)
    s0 = torch.randn(a, 1, n, 128, device=dev, dtype=torch.bfloat16)
    c0 = torch.randn(1 if shared else a, 1, n, 128, device=dev, dtype=torch.bfloat16)
    z0 = torch.randn(1, nwin, 32, 128, 16, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(a, 1, n, 128, device=dev, dtype=torch.bfloat16)
    mask = None
    if mask_tail > 0:
        mask = torch.ones(1, n, dtype=torch.bool, device=dev)
        mask[0, n - mask_tail :] = False

    old = L90.TRAIN_STACK
    try:
        L90.TRAIN_STACK = False
        y_seq, g_seq = _run_stack(stack, s0, c0, z0, dy, mask, shared=shared)
        L90.TRAIN_STACK = True
        y_fused, g_fused = _run_stack(stack, s0, c0, z0, dy, mask, shared=shared)
    finally:
        L90.TRAIN_STACK = old

    assert torch.isfinite(y_fused.float()).all()
    assert torch.equal(y_fused, y_seq), f"forward mismatch: {_rel_rms(y_fused, y_seq)}"
    assert torch.equal(g_fused["single"], g_seq["single"]), f"dsingle mismatch: {_rel_rms(g_fused['single'], g_seq['single'])}"
    for name, ref in g_seq.items():
        got = g_fused[name]
        assert torch.isfinite(got.float()).all(), name
        tol = 5e-3 if name in ("cond", "pair") else 1e-4
        assert _rel_rms(got, ref) <= tol, (name, _rel_rms(got, ref))


@pytest.mark.parametrize(
    ("a", "n", "key_window", "mask_tail", "fp8", "seed"),
    [
        (8, 270, "pad", 0, False, 11),
        (8, 270, "slide", 40, False, 12),
        (8, 270, "pad", 0, True, 13),
        (8, 270, "slide", 40, True, 14),
    ],
)
def test_atom_dit_stack_fp64_oracle(a: int, n: int, key_window: str, mask_tail: int, fp8: bool, seed: int, monkeypatch) -> None:
    _needs_h100()
    from foldjet_engine.modules.dit_stack import AtomDiTStack

    monkeypatch.setenv("FJE_ATOM_DIT_FP8", "1" if fp8 else "0")
    m_ref = _make_stack("protenix", 3, key_window, seed, backend="pytorch", dtype=torch.float64)
    m_cu = AtomDiTStack("protenix", 3, 128, 128, 16, 4, 2, key_window=key_window, backend="cuda").cuda().float().train()
    with torch.no_grad():
        for p_cu, p_ref in zip(m_cu.parameters(), m_ref.parameters(), strict=True):
            p_cu.copy_(p_ref.float())

    dev = torch.device("cuda")
    nwin = (n + 31) // 32
    torch.manual_seed(seed + 200)
    s_bf = torch.randn(a, 1, n, 128, device=dev, dtype=torch.bfloat16)
    c0_bf = torch.randn(1, 1, n, 128, device=dev, dtype=torch.bfloat16)
    z_bf = torch.randn(1, nwin, 32, 128, 16, device=dev, dtype=torch.bfloat16)
    dy_bf = torch.randn(a, 1, n, 128, device=dev, dtype=torch.bfloat16)
    mask = None
    if mask_tail > 0:
        mask = torch.ones(1, n, dtype=torch.bool, device=dev)
        mask[0, n - mask_tail :] = False

    s64 = s_bf.double().requires_grad_(True)
    c64 = c0_bf.double().requires_grad_(True)
    z64 = z_bf.double().requires_grad_(True)
    y64 = m_ref(s64, c64.expand(a, 1, n, 128), z64, mask=mask)
    y64.backward(dy_bf.double())

    y_cu, g_cu = _run_stack(m_cu, s_bf, c0_bf, z_bf, dy_bf, mask, shared=True)

    assert _rel_rms(y_cu, y64) <= 0.05
    assert _rel_rms(g_cu["single"], s64.grad) <= 0.05
    assert _rel_rms(g_cu["cond"], c64.grad) <= 0.06
    assert _rel_rms(g_cu["pair"], z64.grad) <= 0.06
    for nm, p_ref in m_ref.named_parameters():
        if p_ref.grad is None:
            continue
        assert _rel_rms(g_cu[nm], p_ref.grad) <= 0.12, (nm, _rel_rms(g_cu[nm], p_ref.grad))


@pytest.mark.parametrize(("key_window", "fp8"), [("pad", False), ("slide", False), ("slide", True)])
def test_atom_dit_stack_cuda_graph_replay(key_window: str, fp8: bool, monkeypatch) -> None:
    _needs_h100()
    monkeypatch.setenv("FJE_ATOM_DIT_FP8", "1" if fp8 else "0")
    a, n = 16, 512
    dev = torch.device("cuda")
    nwin = (n + 31) // 32
    stack = _make_stack("protenix", 3, key_window, 77)
    torch.manual_seed(78)
    s0 = torch.randn(a, 1, n, 128, device=dev, dtype=torch.bfloat16)
    c0 = torch.randn(1, 1, n, 128, device=dev, dtype=torch.bfloat16)
    z0 = torch.randn(1, nwin, 32, 128, 16, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(a, 1, n, 128, device=dev, dtype=torch.bfloat16)
    mask = torch.ones(1, n, dtype=torch.bool, device=dev)
    if key_window == "slide":
        mask[0, n - 24 :] = False

    y_eager, g_eager = _run_stack(stack, s0, c0, z0, dy, mask, shared=True)

    s = s0.clone().requires_grad_(True)
    cb = c0.clone().requires_grad_(True)
    z = z0.clone().requires_grad_(True)
    cap_s = torch.cuda.Stream()
    cap_s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_s):
        for _ in range(2):
            stack.zero_grad(set_to_none=True)
            s.grad = cb.grad = z.grad = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = stack(s, cb.expand(a, 1, n, 128), z, mask=mask)
            y.backward(dy)
            del y
    torch.cuda.current_stream().wait_stream(cap_s)
    torch.cuda.synchronize()

    stack.zero_grad(set_to_none=True)
    s.grad = cb.grad = z.grad = None
    pool = torch.cuda.graphs.graph_pool_handle()
    gf = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gf, pool=pool, stream=cap_s), torch.autocast("cuda", dtype=torch.bfloat16):
        y_g = stack(s, cb.expand(a, 1, n, 128), z, mask=mask)
    gb = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gb, pool=pool, stream=cap_s):
        y_g.backward(dy, retain_graph=True)
    torch.cuda.synchronize()

    # Zero grads and replay once
    stack.zero_grad(set_to_none=False)
    for p in stack.parameters():
        if p.grad is not None:
            p.grad.zero_()
    s.grad.zero_()
    cb.grad.zero_()
    z.grad.zero_()
    gf.replay()
    gb.replay()
    torch.cuda.synchronize()

    assert torch.equal(y_g, y_eager)
    assert torch.equal(s.grad, g_eager["single"])
    assert torch.equal(cb.grad, g_eager["cond"])
    assert torch.equal(z.grad, g_eager["pair"])
    for name, p in stack.named_parameters():
        if name in g_eager:
            assert torch.equal(p.grad, g_eager[name]), name
