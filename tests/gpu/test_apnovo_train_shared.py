"""AlphaProtein-Novo training ops with a parameter (or a modulation slot) used in more than one place.

The weight gradient of a Dense runs on a side stream and the residual gradient is handed over through a stash; a parameter used by two layers receives two weight
gradients that autograd adds on the main stream, so the second must be complete when it is read. Every case: the gradients against float64 autograd, and 12
repeats bit-identical (a missing dependency shows as a run-to-run difference or as uninitialised memory)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.gpu

RUNS = 12


def _rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    a, ref = a.detach(), ref.detach()
    return float((a.double() - ref.double()).pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt().clamp_min(1e-12))


def _run(fn, leaves, graph: bool):
    """Gradients of ``fn(*leaves).square().sum()`` w.r.t. the leaves (eager or captured in a CUDA graph with forward and backward inside)."""

    def once():
        for x in leaves:
            x.grad = None
        out = fn(*leaves)
        (out.square().sum() * 1e-6).backward()
        return [x.grad for x in leaves]

    if not graph:
        return [g.clone() for g in once()]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        once()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        grads = once()
    g.replay()
    torch.cuda.synchronize()
    return [x.clone() for x in grads]


def _check(fn, ref_fn, leaves, graph: bool) -> None:
    from foldjet_engine.kernels.apnovo_step import train_ops

    assert train_ops.usable(leaves[0])
    first = None
    for i in range(RUNS):
        got = _run(fn, leaves, graph)
        torch.cuda.synchronize()
        if first is None:
            first = got
        else:
            for a, b in zip(got, first, strict=True):
                assert torch.equal(a, b), f"run {i} differs from run 0 (race): max|d|={(a - b).abs().max().item():.3e}"
    ref = [x.detach().double().requires_grad_() for x in leaves]
    (ref_fn(*ref).square().sum() * 1e-6).backward()
    for k, (a, r) in enumerate(zip(first, ref, strict=True)):
        assert torch.isfinite(a).all()
        assert _rms(a, r.grad) < 3e-3, f"leaf {k}: relative rms {_rms(a, r.grad):.2e}"


@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("uses", [2, 3])
def test_dense_weight_used_twice(graph, uses):
    """One weight and bias applied ``uses`` times in a chain (and once more on the input itself)."""
    from foldjet_engine.kernels.apnovo_step import train_ops

    g = torch.Generator(device="cuda").manual_seed(0)
    rows, c = 32768, 512
    x = torch.randn(rows, c, device="cuda", generator=g).requires_grad_()
    w = (torch.randn(c, c, device="cuda", generator=g) / c**0.5).requires_grad_()
    b = torch.randn(c, device="cuda", generator=g).requires_grad_()

    def mine(x, w, b):
        for _ in range(uses):
            x = torch.tanh(train_ops.dense(x, w, b))
        return x + train_ops.dense(x, w, b)

    def ref(x, w, b):
        for _ in range(uses):
            x = torch.tanh(F.linear(x, w.t(), b))
        return x + F.linear(x, w.t(), b)

    _check(mine, ref, [x, w, b], graph)


@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
def test_dense_weight_shared_with_another_branch(graph):
    """The same weight in two parallel branches whose gradients meet in a sum (the accumulation then reads the second weight gradient at once)."""
    from foldjet_engine.kernels.apnovo_step import train_ops

    g = torch.Generator(device="cuda").manual_seed(1)
    rows, c = 32768, 512
    x1 = torch.randn(rows, c, device="cuda", generator=g).requires_grad_()
    x2 = torch.randn(rows, c, device="cuda", generator=g).requires_grad_()
    w = (torch.randn(c, c, device="cuda", generator=g) / c**0.5).requires_grad_()

    def mine(x1, x2, w):
        return train_ops.dense(x1, w, None) * train_ops.dense(x2, w, None)

    def ref(x1, x2, w):
        return F.linear(x1, w.t()) * F.linear(x2, w.t())

    _check(mine, ref, [x1, x2, w], graph)


@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
def test_modulation_slot_and_stash_used_twice(graph):
    """One adaptive LayerNorm (one modulation slot of a bank, its folded weights) applied twice with residual stashes, one Dense weight shared by both calls."""
    from foldjet_engine.kernels.apnovo_step import train_ops

    g = torch.Generator(device="cuda").manual_seed(2)
    rows, c, k = 4096, 128, 64
    cond = torch.randn(rows, k, device="cuda", generator=g).requires_grad_()
    x = torch.randn(rows, c, device="cuda", generator=g).requires_grad_()
    gm = (1 + 0.1 * torch.randn(k, device="cuda", generator=g)).requires_grad_()
    lb = (0.1 * torch.randn(k, device="cuda", generator=g)).requires_grad_()
    ws = (torch.randn(k, c, device="cuda", generator=g) / k**0.5).requires_grad_()
    wb = (torch.randn(k, c, device="cuda", generator=g) / k**0.5).requires_grad_()
    bs = torch.randn(c, device="cuda", generator=g).requires_grad_()
    w = (torch.randn(c, c, device="cuda", generator=g) / c**0.5).requires_grad_()

    def mine(cond, x, gm, lb, ws, wb, bs, w):
        bank, (sb,) = train_ops.mod_bank(F.layer_norm(cond, (k,)), [gm, lb, ws, wb, bs])
        for _ in range(2):
            stash = train_ops.ResStash()
            y = train_ops.ada_mod_bank(x, sb, bank, 0, stash)
            x = train_ops.add_stash(x, torch.tanh(train_ops.dense(y, w, None)), stash)
        return x

    def ref(cond, x, gm, lb, ws, wb, bs, w):
        n = F.layer_norm(cond, (k,)) * gm + lb
        sb = n @ torch.cat([ws, wb], 1) + torch.cat([bs, torch.zeros_like(bs)])
        for _ in range(2):
            y = torch.sigmoid(sb[:, :c]) * F.layer_norm(x, (c,)) + sb[:, c:]
            x = x + torch.tanh(F.linear(y, w.t()))
        return x

    _check(mine, ref, [cond, x, gm, lb, ws, wb, bs, w], graph)
