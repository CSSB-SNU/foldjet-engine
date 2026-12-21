"""AlphaProtein-Novo training ops (``kernels/apnovo_step/train_ops``): forward and backward of every fused op against float64 autograd, and the
training step of the denoiser block with the ops on against the same block with them off (the accuracy standard: rms / max, not bit identity)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.gpu


def _rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    a, ref = a.detach(), ref.detach()
    return float((a.double() - ref.double()).pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt().clamp_min(1e-12))


def _leaf(g: torch.Generator, *shape: int, scale: float = 1.0, shift: float = 0.0) -> torch.Tensor:
    return (torch.randn(*shape, device="cuda", generator=g) * scale + shift).requires_grad_()


def _ref_grads(fn, leaves, dy):
    ref = [x.detach().double().requires_grad_() for x in leaves]
    out = fn(*ref)
    outs = out if isinstance(out, tuple) else (out,)
    gs = dy if isinstance(dy, tuple) else (dy,)
    torch.autograd.backward(outs, [g.double() for g in gs])
    return outs, [x.grad for x in ref]


def _mine_grads(fn, leaves, dy):
    out = fn(*leaves)
    outs = out if isinstance(out, tuple) else (out,)
    gs = dy if isinstance(dy, tuple) else (dy,)
    torch.autograd.backward(outs, list(gs))
    return outs, [x.grad for x in leaves]


def _ada_ref(x, s, b):
    return torch.sigmoid(s) * F.layer_norm(x, (x.shape[-1],)) + b


@pytest.mark.parametrize("rows", [1, 37, 515])
@pytest.mark.parametrize("c", [192, 512])
def test_ada_mod(rows, c):
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(1)
    leaves = [_leaf(g, rows, c, scale=3, shift=1), _leaf(g, rows, 2 * c)]
    dy = torch.randn(rows, c, device="cuda", generator=g)
    outs, grads = _mine_grads(T.ada_mod, leaves, dy)
    routs, rgrads = _ref_grads(lambda x, sb: _ada_ref(x, sb[:, :c], sb[:, c:]), leaves, dy)
    assert _rms(outs[0], routs[0]) < 1e-5
    for a, r in zip(grads, rgrads, strict=True):
        assert _rms(a, r) < 1e-5


@pytest.mark.parametrize("rows", [1, 37, 515])
def test_res_ada_mod(rows):
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(2)
    c = 512
    leaves = [_leaf(g, rows, c, scale=3, shift=1), _leaf(g, rows, c), _leaf(g, rows, 2 * c)]
    dy = (torch.randn(rows, c, device="cuda", generator=g), torch.randn(rows, c, device="cuda", generator=g))

    def ref(a, d, sb):
        x = a + d
        return x, _ada_ref(x, sb[:, :c], sb[:, c:])

    outs, grads = _mine_grads(T.res_ada_mod, leaves, dy)
    routs, rgrads = _ref_grads(ref, leaves, dy)
    for o, r in zip(outs, routs, strict=True):
        assert _rms(o, r) < 1e-5
    for a, r in zip(grads, rgrads, strict=True):
        assert _rms(a, r) < 1e-5


@pytest.mark.parametrize("shape", [(2, 8, 5, 32), (16, 8, 128, 32)])
def test_gate_merge(shape):
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    b, h, length, d = shape
    g = torch.Generator(device="cuda").manual_seed(3)
    leaves = [_leaf(g, *shape), _leaf(g, b, length, h * d)]
    dy = torch.randn(b, length, h * d, device="cuda", generator=g)

    def ref(o, gate):
        return (o.transpose(1, 2) * torch.sigmoid(gate.view(b, length, h, d))).reshape(b, length, h * d)

    outs, grads = _mine_grads(T.gate_merge, leaves, dy)
    routs, rgrads = _ref_grads(ref, leaves, dy)
    assert _rms(outs[0], routs[0]) < 1e-5
    for a, r in zip(grads, rgrads, strict=True):
        assert _rms(a, r) < 1e-5


@pytest.mark.parametrize("rows", [1, 37, 515])
def test_swiglu(rows):
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(4)
    n = 1024
    leaves = [_leaf(g, rows, 2 * n, scale=2)]
    dy = torch.randn(rows, n, device="cuda", generator=g)

    def ref(t):
        a, b = t.chunk(2, dim=-1)
        return F.silu(a) * b

    outs, grads = _mine_grads(T.swiglu, leaves, dy)
    routs, rgrads = _ref_grads(ref, leaves, dy)
    assert _rms(outs[0], routs[0]) < 1e-5
    assert _rms(grads[0], rgrads[0]) < 1e-5


@pytest.mark.parametrize("rows", [1, 64, 65, 2048, 3001])
@pytest.mark.parametrize("n", [8, 192, 512, 1024])
def test_dense_and_colsum(rows, n):
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(5)
    i = 192
    leaves = [_leaf(g, rows, i), _leaf(g, i, n, scale=0.1), _leaf(g, n)]
    dy = torch.randn(rows, n, device="cuda", generator=g)
    outs, grads = _mine_grads(T.dense, leaves, dy)
    routs, rgrads = _ref_grads(lambda x, w, b: x @ w + b, leaves, dy)
    assert _rms(outs[0], routs[0]) < 2e-3  # TF32 is off here (fp32 GEMMs): rounding only
    assert grads[1].is_contiguous()
    for a, r in zip(grads, rgrads, strict=True):
        assert _rms(a, r) < 2e-3
    assert _rms(grads[2], dy.double().sum(0)) < 1e-5
    # deterministic: the same call again gives the same bits
    again = T.dense(leaves[0], leaves[1], leaves[2])
    leaves[2].grad = None
    again.backward(dy)
    assert torch.equal(leaves[2].grad, grads[2])


def test_block_training_step_matches_unfused():
    """One denoiser block, forward + backward, fused training ops on against off (same weights): outputs and every gradient agree to rounding."""
    from foldjet_engine.modules.apnovo import model as M

    cfg = M.APNovoConfig(blocks=1, use_bf16=False, tf32=False)
    torch.manual_seed(0)
    block = M.Block(cfg).cuda()
    for m in block.modules():
        if hasattr(m, "tf32"):
            m.tf32 = False  # strict fp32 GEMMs: the two sides then differ by rounding of the elementwise ops only
    for p in block.parameters():
        torch.nn.init.normal_(p, std=0.05)
    gen = torch.Generator(device="cuda").manual_seed(6)
    b, length, k = 2, 24, 8
    act = torch.randn(b, length, cfg.channel, device="cuda", generator=gen)
    keys = torch.randn(b, k, cfg.channel, device="cuda", generator=gen)
    qc = torch.randn(b, length, cfg.seq_channel, device="cuda", generator=gen)
    kc = torch.randn(b, k, cfg.seq_channel, device="cuda", generator=gen)
    pl = torch.randn(b, cfg.heads, length, length, device="cuda", generator=gen)
    kl = torch.randn(b, cfg.heads, k, k, device="cuda", generator=gen)
    qm, km = torch.ones(b, length, device="cuda"), torch.ones(b, k, device="cuda")
    dy = torch.randn(b, length, cfg.channel, device="cuda", generator=gen)

    def run(fused: bool):
        M._TRAIN_FUSE.update(dict.fromkeys(M._TRAIN_FUSE, fused))  # noqa: SLF001
        block.zero_grad(set_to_none=True)
        x = act.clone().requires_grad_()
        q, k = qc.clone().requires_grad_(), kc.clone().requires_grad_()
        if fused:  # the normalised conditioning, as Transformer.forward passes it
            out = block(x, keys, qm, km, F.layer_norm(q, (q.shape[-1],)), F.layer_norm(k, (k.shape[-1],)), pl, kl, True)
        else:
            out = block(x, keys, qm, km, q, k, pl, kl)
        out.backward(dy)
        return out.detach(), (x.grad, q.grad, k.grad), {n: p.grad.clone() for n, p in block.named_parameters()}

    try:
        o1, g1, p1 = run(True)
        o0, g0, p0 = run(False)
    finally:
        M._TRAIN_FUSE.update(dict.fromkeys(M._TRAIN_FUSE, True))  # noqa: SLF001
    assert _rms(o1, o0) < 1e-5
    for a, b in zip(g1, g0, strict=True):
        assert _rms(a, b) < 1e-4
    for n in p0:
        assert _rms(p1[n], p0[n]) < 1e-4, n


@pytest.mark.parametrize("rows", [1, 300])
def test_folded_modulation(rows):
    """``fold_conditioning`` + ``dense`` on the normalised conditioning == the adaptive LayerNorm's scale / bias projections of the affine LayerNorm,
    forward and every gradient (conditioning, LayerNorm affine, both weights, the scale bias)."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(7)
    k, c = 192, 512
    leaves = [_leaf(g, rows, k), _leaf(g, k, scale=1, shift=1), _leaf(g, k, scale=0.3), _leaf(g, k, c, scale=0.1), _leaf(g, k, c, scale=0.1), _leaf(g, c, scale=0.3)]
    dy = torch.randn(rows, 2 * c, device="cuda", generator=g)

    def mine(x, gam, beta, ws, wb, bs):
        weff, beff = T.fold_conditioning(gam, beta, ws, wb, bs)
        return T.dense(F.layer_norm(x, (k,)), weff, beff)

    def ref(x, gam, beta, ws, wb, bs):
        n = F.layer_norm(x, (k,), gam, beta)
        return torch.cat([n @ ws + bs, n @ wb], dim=-1)

    outs, grads = _mine_grads(mine, leaves, dy)
    routs, rgrads = _ref_grads(ref, leaves, dy)
    assert _rms(outs[0], routs[0]) < 2e-3  # fp32 GEMMs, different association
    for a, r in zip(grads, rgrads, strict=True):
        assert _rms(a, r) < 2e-3
