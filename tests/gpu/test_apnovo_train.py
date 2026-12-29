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
        M._TRAIN_FUSE.update(dict.fromkeys(M._TRAIN_FUSE, fused))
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
        M._TRAIN_FUSE.update(dict.fromkeys(M._TRAIN_FUSE, True))
    assert _rms(o1, o0) < 1e-5
    for a, b in zip(g1, g0, strict=True):
        assert _rms(a, b) < 1e-4
    for n in p0:
        assert _rms(p1[n], p0[n]) < 1e-4, n


@pytest.mark.parametrize(("rows", "c"), [(1, 16), (37, 16), (5000, 16), (300, 4), (301, 24), (777, 64), (4097, 128), (2049, 160), (130, 256)])
def test_layer_norm_narrow(rows, c):
    """The narrow row LayerNorm with affine (``ln_fwd`` / ``ln_bwd``): output and the gradients of x, scale, bias against float64 autograd."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(12)
    leaves = [_leaf(g, rows, c, scale=2, shift=0.5), _leaf(g, c, scale=0.5, shift=1), _leaf(g, c, scale=0.3)]
    dy = torch.randn(rows, c, device="cuda", generator=g)
    outs, grads = _mine_grads(T.layer_norm, leaves, dy)
    routs, rgrads = _ref_grads(lambda x, s, b: F.layer_norm(x, (c,), s, b, 1e-5), leaves, dy)
    assert _rms(outs[0], routs[0]) < 1e-6
    for got, want in zip(grads, rgrads, strict=True):
        assert _rms(got, want) < 1e-5


@pytest.mark.parametrize("rows", [1, 300])
def test_folded_modulation(rows):
    """``fold_conditioning`` + ``dense`` on the normalised conditioning == the adaptive LayerNorm's scale / bias projections of the affine LayerNorm,
    forward and every gradient (conditioning, LayerNorm affine, both weights, the scale bias)."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(7)
    k, c = 192, 512
    leaves = [
        _leaf(g, rows, k),
        _leaf(g, k, scale=1, shift=1),
        _leaf(g, k, scale=0.3),
        _leaf(g, k, c, scale=0.1),
        _leaf(g, k, c, scale=0.1),
        _leaf(g, c, scale=0.3),
    ]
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


def _attention_ref(q, k, v, bias, mask, scale):
    logits = torch.einsum("bqhd,bkhd->bhqk", q, k) * scale
    if bias is not None:
        logits = logits + bias
    logits = torch.where(mask[:, None, None, :] > 0, logits, torch.finfo(logits.dtype).min)
    return torch.einsum("bhqk,bkhd->bqhd", torch.softmax(logits, dim=-1), v)


@pytest.mark.parametrize(("lq", "lk", "has_bias"), [(128, 128, True), (32, 32, True), (128, 32, False)])
@pytest.mark.parametrize("permuted", [True, False])
@pytest.mark.parametrize("empty_row_keys", [False, True])
def test_attention(lq, lk, has_bias, permuted, empty_row_keys):
    """Forward and backward of the training attention against float64 autograd; the bias in the model's permuted layout or head-major; a batch item
    with no valid key (uniform softmax, no gradient through the masked logits)."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(2)
    b, h = 3, 8
    leaves = [_leaf(g, b, lq, h, 32), _leaf(g, b, lk, h, 32), _leaf(g, b, lk, h, 32)]
    bias_base = None
    if has_bias:
        bias_base = _leaf(g, b, lq, lk, h) if permuted else _leaf(g, b, h, lq, lk)
        leaves.append(bias_base)
    mask = (torch.rand(b, lk, device="cuda", generator=g) > 0.3).float()
    mask[:, 0] = 1
    if empty_row_keys:
        mask[1] = 0

    def view(x):
        return x.permute(0, 3, 1, 2) if permuted else x

    def mine(q, k, v, *rest):
        bias = view(rest[0]) if rest else None
        assert T.attention_supported(q, k, v, bias)
        return T.attention(q, k, v, bias, mask, 32**-0.5)

    def ref(q, k, v, *rest):
        return _attention_ref(q, k, v, view(rest[0]) if rest else None, mask.to(q.dtype), 32**-0.5)

    dy = torch.randn(b, lq, h, 32, device="cuda", generator=g)
    outs, grads = _mine_grads(mine, leaves, dy)
    routs, rgrads = _ref_grads(ref, leaves, dy)
    assert _rms(outs[0], routs[0]) < 1e-5
    for a, r in zip(grads, rgrads, strict=True):
        assert _rms(a, r) < 1e-5


def test_attention_strided_projection_outputs():
    """q / k / v as the views of one fused projection (row stride 1024 floats, as the training block passes them)."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(3)
    p = _leaf(g, 2, 128, 1024)
    mask = torch.ones(2, 128, device="cuda")
    bias = _leaf(g, 2, 8, 128, 128)

    def split(x):
        return tuple(t.reshape(2, 128, 8, 32) for t in x.split(256, dim=-1))[:3]

    q, k, v = split(p)
    assert T.attention_supported(q, k, v, bias)

    def mine(p, bias):
        return T.attention(*split(p), bias, mask, 32**-0.5)

    def ref(p, bias):
        return _attention_ref(*split(p), bias, mask.to(p.dtype), 32**-0.5)

    dy = torch.randn(2, 128, 8, 32, device="cuda", generator=g)
    outs, grads = _mine_grads(mine, [p, bias], dy)
    routs, rgrads = _ref_grads(ref, [p, bias], dy)
    assert _rms(outs[0], routs[0]) < 1e-5
    for a, r in zip(grads, rgrads, strict=True):
        assert _rms(a, r) < 1e-5


def test_optimizer_tail():
    """Clip + AdamW + EMA in one pass against torch's clip_grad_norm_, fused AdamW and the EMA formula (same gradients, several steps)."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(4)
    shapes = [(7,), (33, 5), (4096,), (4097,), (300, 70), (1,)]
    base = [torch.randn(*s, device="cuda", generator=g) for s in shapes]
    mine = [x.clone().requires_grad_() for x in base]
    ref = [x.clone().requires_grad_() for x in base]
    lr = torch.tensor(1e-3, device="cuda")
    ref_opt = torch.optim.AdamW(ref, lr=lr, betas=(0.9, 0.99), weight_decay=0.01, fused=True, capturable=True)
    ema_ref = [x.detach().clone() for x in ref]
    ema_mine = [x.detach().clone() for x in mine]
    m = [torch.zeros_like(x) for x in base]
    v = [torch.zeros_like(x) for x in base]
    step = torch.zeros((), device="cuda")
    for i in range(5):
        grads = [torch.randn(*s, device="cuda", generator=g) * (1 + 3 * (i == 2)) for s in shapes]
        w = torch.tensor(0.1, device="cuda")
        for p, gr in zip(ref, grads, strict=True):
            p.grad = gr.clone()
        norm_ref = torch.nn.utils.clip_grad_norm_(ref, 1.0, foreach=True)
        ref_opt.step()
        for e, p in zip(ema_ref, ref, strict=True):
            e += w * (p.detach() - e)
        step += 1
        norm = T.optimizer_tail(
            [p.data for p in mine], grads, m, v, ema_mine, step, lr, w, clip=1.0, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01
        )
        assert abs(float(norm) - float(norm_ref)) < 1e-4 * float(norm_ref)
    for a, r in zip(mine, ref, strict=True):
        assert _rms(a, r) < 1e-5
    for a, r in zip(ema_mine, ema_ref, strict=True):
        assert _rms(a, r) < 1e-5


@pytest.mark.parametrize(("lq", "lk", "has_bias", "same"), [(128, 128, True, True), (32, 32, True, True), (128, 32, False, False)])
@pytest.mark.parametrize("empty_row_keys", [False, True])
def test_gated_attention(lq, lk, has_bias, same, empty_row_keys):
    """Gated attention straight on the projection outputs (self: one ``[q | k | v | gate]`` tensor, cross: ``[q | gate]`` and ``[k | v]``), forward and every
    gradient against float64 autograd of the unfused formula (attention, then the sigmoid gate)."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(8)
    b, h, n = 3, 8, 256
    if same:
        leaves = [_leaf(g, b, lq, 4 * n)]
        cols = (0, 3 * n, n, 2 * n)
    else:
        leaves = [_leaf(g, b, lq, 2 * n), _leaf(g, b, lk, 2 * n)]
        cols = (0, n, 0, n)
    bias = _leaf(g, b, h, lq, lk) if has_bias else None
    if has_bias:
        leaves.append(bias)
    mask = (torch.rand(b, lk, device="cuda", generator=g) > 0.3).float()
    mask[:, 0] = 1
    if empty_row_keys:
        mask[1] = 0

    def parts(src, ksrc):
        qs = src
        ks = src if ksrc is None else ksrc
        take = lambda t, o, ln: t[..., o : o + n].reshape(b, ln, h, 32)
        return take(qs, cols[0], lq), take(qs, cols[1], lq), take(ks, cols[2], lk), take(ks, cols[3], lk)

    def mine(*xs):
        src, ksrc = (xs[0], None) if same else (xs[0], xs[1])
        bs = xs[-1] if has_bias else None
        assert T.gated_attention_supported(src, ksrc, bs, h)
        return T.gated_attention(src, ksrc, bs, mask, 32**-0.5, cols, h)

    def ref(*xs):
        src, ksrc = (xs[0], None) if same else (xs[0], xs[1])
        q, gate, k, v = parts(src, ksrc)
        return _attention_ref(q, k, v, xs[-1] if has_bias else None, mask.to(q.dtype), 32**-0.5) * torch.sigmoid(gate)

    dy = torch.randn(b, lq, h, 32, device="cuda", generator=g)
    outs, grads = _mine_grads(mine, leaves, dy)
    routs, rgrads = _ref_grads(ref, leaves, dy)
    assert _rms(outs[0], routs[0]) < 1e-5
    for a, r in zip(grads, rgrads, strict=True):
        assert _rms(a, r) < 1e-5


def test_block_prep():
    """The one-launch weight preparation of a block (projection concatenations incl. a zero bias part, folded conditioning weights) and the scatter of
    their gradients against float64 autograd of ``torch.cat`` / the folding formula."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(9)
    r, n, k, c = 512, 256, 192, 512
    leaves = [_leaf(g, r, n, scale=0.1) for _ in range(4)] + [_leaf(g, n, scale=0.3), _leaf(g, n, scale=0.3)]  # q k v gate weights, q / gate bias
    leaves += [_leaf(g, r, n, scale=0.1) for _ in range(4)] + [_leaf(g, n, scale=0.3), _leaf(g, n, scale=0.3)]  # kv weights, q / gate weights + biases (cross)
    for _ in range(2):  # two folds: g, lb, ws, wb, bs
        leaves += [_leaf(g, k, scale=1, shift=1), _leaf(g, k, scale=0.3), _leaf(g, k, c, scale=0.1), _leaf(g, k, c, scale=0.1), _leaf(g, c, scale=0.3)]
    plan = (
        (((0, 1, 2, 3), (4, None, None, 5)), ((6, 7), None), ((8, 9), (10, 11))),
        tuple(tuple(range(12 + 5 * i, 17 + 5 * i)) for i in range(2)),
    )

    def mine(*xs):
        return T.block_prep(plan, list(xs))

    def ref(*xs):
        zero = torch.zeros(n, dtype=xs[0].dtype, device=xs[0].device)
        outs = [torch.cat(xs[0:4], 1), torch.cat([xs[4], zero, zero, xs[5]]), torch.cat(xs[6:8], 1), torch.cat(xs[8:10], 1), torch.cat(xs[10:12])]
        for i in range(2):
            gg, lb, ws, wb, bs = xs[12 + 5 * i : 17 + 5 * i]
            w = torch.cat([ws, wb], 1)
            outs += [gg[:, None] * w, (lb @ w) + torch.cat([bs, torch.zeros_like(bs)])]
        return tuple(outs)

    shapes = [o.shape for o in ref(*[x.detach().double() for x in leaves])]
    dy = tuple(torch.randn(*s, device="cuda", generator=g) for s in shapes)
    outs, grads = _mine_grads(mine, leaves, dy)
    routs, rgrads = _ref_grads(ref, leaves, dy)
    assert len(outs) == len(routs)
    for a, rr in zip(outs, routs, strict=True):
        assert _rms(a, rr) < 1e-6
    for i, (a, rr) in enumerate(zip(grads, rgrads, strict=True)):
        if rr is None or rr.abs().max() == 0:
            continue
        assert a is not None and a.is_contiguous(), i
        assert _rms(a, rr) < 1e-5, i


@pytest.mark.parametrize("rows", [1, 37, 2048])
def test_swiglu(rows):
    """``silu(a) * b`` forward and its gradient against float64 autograd."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(10)
    leaves = [_leaf(g, rows, 2048, scale=2)]
    dy = torch.randn(rows, 1024, device="cuda", generator=g)
    outs, grads = _mine_grads(T.swiglu, leaves, dy)
    routs, rgrads = _ref_grads(lambda t: F.silu(t[:, :1024]) * t[:, 1024:], leaves, dy)
    assert _rms(outs[0], routs[0]) < 1e-6
    assert _rms(grads[0], rgrads[0]) < 1e-6


@pytest.mark.parametrize("rows", [1, 300])
def test_modulation_bank(rows):
    """``mod_bank`` + ``ada_mod_bank`` (one batched GEMM for several adaptive LayerNorms of one conditioning, the gradients written into the bank's buffer) ==
    the adaptive LayerNorms of the affine conditioning LayerNorm: outputs and every gradient (conditioning, LayerNorm affines, weights, biases, activations)."""
    from foldjet_engine.kernels.apnovo_step import train_ops as T

    g = torch.Generator(device="cuda").manual_seed(11)
    k, c, n = 192, 512, 4
    cond = _leaf(g, rows, k)
    params = []
    for _ in range(n):
        params += [_leaf(g, k, scale=1, shift=1), _leaf(g, k, scale=0.3), _leaf(g, k, c, scale=0.1), _leaf(g, k, c, scale=0.1), _leaf(g, c, scale=0.3)]
    xs = [_leaf(g, rows, c) for _ in range(n)]
    leaves = [cond, *params, *xs]
    dys = tuple(torch.randn(rows, c, device="cuda", generator=g) for _ in range(n))

    def mine(cond, *rest):
        bank, sbs = T.mod_bank(F.layer_norm(cond, (k,)), list(rest[: 5 * n]))
        return tuple(T.ada_mod_bank(rest[5 * n + i], sbs[i], bank, i) for i in range(n))

    def ref(cond, *rest):
        outs = []
        for i in range(n):
            gam, beta, ws, wb, bs = rest[5 * i : 5 * i + 5]
            nrm = F.layer_norm(cond, (k,), gam, beta)
            outs.append(_ada_ref(rest[5 * n + i], nrm @ ws + bs, nrm @ wb))
        return tuple(outs)

    outs, grads = _mine_grads(mine, leaves, dys)
    routs, rgrads = _ref_grads(ref, leaves, dys)
    for a, r in zip(outs, routs, strict=True):
        assert _rms(a, r) < 1e-3
    for i, (a, r) in enumerate(zip(grads, rgrads, strict=True)):
        assert a is not None and _rms(a, r) < 1e-3, i
