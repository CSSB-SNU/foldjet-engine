"""RFD4 per-token feature rows and conditioning Transition (``kernels/rfd4_seqfeat``) against fp64, with upstream's bf16 recipe as the
error yardstick.

Feature rows: host columns (bf16 values), a per-token and a per-example dense source, two embedding tables (one with a padding
row, rows -1 = zeros), a time embedding and a recycle one-hot; masked rows are zero. The reference concatenates the fp64 columns and
projects them; the recipe is upstream's (each column cast to bf16, the bf16 Linear). Output and gradients (weight, tables) must stay
within a small multiple of the recipe's error. Transition: x W1^T, silu(gate) * x, W2^T, masked; same yardstick."""

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 only"
)


def _err(x, ref):
    d = x.double() - ref
    return (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), d.abs().max().item()


def _check(name, eng, rec, ref, factor=2.0):
    er, em = _err(eng, ref)
    rr, rm = _err(rec, ref)
    assert er <= factor * rr + 1e-6, f"{name}: rms {er:.3e} vs recipe {rr:.3e}"
    assert em <= factor * rm + 1e-5, f"{name}: max {em:.3e} vs recipe {rm:.3e}"


def _time(t, w, maxpos=2000):
    half = w // 2
    e = torch.exp(torch.arange(half, dtype=t.dtype, device=t.device) * -(math.log(maxpos) / (half - 1)))
    a = (t * maxpos)[:, None] * e[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


@pytest.mark.parametrize("b,n,h", [(2, 64, 256), (3, 100, 768)])
def test_feature_rows(b, n, h):
    from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops

    g = torch.Generator(device="cuda").manual_seed(0)
    dev = "cuda"
    rows = b * n
    # columns: host 40 | dense 3 | emb A 32 | host 37 | emb S 16 | per-example 5 | time 64 | one 2
    widths = {"h1": 40, "d": 3, "a": 32, "h2": 37, "s": 16, "e": 5, "t": 64, "o": 2}
    cols, c = {}, 0
    for k, w in widths.items():
        cols[k] = c
        c += w
    k_in = c
    kp = ops.padded(k_in)
    mask = torch.rand(b, n, device=dev, generator=g) > 0.2
    host = torch.zeros(b, n, kp, device=dev, dtype=torch.float64)
    host[..., cols["h1"]:cols["h1"] + 40] = torch.randn(b, n, 40, device=dev, generator=g, dtype=torch.float64)
    host[..., cols["h2"]:cols["h2"] + 37] = (torch.rand(b, n, 37, device=dev, generator=g) > 0.5).double()
    host = host.to(torch.bfloat16).double()  # the host columns are bf16 values
    dense = torch.randn(b, n, 3, device=dev, generator=g)
    per_ex = torch.randn(b, 5, device=dev, generator=g)
    ta = torch.randn(7, 32, device=dev, generator=g, requires_grad=True)
    ts = torch.randn(4, 16, device=dev, generator=g, requires_grad=True)
    ia = torch.randint(0, 7, (b, n), device=dev, generator=g)
    is_ = torch.randint(-1, 4, (b, n), device=dev, generator=g)
    t = torch.rand(b, device=dev, generator=g)
    w = (torch.randn(h, k_in, device=dev, generator=g) / math.sqrt(k_in)).requires_grad_(True)
    hot = 1
    idx = torch.stack([ia, is_], dim=-1)
    idx = torch.where(mask[..., None], idx, -1).to(torch.int32)
    gout = torch.randn(b, n, h, device=dev, generator=g)

    def columns(dt, tab_a, tab_s):
        parts = host[..., :k_in].to(dt).clone()
        parts[..., cols["d"]:cols["d"] + 3] = dense.to(dt)
        parts[..., cols["a"]:cols["a"] + 32] = tab_a.to(dt)[ia]
        parts[..., cols["s"]:cols["s"] + 16] = tab_s.to(dt)[is_.clamp(min=0)] * (is_ >= 0)[..., None].to(dt)
        parts[..., cols["e"]:cols["e"] + 5] = per_ex.to(dt)[:, None, :]
        parts[..., cols["t"]:cols["t"] + 64] = _time(t.to(dt), 64)[:, None, :]
        parts[..., cols["o"] + hot] = 1
        return parts * mask[..., None]

    # fp64 reference
    ta64, ts64, w64 = (x.detach().double().requires_grad_(True) for x in (ta, ts, w))
    y64 = columns(torch.float64, ta64, ts64) @ w64.t()
    (y64 * gout.double()).sum().backward()
    # upstream's bf16 recipe: each column cast to bf16, bf16 Linear
    tar, tsr, wr = (x.detach().clone().requires_grad_(True) for x in (ta, ts, w))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        xr = columns(torch.float32, tar, tsr).to(torch.bfloat16)
        yr = torch.nn.functional.linear(xr, wr)
    (yr.float() * gout).sum().backward()
    # engine
    segs = ops.Segments(
        sources=[dense.reshape(rows, 3).contiguous(), None, None, per_ex.contiguous(), t.contiguous(), None],
        kinds=[ops.DENSE, ops.EMB, ops.EMB, ops.DENSE, ops.TIME, ops.ONE],
        columns=[cols["d"], cols["a"], cols["s"], cols["e"], cols["t"], cols["o"]],
        widths=[3, 32, 16, 5, 64, 2],
        aux=[0, 0, 1, 0, 0, hot],
        divs=[1, 1, 1, n, n, 1],
        fs=[0.0, 0.0, 0.0, 0.0, 2000.0, 0.0],
        gs=[0.0, 0.0, 0.0, 0.0, -float(torch.tensor(math.log(2000) / 31, dtype=torch.float32)), 0.0],
    )
    base = host.to(torch.bfloat16).reshape(rows, kp).contiguous()
    ye = ops.feature_rows(w, base, mask.reshape(rows), idx.reshape(rows, 2), segs, ((1, -1), (2, 0)), [ta, ts])
    # the padding row of table S gets no gradient: the references must agree
    ts64.grad[0] = 0
    tsr.grad[0] = 0
    (ye.view(b, n, h).float() * gout).sum().backward()
    _check("y", ye.view(b, n, h), yr, y64.detach())
    _check("dW", w.grad, wr.grad, w64.grad)
    _check("dA", ta.grad, tar.grad, ta64.grad)
    _check("dS", ts.grad, tsr.grad, ts64.grad)
    assert ye.view(b, n, h)[~mask].abs().max().item() == 0.0


@pytest.mark.parametrize("zeroed", [False, True])
def test_feature_rows_grads_in_place(zeroed):
    from foldjet_engine.kernels._grad_into import grads_in_place
    from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops

    g = torch.Generator(device="cuda").manual_seed(1)
    rows, k_in, h = 96, 24, 128
    kp = ops.padded(k_in)
    w = torch.randn(h, k_in, device="cuda", generator=g, requires_grad=True)
    tab = torch.randn(5, 16, device="cuda", generator=g, requires_grad=True)
    mask = torch.ones(rows, dtype=torch.bool, device="cuda")
    idx = torch.randint(0, 5, (rows, 1), device="cuda", generator=g, dtype=torch.int32)
    base = torch.randn(rows, kp, device="cuda", generator=g).to(torch.bfloat16)
    base[:, 4:20] = 0
    segs = ops.Segments([None], [ops.EMB], [4], [16], [0], [1], [0.0], [0.0])
    gout = torch.randn(rows, h, device="cuda", generator=g)

    def run():
        y = ops.feature_rows(w, base, mask, idx, segs, ((0, -1),), [tab])
        return (y.float() * gout).sum()

    run().backward()
    ref_w, ref_t = w.grad.clone(), tab.grad.clone()
    w.grad.zero_(); tab.grad.zero_()
    if not zeroed:  # accumulation onto what is there
        w.grad.add_(1.0); tab.grad.add_(1.0)
    with grads_in_place(zeroed=zeroed):
        run().backward()
    shift = 0.0 if zeroed else 1.0
    torch.testing.assert_close(w.grad - shift, ref_w, rtol=0, atol=1e-5)
    torch.testing.assert_close(tab.grad - shift, ref_t, rtol=0, atol=1e-5)


@pytest.mark.parametrize("rows,d", [(200, 256), (1024, 128)])
def test_transition(rows, d):
    from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops

    g = torch.Generator(device="cuda").manual_seed(2)
    inner = 2 * d
    x = torch.randn(rows, d, device="cuda", generator=g).to(torch.bfloat16)
    mask = torch.rand(rows, device="cuda", generator=g) > 0.2
    w1 = (torch.randn(2 * inner, d, device="cuda", generator=g) / math.sqrt(d)).requires_grad_(True)
    w2 = (torch.randn(d, inner, device="cuda", generator=g) / math.sqrt(inner)).requires_grad_(True)
    gout = torch.randn(rows, d, device="cuda", generator=g)

    def upstream(xx, a, b):
        u = xx @ a.t()
        xh, gate = u.chunk(2, dim=-1)
        return (torch.nn.functional.silu(gate) * xh) @ b.t() * mask[:, None]

    x64 = x.double().requires_grad_(True)
    a64, b64 = (p.detach().double().requires_grad_(True) for p in (w1, w2))
    y64 = upstream(x64, a64, b64)
    (y64 * gout.double()).sum().backward()
    xr = x.clone().requires_grad_(True)
    ar, br = (p.detach().clone().requires_grad_(True) for p in (w1, w2))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yr = upstream(xr, ar, br)
    (yr.float() * gout).sum().backward()
    xe = x.clone().requires_grad_(True)
    ye = ops.transition(xe, mask, w1, w2)
    (ye.float() * gout).sum().backward()
    _check("y", ye, yr, y64.detach())
    _check("dx", xe.grad, xr.grad, x64.grad)
    _check("dW1", w1.grad, ar.grad, a64.grad)
    _check("dW2", w2.grad, br.grad, b64.grad)
    assert ye[~mask].abs().max().item() == 0.0


@pytest.mark.parametrize(("rows", "d", "out"), [(384, 768, 512), (130, 256, 256)])
def test_ln_linear(rows, d, out):
    """RFD4PairUpdate's ``linear_x(layer_norm_in(s * mask))``: the engine's row kernel + GEMM vs upstream under bf16 autocast vs fp64."""
    from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops

    g = torch.Generator(device="cuda").manual_seed(3)
    s = torch.randn(rows, d, device="cuda", generator=g).to(torch.bfloat16)
    mask = torch.rand(rows, device="cuda", generator=g) > 0.2
    lw = (1 + 0.1 * torch.randn(d, device="cuda", generator=g)).requires_grad_(True)
    lb = (0.1 * torch.randn(d, device="cuda", generator=g)).requires_grad_(True)
    W = (torch.randn(out, d, device="cuda", generator=g) / math.sqrt(d)).requires_grad_(True)
    gout = torch.randn(rows, out, device="cuda", generator=g)

    def upstream(ss, a, b, w):
        return torch.nn.functional.linear(torch.nn.functional.layer_norm(ss * mask[:, None], (d,), a, b, 1e-5), w)

    s64 = s.double().requires_grad_(True)
    p64 = [p.detach().double().requires_grad_(True) for p in (lw, lb, W)]
    y64 = upstream(s64, *p64)
    (y64 * gout.double()).sum().backward()
    sr = s.clone().requires_grad_(True)
    pr = [p.detach().clone().requires_grad_(True) for p in (lw, lb, W)]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yr = upstream(sr, *pr)
    (yr.float() * gout).sum().backward()
    se = s.clone().requires_grad_(True)
    ye = ops.ln_linear(se, mask, lw, lb, W, 1e-5)
    (ye.float() * gout).sum().backward()
    _check("y", ye, yr, y64.detach())
    _check("ds", se.grad, sr.grad, s64.grad)
    for name, pe, pu, p6 in zip(("d ln w", "d ln b", "dW"), (lw, lb, W), pr, p64, strict=True):
        _check(name, pe.grad, pu.grad, p6.grad)
    assert se.grad[~mask].abs().max().item() == 0.0


def _align_reference(chir, xt, valid, frames, owners, rotate, translate, dtype):
    """Upstream ``align_chirality`` slot by slot (SVD proper rotation), in ``dtype``."""
    B, N, W = chir.shape
    S = W // 3
    packed = chir.to(dtype).reshape(B, N, S, 3)
    x = xt.to(dtype)
    out = packed.clone()
    for b in range(B):
        for n in range(N):
            for s in range(S):
                o = int(owners[b, n, s])
                if o < 0:
                    continue
                ci, blk = o // S, o % S
                f = frames[b, ci, blk]
                if int(f[0]) < 0 or not bool(valid[b, ci]):
                    continue
                org = (x[b, int(f[0])] + x[b, int(f[1])]) / 2
                v = packed[b, n, s]
                if rotate:
                    sup, noi = [], []
                    for nb in f[2:].tolist():
                        if nb < 0:
                            continue
                        d = x[b, nb] - org
                        sup.append(packed[b, nb, blk])
                        noi.append(d / d.norm().clamp_min(1e-8))
                    H = torch.stack(sup).T @ torch.stack(noi) if sup else torch.zeros(3, 3, dtype=dtype, device=chir.device)
                    u, _, vh = torch.linalg.svd(H)
                    sign = torch.linalg.det(u @ vh).sign()
                    R = (u * torch.tensor([1.0, 1.0, float(sign)], dtype=dtype, device=chir.device)) @ vh
                    v = v @ R
                if translate:
                    v = v + org
                out[b, n, s] = v
    return out.reshape(B, N, W) * valid[..., None].to(dtype)


@pytest.mark.parametrize(("rotate", "translate"), [(True, False), (True, True), (False, True)])
def test_align_chirality(rotate, translate):
    from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops

    g = torch.Generator(device="cuda").manual_seed(4)
    B, N, S, K = 2, 24, 4, 6
    chir = torch.randn(B, N, 3 * S, device="cuda", generator=g)
    xt = torch.randn(B, N, 3, device="cuda", generator=g)
    valid = torch.ones(B, N, dtype=torch.bool, device="cuda")
    valid[1, N - 4:] = False
    frames = torch.full((B, N, S, 2 + K), -1, dtype=torch.int64, device="cuda")
    owners = torch.full((B, N, S), -1, dtype=torch.int64, device="cuda")
    real = [N, N - 4]
    for b in range(B):
        for n in range(0, real[b], 3):   # a frame every third token, block n % S, 3 or 4 neighbours among the real tokens
            blk = n % S
            pick = torch.randperm(real[b], device="cuda", generator=g)[:6]
            frames[b, n, blk, 0], frames[b, n, blk, 1] = pick[0], pick[1]
            frames[b, n, blk, 2:2 + 3 + (n % 2)] = pick[2:5 + (n % 2)]
            owners[b, n, blk] = n * S + blk
        for n in range(1, real[b], 4):   # copied slots owned by a frame, some by a position without one
            owners[b, n, (n + 1) % S] = ((n - 1) // 3 * 3) * S + ((n - 1) // 3 * 3) % S if n % 8 else (n * S + 1)
    eng = ops.align_chirality(chir, xt, valid, frames, owners, rotate, translate)
    ref = _align_reference(chir, xt, valid, frames, owners, rotate, translate, torch.float64)
    rec = _align_reference(chir, xt, valid, frames, owners, rotate, translate, torch.float32)
    _check("aligned", eng, rec, ref)
    assert eng[1, N - 4:].abs().max().item() == 0.0


@pytest.mark.parametrize(("rows", "d", "out"), [(384, 768, 768), (130, 256, 256)])
def test_ln_linear_eval(rows, d, out):
    """The inference form (no autograd, the bf16 weight a cached form) of ``ln_linear``: fp64 against upstream's bf16 recipe, equal to the
    training form's forward, and an in-place change of the weight is picked up."""
    from foldjet_engine.kernels.rfd4_seqfeat.cuda import ops

    g = torch.Generator(device="cuda").manual_seed(5)
    s = torch.randn(rows, d, device="cuda", generator=g).to(torch.bfloat16)
    mask = torch.rand(rows, device="cuda", generator=g) > 0.2
    lw = 1 + 0.1 * torch.randn(d, device="cuda", generator=g)
    lb = 0.1 * torch.randn(d, device="cuda", generator=g)
    W = torch.randn(out, d, device="cuda", generator=g) / math.sqrt(d)

    def upstream(ss, a, b, w):
        return torch.nn.functional.linear(torch.nn.functional.layer_norm(ss * mask[:, None], (d,), a, b, 1e-5), w)

    y64 = upstream(s.double(), lw.double(), lb.double(), W.double())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yr = upstream(s, lw, lb, W)
    with torch.no_grad():
        ye = ops.ln_linear_eval(s, mask, lw, lb, W, 1e-5)
        _check("y", ye, yr, y64)
        assert torch.equal(ye, ops.ln_linear(s, mask, lw, lb, W, 1e-5))
        W.mul_(1.5)  # in place: the cached form follows the version counter
        y2 = ops.ln_linear_eval(s, mask, lw, lb, W, 1e-5)
        y2_64 = upstream(s.double(), lw.double(), lb.double(), W.double())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y2_ref = upstream(s, lw, lb, W)
        _check("y after in-place change", y2, y2_ref, y2_64)
