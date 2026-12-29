"""RFD4 initial pair representation (``kernels/rfd4_embed``) against fp64, with upstream's bf16 recipe as the error yardstick.

The reference builds the dense one-hot / value feature tensor, masks it, projects it, RMSNorms it (weight), masks it and applies the
AdaLN (RMSNorm without weight, x * gamma[b] + beta[b]) and the mask, as upstream's ``PairReprBuilder`` does. The engine's error
against fp64 must stay within a small multiple of the bf16 recipe's (output and every gradient)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 only"
)

H, DIST, BO, PL = 384, 30, 5, 64


def _batch(b, n, g):
    dev = "cuda"
    mask = torch.rand(b, n, device=dev, generator=g) > 0.15
    return {
        "mask": mask,
        "coords": (torch.rand(b, n, 3, device=dev, generator=g) * 3.0).float(),
        "bond_mask": torch.rand(b, n, n, device=dev, generator=g) > 0.9,
        "bond_order": torch.randint(0, BO, (b, n, n), device=dev, generator=g).to(torch.int16),
        "aromatic": torch.rand(b, n, n, device=dev, generator=g) > 0.95,
        "group": torch.randint(-1, 4, (b, n), device=dev, generator=g).to(torch.int16),
        "mol": torch.randint(-1, 2, (b, n), device=dev, generator=g).to(torch.int16),
        "path": torch.randint(0, 80, (b, n, n), device=dev, generator=g).to(torch.int16),
        "order": torch.randint(-1, 2, (b, n, n), device=dev, generator=g).to(torch.int8),
        "na": torch.randint(0, 2, (b, n, n), device=dev, generator=g).to(torch.int16),
    }


def _dense(x, limits):
    """[B, N, N, K] fp64 features in upstream's column order (distance, bond mask, bond order, aromatic, group, molecule, path, order, na)."""
    c = x["coords"]
    dist = torch.norm(c[:, :, None, :] - c[:, None, :, :], dim=-1)
    parts = [
        torch.nn.functional.one_hot(torch.bucketize(dist, limits), DIST),
        x["bond_mask"][..., None],
        torch.nn.functional.one_hot(x["bond_order"].long(), BO),
        x["aromatic"][..., None],
        (x["group"][:, :, None] == x["group"][:, None, :])[..., None],
        (x["mol"][:, :, None] == x["mol"][:, None, :])[..., None],
        torch.nn.functional.one_hot(x["path"].long().clamp(max=PL - 1), PL),
        x["order"][..., None],
        x["na"][..., None],
    ]
    return torch.cat([p.double() for p in parts], dim=-1)


def _spec(x, limits):
    from foldjet_engine.kernels.rfd4_embed.cuda import ops

    cols = [0, DIST, DIST + 1, DIST + 1 + BO, DIST + 2 + BO, DIST + 3 + BO, DIST + 4 + BO, DIST + 4 + BO + PL, DIST + 5 + BO + PL]
    srcs = [x["coords"], x["bond_mask"], x["bond_order"], x["aromatic"], x["group"], x["mol"], x["path"], x["order"], x["na"]]
    kinds = [ops.DIST, ops.VALUE, ops.ONEHOT, ops.VALUE, ops.EQUAL, ops.EQUAL, ops.ONEHOT, ops.VALUE, ops.VALUE]
    widths = [DIST, 1, BO, 1, 1, 1, PL, 1, 1]
    return ops.PairFeatures(srcs, kinds, cols, widths, limits.tolist())


def _reference(feats, mask, w, lnw, gamma, beta, eps, recipe):
    """``recipe`` 'fp64' (everything in fp64) or 'bf16' (upstream's autocast roundings)."""
    pm = (mask[:, :, None] & mask[:, None, :])[..., None]
    if recipe == "fp64":
        y = (feats * pm) @ w.T
        n1 = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * lnw
        n1 = n1 * pm
        n2 = n1 * torch.rsqrt(n1.pow(2).mean(-1, keepdim=True) + eps)
        return (n2 * gamma[:, None, None, :] + beta[:, None, None, :]) * pm
    bf = torch.bfloat16
    y = (feats.to(bf) * pm) @ w.to(bf).T
    n1 = torch.nn.functional.rms_norm(y.float(), (H,), lnw, eps).to(bf) * pm
    n2 = torch.nn.functional.rms_norm(n1.float(), (H,), None, eps).to(bf)
    return (n2 * gamma.to(bf)[:, None, None, :] + beta.to(bf)[:, None, None, :]) * pm


def _err(a, ref):
    d = (a.double() - ref).flatten()
    return (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), (d.abs().max() / ref.abs().max()).item()


@pytest.mark.parametrize("shape", [(2, 64), (1, 128), (3, 40)])
def test_pair_embed_against_fp64(shape):
    from foldjet_engine.kernels.rfd4_embed.cuda import ops

    b, n = shape
    g = torch.Generator(device="cuda").manual_seed(0)
    x = _batch(b, n, g)
    limits = torch.linspace(0.1, 3.0, DIST - 1, device="cuda")
    feats = _dense(x, limits)
    k = feats.shape[-1]
    w = (torch.randn(H, k, device="cuda", generator=g) * 0.1).requires_grad_()
    lnw = (1 + 0.1 * torch.randn(H, device="cuda", generator=g)).requires_grad_()
    gamma = torch.sigmoid(torch.randn(b, H, device="cuda", generator=g)).to(torch.bfloat16).requires_grad_()
    beta = (0.1 * torch.randn(b, H, device="cuda", generator=g)).to(torch.bfloat16).requires_grad_()
    eps = 1e-5
    assert ops.supported(w, x["mask"]) is None
    rng = torch.randn(b, n, n, H, device="cuda", generator=g, dtype=torch.float64)

    leaves = [w, lnw, gamma, beta]
    out = ops.pair_embed(w, lnw, gamma, beta, x["mask"], _spec(x, limits), eps, eps)
    (out.double() * rng).sum().backward()
    eng = [out.detach()] + [t.grad.clone() for t in leaves]
    for t in leaves:
        t.grad = None

    r64 = [t.detach().double().requires_grad_() for t in leaves]
    ref = _reference(feats, x["mask"], *r64, eps, "fp64")
    (ref * rng).sum().backward()
    exact = [ref.detach()] + [t.grad for t in r64]

    rb = [t.detach().clone().requires_grad_() for t in leaves]
    up = _reference(feats, x["mask"], *rb, eps, "bf16")
    (up.double() * rng).sum().backward()
    upstream = [up.detach()] + [t.grad for t in rb]

    names = ["z", "dW", "d ln weight", "d gamma", "d beta"]
    for name, e, u, r in zip(names, eng, upstream, exact, strict=True):
        er, em = _err(e, r)
        ur, um = _err(u, r)
        assert er <= 2 * ur + 1e-6 and em <= 4 * um + 1e-6, f"{name}: engine rms {er:.2e} max {em:.2e}, bf16 recipe rms {ur:.2e} max {um:.2e}"
    pm = (x["mask"][:, :, None] & x["mask"][:, None, :])
    assert (out[~pm] == 0).all()


TW, C = 128, 256


def _time_emb(t, recipe):
    half = TW // 2
    e = torch.exp(torch.arange(half, device=t.device, dtype=torch.float64) * -(torch.log(torch.tensor(2000.0, dtype=torch.float64))
                                                                                 / (half - 1)))
    a = (t.double() * 2000)[:, None] * e[None, :]
    f = torch.cat([torch.sin(a), torch.cos(a)], dim=1)
    return f if recipe == "fp64" else f.to(torch.bfloat16)


def _cond_reference(ts, mask, w_lin, w_ln, w_nc, wg, bg, wb, eps, recipe):
    """gamma, beta of upstream's compact cond FeatureFactory (time embeddings) and AdaLN ``norm_cond``, ``to_gamma``, ``to_beta``."""
    anym = mask.any(-1, keepdim=True)
    f = torch.cat([_time_emb(t, recipe) for t in ts], dim=1) * anym
    if recipe == "fp64":
        p = f @ w_lin.T
        x1 = p * torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + eps) * w_ln * anym
        x2 = x1 * torch.rsqrt(x1.pow(2).mean(-1, keepdim=True) + eps) * w_nc
        return torch.sigmoid(x2 @ wg.T + bg), x2 @ wb.T
    bf = torch.bfloat16
    p = f @ w_lin.to(bf).T
    x1 = torch.nn.functional.rms_norm(p.float(), (C,), w_ln, eps).to(bf) * anym
    x2 = torch.nn.functional.rms_norm(x1.float(), (C,), w_nc, eps).to(bf)
    return torch.sigmoid(torch.nn.functional.linear(x2, wg.to(bf), bg.to(bf))), x2 @ wb.to(bf).T


@pytest.mark.parametrize("shape", [(2, 64), (3, 40)])
def test_pair_embed_cond_against_fp64(shape):
    from foldjet_engine.kernels.rfd4_embed.cuda import ops

    b, n = shape
    g = torch.Generator(device="cuda").manual_seed(1)
    x = _batch(b, n, g)
    if b > 2:
        x["mask"][-1] = False   # one example without tokens (its cond rows are masked)
    limits = torch.linspace(0.1, 3.0, DIST - 1, device="cuda")
    feats = _dense(x, limits)
    k = feats.shape[-1]
    ts = [torch.rand(b, device="cuda", generator=g), torch.rand(b, device="cuda", generator=g)]

    def p(*s, scale=0.1, one=False):
        v = torch.randn(*s, device="cuda", generator=g) * scale
        return (v + 1 if one else v).requires_grad_()

    w, lnw = p(H, k), p(H, one=True)
    cps = [p(C, 2 * TW, scale=0.06), p(C, one=True), p(C, one=True), p(H, C, scale=0.06), p(H), p(H, C, scale=0.06)]
    eps = 1e-5
    rng = torch.randn(b, n, n, H, device="cuda", generator=g, dtype=torch.float64)
    leaves = [w, lnw, *cps]
    spec = ops.CondTimes(ts, [0, TW], [TW, TW], [-float(torch.log(torch.tensor(2000.0)) / (TW // 2 - 1))] * 2, 2000.0,
                         2 * TW, (eps, eps))
    out = ops.pair_embed_cond(x["mask"], _spec(x, limits), spec, eps, eps, w, lnw, cps)
    (out.double() * rng).sum().backward()
    eng = [out.detach()] + [t.grad.clone() for t in leaves]

    def run(recipe, dtype):
        lv = [t.detach().to(dtype).requires_grad_() for t in leaves]
        gamma, beta = _cond_reference(ts, x["mask"], *lv[2:], eps, recipe)
        z = _reference(feats, x["mask"], lv[0], lv[1], gamma, beta, eps, recipe)
        (z.double() * rng).sum().backward()
        return [z.detach()] + [t.grad for t in lv]

    exact = run("fp64", torch.float64)
    upstream = run("bf16", torch.float32)
    names = ["z", "dW", "d ln weight", "d cond W", "d cond ln", "d norm_cond", "d to_gamma W", "d to_gamma b", "d to_beta W"]
    for name, e, u, r in zip(names, eng, upstream, exact, strict=True):
        er, em = _err(e, r)
        ur, um = _err(u, r)
        assert er <= 2 * ur + 1e-6 and em <= 4 * um + 1e-6, f"{name}: engine rms {er:.2e} max {em:.2e}, bf16 recipe rms {ur:.2e} max {um:.2e}"
