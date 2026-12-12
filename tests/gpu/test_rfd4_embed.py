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
