"""``kernels/design_glue``: ESM-C's one-launch rotary against the torch statements it replaces (forward and backward bit-equal)."""
from foldjet_engine import _switches as _sw

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _reference(x, cos, sin):
    cos = cos[: x.size(1)].unsqueeze(1).repeat(1, 1, 2)
    sin = sin[: x.size(1)].unsqueeze(1).repeat(1, 1, 2)
    return x * cos + _rotate_half(x) * sin


@pytest.mark.parametrize("shape", [(4, 62, 40, 64), (1, 193, 40, 64), (2, 7, 3, 32)])
def test_esmc_rope_bit_equal_to_torch(shape):
    from foldjet_engine.kernels import design_glue

    torch.manual_seed(0)
    dev = "cuda"
    b, length, h, d = shape
    qkv = torch.randn(b, length, 3 * h * d, device=dev, dtype=torch.bfloat16)
    q, k, _ = (t.unflatten(-1, (h, d)).requires_grad_() for t in qkv.chunk(3, dim=-1))  # strided views, as the attention hands them
    freqs = torch.outer(torch.arange(length + 5, device=dev, dtype=torch.float32), 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=dev).float() / d)))
    cos, sin = freqs.cos().bfloat16(), freqs.sin().bfloat16()
    q2, k2 = q.detach().clone().requires_grad_(), k.detach().clone().requires_grad_()
    qr, kr = _reference(q2, cos, sin), _reference(k2, cos, sin)
    qo, ko = design_glue.esmc_rope(q, k, cos[:length], sin[:length])
    assert torch.equal(qo, qr) and torch.equal(ko, kr)
    gq, gk = torch.randn_like(qr), torch.randn_like(kr)
    ((qr * gq).sum() + (kr * gk).sum()).backward()
    ((qo * gq).sum() + (ko * gk).sum()).backward()
    assert torch.equal(q.grad, q2.grad) and torch.equal(k.grad, k2.grad)


def _rms_max(a, ref):
    d = (a.double() - ref.double())
    return d.pow(2).mean().sqrt().item() / ref.double().pow(2).mean().sqrt().item(), d.abs().max().item() / ref.double().abs().max().item()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("masked", [False, True])
def test_mini_triangular_update_glue_accuracy(dtype, masked, monkeypatch):
    """The glue launches against the torch statements: output and gradients, each measured against an fp64 evaluation of the same module."""
    import copy

    from foldjet_engine.modules.mini_triangle import MiniTriangularUpdate

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the H100 cuda backend")
    torch.manual_seed(1)
    n, d = 128, 128
    mod = MiniTriangularUpdate(d, backend="cuda").cuda()
    for p in mod.parameters():
        torch.nn.init.normal_(p, std=0.2 / p.shape[-1] ** 0.5 * 4)
    pair = torch.randn(1, n, n, d, device="cuda", dtype=dtype)
    mask = (torch.rand(1, n, device="cuda") > 0.15) if masked else None
    gout = torch.randn(1, n, n, d, device="cuda", dtype=dtype)

    def run(m, x, backend_env):
        monkeypatch.setitem(_sw.ENV, "FOLDJET_DESIGN_GLUE_OFF", backend_env)
        x = x.detach().clone().requires_grad_()
        out = m(x, mask)
        out.backward(gout.to(out.dtype))
        return out.detach(), x.grad, {k: v.grad.clone() for k, v in m.named_parameters()}

    ref64 = copy.deepcopy(mod).double()
    ref64.set_backend("pytorch")
    r_out, r_dx, r_dp = run(ref64, pair.double(), "")
    results = {}
    for name, env in (("glue", ""), ("torch", "mtu")):
        m = copy.deepcopy(mod)
        for p in m.parameters():
            p.grad = None
        results[name] = run(m, pair, env)
    for name, (out, dx, dp) in results.items():
        print(name, "out", _rms_max(out, r_out), "dx", _rms_max(dx, r_dx), "dW", max(_rms_max(dp[k], r_dp[k])[0] for k in dp))
    g, t = results["glue"], results["torch"]
    assert _rms_max(g[0], r_out)[0] <= 1.1 * _rms_max(t[0], r_out)[0] + 1e-6
    assert _rms_max(g[1], r_dx)[0] <= 1.1 * _rms_max(t[1], r_dx)[0] + 1e-6
    cat = lambda grads: torch.cat([grads[k].flatten().double() for k in sorted(grads)])
    assert _rms_max(cat(g[2]), cat(r_dp))[0] <= 1.25 * _rms_max(cat(t[2]), cat(r_dp))[0] + 1e-6  # all parameter gradients together


@pytest.mark.parametrize("name", ["swiglu", "esmc_swiglu"])
def test_swiglu_bit_equal_to_torch(name):
    import torch.nn.functional as F

    from foldjet_engine.kernels import design_glue

    torch.manual_seed(3)
    h = (torch.randn(4 * 62, 2 * 6912, device="cuda") * 3).bfloat16().requires_grad_()
    h2 = h.detach().clone().requires_grad_()
    a, b = h2.chunk(2, dim=-1)
    ref = F.silu(a) * b
    out = getattr(design_glue, name)(h)
    assert torch.equal(out, ref)
    g = torch.randn_like(ref)
    ref.backward(g)
    out.backward(g)
    assert torch.equal(h.grad, h2.grad), float((h.grad.float() - h2.grad.float()).abs().max())


def test_mini_triangular_update_pair_mask():
    """A [B, N, N] pair mask (BoltzGen hands the block one): the glue and the torch statements agree."""
    import copy

    from foldjet_engine.modules.mini_triangle import MiniTriangularUpdate

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the H100 cuda backend")
    torch.manual_seed(2)
    mod = MiniTriangularUpdate(128, backend="cuda").cuda()
    for p in mod.parameters():
        torch.nn.init.normal_(p, std=0.3 / p.shape[-1] ** 0.5 * 4)
    pair = torch.randn(1, 128, 128, 128, device="cuda", dtype=torch.bfloat16)
    pm = (torch.rand(1, 128, 128, device="cuda") > 0.2).to(pair.dtype)
    outs = []
    for env in ("", "mtu"):
        _sw.ENV["FOLDJET_DESIGN_GLUE_OFF"] = env
        m = copy.deepcopy(mod)
        x = pair.clone().requires_grad_()
        out = m(x, pm)
        out.sum().backward()
        outs.append((out.detach(), x.grad))
    _sw.ENV.pop("FOLDJET_DESIGN_GLUE_OFF")
    for a, b in zip(*outs, strict=True):
        assert (a.float() - b.float()).abs().max() <= 0.02 * b.float().abs().max()


def _err(a, ref):
    d = a.double() - ref.double()
    return d.pow(2).mean().sqrt().item() / ref.double().pow(2).mean().sqrt().item(), d.abs().max().item() / ref.double().abs().max().item()


@pytest.mark.parametrize("wdtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("rows", [248, 1])
def test_esmc_add_ln_accuracy_against_fp64(wdtype, bias, rows):
    """Residual add + LayerNorm of the ESM-C block, one launch: output and input gradients against fp64, not worse than the bf16 torch statements it replaces."""
    import torch.nn.functional as F

    from foldjet_engine.kernels import design_glue

    torch.manual_seed(4)
    dev, d, scale = "cuda", 2560, 1.0 + 0.5 * 3 ** 0.5
    x = torch.randn(rows, d, device=dev).bfloat16() * 2
    a = torch.randn(rows, d, device=dev).bfloat16() * 3
    w = (1 + 0.1 * torch.randn(d, device=dev)).to(wdtype)
    b = (0.1 * torch.randn(d, device=dev)).to(wdtype) if bias else None
    g2, gn = torch.randn(rows, d, device=dev).bfloat16(), torch.randn(rows, d, device=dev).bfloat16()

    def torch_path(xx, aa):
        x2 = xx + aa / scale
        return x2, F.layer_norm(x2.float(), (d,), w.float(), None if b is None else b.float(), 1e-5).bfloat16()

    xd, ad = x.double().requires_grad_(), a.double().requires_grad_()
    x2d = xd + ad / scale
    xnd = F.layer_norm(x2d, (d,), w.double(), None if b is None else b.double(), 1e-5)
    rdx, rda = torch.autograd.grad([x2d, xnd], [xd, ad], [g2.double(), gn.double()])
    res = {}
    for name in ("glue", "torch"):
        xx, aa = x.clone().requires_grad_(), a.clone().requires_grad_()
        x2, xn = design_glue.esmc_add_ln(xx, aa, w, b, scale) if name == "glue" else torch_path(xx, aa)
        dx, da = torch.autograd.grad([x2, xn], [xx, aa], [g2, gn])
        res[name] = [_err(x2.detach(), x2d.detach()), _err(xn.detach(), xnd.detach()), _err(dx, rdx), _err(da, rda)]
        print(name, res[name])
    for (gr, gm), (tr, tm) in zip(res["glue"], res["torch"], strict=True):
        assert gr <= 1.1 * tr + 1e-6 and gm <= 1.1 * tm + 1e-6


@pytest.mark.parametrize("wdtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(4, 62), (1, 193)])
def test_esmc_qk_rope_accuracy_against_fp64(wdtype, shape):
    """QK LayerNorm + rotary + v copy of the ESM-C attention, one launch: output and input gradient against fp64, not worse than the bf16 torch statements."""
    import torch.nn.functional as F

    from foldjet_engine.kernels import design_glue

    torch.manual_seed(5)
    dev, h, dh = "cuda", 40, 64
    d = h * dh
    batch, length = shape
    qkv = (torch.randn(batch * length, 3 * d, device=dev) * 2).bfloat16()
    wq = (1 + 0.1 * torch.randn(d, device=dev)).to(wdtype)
    wk = (1 + 0.1 * torch.randn(d, device=dev)).to(wdtype)
    freqs = torch.outer(torch.arange(length + 3, device=dev, dtype=torch.float32), 1.0 / (10000.0 ** (torch.arange(0, dh, 2, device=dev).float() / dh)))
    cos, sin = freqs.cos().bfloat16(), freqs.sin().bfloat16()
    gq, gk, gv = (torch.randn(batch, length, d, device=dev).bfloat16() for _ in range(3))

    def rot(x, c, s, dt):
        c = c[:length].unsqueeze(1).repeat(1, 1, 2).to(dt)
        s = s[:length].unsqueeze(1).repeat(1, 1, 2).to(dt)
        x1, x2 = x.chunk(2, dim=-1)
        return x * c + torch.cat((-x2, x1), dim=-1) * s

    def path(qkv_in, dt, w1, w2, bf):
        q, k, v = qkv_in.view(batch, length, 3 * d).chunk(3, dim=-1)
        q = F.layer_norm(q.to(torch.float32 if bf else dt), (d,), w1, None, 1e-5)
        k = F.layer_norm(k.to(torch.float32 if bf else dt), (d,), w2, None, 1e-5)
        if bf:
            q, k = q.bfloat16(), k.bfloat16()
        q = rot(q.view(batch, length, h, dh), cos, sin, dt).reshape(batch, length, d)
        k = rot(k.view(batch, length, h, dh), cos, sin, dt).reshape(batch, length, d)
        return q, k, v

    xd = qkv.double().requires_grad_()
    rq, rk, rv = path(xd, torch.float64, wq.double(), wk.double(), False)
    (rdx,) = torch.autograd.grad([rq, rk, rv], [xd], [gq.double(), gk.double(), gv.double()])
    res = {}
    for name in ("glue", "torch"):
        xx = qkv.clone().requires_grad_()
        if name == "glue":
            q, k, v = design_glue.esmc_qk_rope(xx, wq, wk, cos, sin, batch, length, dh)
        else:
            q, k, v = path(xx, torch.bfloat16, wq.float(), wk.float(), True)
        (dx,) = torch.autograd.grad([q, k, v], [xx], [gq, gk, gv])
        res[name] = [_err(q.detach(), rq.detach()), _err(k.detach(), rk.detach()), _err(v.detach(), rv.detach()), _err(dx, rdx)]
        print(name, res[name])
    for (gr, gm), (tr, tm) in zip(res["glue"], res["torch"], strict=True):
        assert gr <= 1.1 * tr + 1e-6 and gm <= 1.1 * tm + 1e-6
