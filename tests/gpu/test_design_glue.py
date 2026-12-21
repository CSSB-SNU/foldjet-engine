"""``kernels/design_glue``: ESM-C's one-launch rotary against the torch statements it replaces (forward and backward bit-equal)."""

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
        monkeypatch.setenv("FOLDJET_DESIGN_GLUE_OFF", backend_env)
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


def test_swiglu_bit_equal_to_torch():
    import torch.nn.functional as F

    from foldjet_engine.kernels import design_glue

    torch.manual_seed(3)
    h = (torch.randn(4 * 62, 2 * 6912, device="cuda") * 3).bfloat16().requires_grad_()
    h2 = h.detach().clone().requires_grad_()
    a, b = h2.chunk(2, dim=-1)
    ref = F.silu(a) * b
    out = design_glue.swiglu(h)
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
        os.environ["FOLDJET_DESIGN_GLUE_OFF"] = env
        m = copy.deepcopy(mod)
        x = pair.clone().requires_grad_()
        out = m(x, pm)
        out.sum().backward()
        outs.append((out.detach(), x.grad))
    os.environ.pop("FOLDJET_DESIGN_GLUE_OFF")
    for a, b in zip(*outs, strict=True):
        assert (a.float() - b.float()).abs().max() <= 0.02 * b.float().abs().max()
