"""The rfd4-proteina-psk pieces on H100 against fp64: the single-to-pair write kernels (``kernels/rfd4_pair_write``) and the D384
bidirectional TriMul on the hidden != pair kernels (``h100_b200style.BIDIR_TUNED``), with and without masked-row skipping."""

from __future__ import annotations

import copy

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 kernels"
)


def _rel_rms(a: torch.Tensor, r: torch.Tensor) -> float:
    return ((a.double() - r).square().mean().sqrt() / r.square().mean().sqrt()).item()


def _mask(lengths, n):
    mask = torch.zeros(len(lengths), n, dtype=torch.bool, device="cuda")
    for b, length in enumerate(lengths):
        mask[b, :length] = True
    return mask


def test_pair_write_matches_fp64_at_or_below_torch_bf16():
    from foldjet_engine.kernels.rfd4_pair_write.cuda import ops

    torch.manual_seed(0)
    b, n, d = 2, 128, 384
    mask = _mask([128, 90], n)
    z = torch.randn(b, n, n, d, device="cuda").bfloat16().requires_grad_()
    pp = torch.randn(b, n, 2 * d, device="cuda").bfloat16().requires_grad_()
    dy = torch.randn(b, n, n, d, device="cuda").bfloat16()
    assert ops.serves(z, pp, mask)

    def reference(dtype):
        pi, pj = pp.to(dtype).chunk(2, -1)
        m = (mask[:, None, :] & mask[:, :, None])[..., None].to(dtype)
        return (z.to(dtype) + pi[:, None, :, :] * pj[:, :, None, :]) * m

    def run(fn):
        z.grad = pp.grad = None
        y = fn()
        y.backward(dy.to(y.dtype))
        return y.detach(), z.grad.clone(), pp.grad.clone()

    exact = [t.double() for t in run(lambda: reference(torch.float64))]
    kernel = run(lambda: ops.pair_write(z, pp, mask))
    torch_bf16 = run(lambda: reference(torch.bfloat16))
    for name, k, t, r in zip(("z1", "dz", "dpp"), kernel, torch_bf16, exact, strict=True):
        assert _rel_rms(k, r) <= _rel_rms(t, r) * 1.05 + 1e-7, name
    assert torch.equal(kernel[1], torch_bf16[1])  # dz = dz1 m_i m_j: exact in both


@pytest.mark.parametrize("skip", [True, False])
def test_bidirectional_d384_tuned_matches_fp64(skip):
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as K
    from foldjet_engine.modules.triangle import BidirectionalTriangleMultiplication

    assert (384, 768) in K.BIDIR_TUNED
    torch.manual_seed(0)
    b, n, d = 2, 256, 384
    module = BidirectionalTriangleMultiplication(d, d_hidden=d, p_drop=0.0)
    with torch.no_grad():
        for p in module.parameters():
            if p.ndim == 2:
                p.normal_(0, 0.05)
        module.ln_pair.bias.zero_()
        module.ln_out.bias.zero_()
    module.skip_masked_rows = skip
    reference = copy.deepcopy(module).double().set_backend("pytorch").cuda()
    module = module.cuda()
    module.set_master_weights()
    module.set_backend("cuda")
    mask = _mask([256, 150], n)
    pair_mask = (mask[:, :, None] & mask[:, None, :])[..., None]
    x = (torch.randn(b, n, n, d, device="cuda") * pair_mask).bfloat16()
    dy = (torch.randn(b, n, n, d, device="cuda") * pair_mask).bfloat16()

    def run(mod, xin):
        xin = xin.detach().requires_grad_()
        for p in mod.parameters():
            p.grad = None
        y = mod(xin, mask)
        y.backward(dy.to(y.dtype))
        return [y.detach(), xin.grad] + [p.grad for p in mod.parameters() if p.requires_grad]

    with torch.autocast("cuda", torch.bfloat16):
        got = run(module, x)
    exact = [t.double() for t in run(reference, x.double())]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        inferred = module(x, mask)
    names = ["y", "dx"] + [name for name, p in module.named_parameters() if p.requires_grad]
    for name, g, r in zip(names, got, exact, strict=True):
        assert _rel_rms(g, r) < 1e-2, name   # bf16 activations: 3e-3 .. 6e-3 measured
    assert _rel_rms(inferred, exact[0]) < 1e-2
