"""RFD4-Proteina autoencoder blocks, trained on the engine's LayerNorm kernels (H100): forward and every gradient against fp64.

The reference is upstream's own ``MultiheadAttnAndTransition`` (layer_norm, no pair bias) in fp64; the bound is the error of upstream's
bf16 autocast run against the same reference (the accuracy standard, not bit-identity). ``k_layer_norm.bias`` is left out: softmax is
shift-invariant in k, so its gradient is zero up to rounding and a relative error means nothing.
"""

from __future__ import annotations

import copy

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

attn = pytest.importorskip("rfproteina.nn.modules.attn_n_transition")


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) kernels")
@pytest.mark.parametrize("layers", [1, 3])
def test_ae_trunk_matches_fp64_as_well_as_upstream_bf16(layers) -> None:
    from foldjet_engine.kernels.rfd4_ae.cuda import train_ops
    from foldjet_engine.modules import rfd4_ae

    torch.manual_seed(0)
    B, N = 2, 128
    blocks = torch.nn.ModuleList([attn.MultiheadAttnAndTransition(768, 64, 12, 128, True, True, False, False, True) for _ in range(layers)]).cuda()
    with torch.no_grad():
        for p in blocks.parameters():
            p.normal_(0, 0.03 if p.dim() > 1 else 0.1)
        for m in blocks.modules():
            if isinstance(m, torch.nn.LayerNorm) and m.weight is not None:
                m.weight.add_(1.0)
    eps = rfd4_ae._check(blocks[0])
    mask = torch.ones(B, N, dtype=torch.bool, device="cuda")
    mask[1, 100:] = False
    x = torch.randn(B, N, 768, device="cuda") * mask[..., None]
    cond = torch.randn(B, N, 128, device="cuda")
    dy = torch.randn(B, N, 768, device="cuda") * mask[..., None]

    def run(fn, dtype=None):
        for p in blocks.parameters():
            p.grad = None
        xi, ci = x.clone().requires_grad_(), cond.clone().requires_grad_()
        out = fn(xi, ci)
        out.backward(dy.to(out.dtype))
        grads = {n: p.grad.detach().float() for n, p in blocks.named_parameters() if "k_layer_norm.bias" not in n}
        return out.detach().float(), grads | {"x": xi.grad.float(), "cond": ci.grad.float()}

    reference = copy.deepcopy(blocks).double()

    def fp64(xi, ci):
        s = xi.double()
        for b in reference:
            s = b(s, None, ci.double(), mask)
        return s

    for p in reference.parameters():
        p.grad = None
    xr, cr = x.clone().requires_grad_(), cond.clone().requires_grad_()
    gold = fp64(xr, cr)
    gold.backward(dy.double())
    gold_grads = {n: p.grad.float() for n, p in reference.named_parameters() if "k_layer_norm.bias" not in n} | {"x": xr.grad.float(), "cond": cr.grad.float()}
    gold = gold.detach().float()

    def upstream(xi, ci):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = xi
            for b in blocks:
                s = b(s, None, ci, mask)
        return s

    def engine(xi, ci):
        return train_ops.ae_trunk([rfd4_ae._block_params(b) for b in blocks], xi, ci, mask, eps)

    def rms(a, b):
        return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30)).item()

    m = mask[..., None]
    out_u, grads_u = run(upstream)
    out_e, grads_e = run(engine)
    assert rms(out_e * m, gold * m) <= 5 * rms(out_u * m, gold * m)
    for name, g in grads_e.items():
        assert rms(g, gold_grads[name]) <= 3 * max(rms(grads_u[name], gold_grads[name]), 5e-3), name
