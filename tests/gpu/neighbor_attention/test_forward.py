"""Fused neighbour attention against an fp64 reference: no worse than the bf16 autocast ops it replaces."""

import pytest
import torch

from foldjet_engine.modules.neighbor_attention import _reference, neighbor_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _autocast_path(q, k, v, nbr, valid, pair, wb, wv):
    """The unfused ops as the model runs them under bf16 autocast."""
    B, P, hd = q.shape
    K, H = nbr.shape[2], wb.shape[0]
    dh, c = hd // H, wv.shape[0] // H
    flat = nbr.flatten(1)[..., None].expand(-1, -1, hd)
    kg, vg = k.gather(1, flat).view(B, P, K, H, dh), v.gather(1, flat).view(B, P, K, H, dh)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = torch.einsum("bphd,bpkhd->bpkh", q.view(B, P, H, dh), kg).float() / dh ** 0.5
        logits = logits + torch.nn.functional.linear(pair, wb).float()
        a = torch.softmax(logits.masked_fill(~valid[..., None], float("-inf")), dim=2).nan_to_num(0.0)
        o = torch.einsum("bpkh,bpkhd->bphd", a.to(vg.dtype), vg).reshape(B, P, hd)
        op = torch.einsum("bpkh,bpkhc->bphc", a, torch.nn.functional.linear(pair, wv).view(B, P, K, H, c)).reshape(B, P, -1)
    return o, op


@pytest.mark.parametrize("B,P,K", [(1, 64, 32), (2, 1024, 32), (3, 777, 24), (1, 20, 8)])
def test_matches_fp64(B, P, K):
    torch.manual_seed(P + K)
    H, dh, dp, c = 8, 32, 64, 16
    q, k, v = torch.randn(B, P, 3 * H * dh, device="cuda", dtype=torch.bfloat16).chunk(3, -1)  # non-contiguous, as a model passes them
    nbr = torch.randint(0, P, (B, P, K), device="cuda")
    valid = torch.rand(B, P, K, device="cuda") > 0.1
    valid[:, :3] = False  # atoms without a neighbour
    pair = torch.randn(B, P, K, dp, device="cuda")
    wb, wv = torch.randn(H, dp, device="cuda") * 0.1, torch.randn(H * c, dp, device="cuda") * 0.1
    with torch.no_grad():
        exact = _reference(q.double(), k.double(), v.double(), nbr, valid, pair.double(), wb.double(), wv.double())
        torch_path = _autocast_path(q, k, v, nbr, valid, pair, wb, wv)
        fused = neighbor_attention(q, k, v, nbr, valid, pair, wb, wv)
    for name, e, t, f in zip(("o", "op"), exact, torch_path, fused, strict=False):
        rms = lambda x, e=e: ((x.double() - e).pow(2).mean().sqrt() / e.pow(2).mean().sqrt()).item()
        print(f"{name} B{B} P{P} K{K}: rms torch {rms(t):.2e} fused {rms(f):.2e}")
        assert torch.isfinite(f).all()
        assert rms(f) <= 1.5 * rms(t) + 1e-4
        assert (f[:, :3] == 0).all()
