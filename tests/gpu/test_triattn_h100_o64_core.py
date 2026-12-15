"""H100 TriangleAttention fp16 inference core at L % 128 == 64 (``triattn_h16_o64_sm90.cu``: 64-key tail pipeline, four-row tail tasks): vs an fp64
reference with masks, B > 1 and row counts that are not multiples of 2 / 4, each next to the base core (tail-tile copy, padded bias) built from its own
unmodified source in the same process (the o64 error must not exceed the base's by more than a noise margin)."""

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _ref(q, k, v, bias, scale):
    out = []
    for n in range(q.shape[1]):
        s = torch.einsum("bqhd,bkhd->bhqk", q[:, n].double(), k[:, n].double()) * scale + bias.double() * scale
        p = torch.nan_to_num(torch.softmax(s, -1), nan=0.0)
        out.append(torch.einsum("bhqk,bkhd->bqhd", p, v[:, n].double()))
    return torch.stack(out, 1)


def _err(a, b):
    d = a.double() - b
    return (d.pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item(), d.abs().max().item()


@pytest.mark.parametrize("dh", [32, 16])
@pytest.mark.parametrize("L", [64, 192, 320, 448])
@pytest.mark.parametrize("B,N,H,masked,seed", [(1, 96, 4, False, 0), (2, 37, 4, True, 1), (1, 5, 4, False, 2), (3, 7, 2, True, 3), (1, 1, 4, False, 4)])
def test_o64_core_vs_fp64_and_base(dh: int, L: int, B: int, N: int, H: int, masked: bool, seed: int) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    torch.manual_seed(seed)
    dev = "cuda"
    q, k, v = (torch.randn(B, N, L, H, dh, device=dev).half() for _ in range(3))
    bias = (torch.randn(B, H, L, L, device=dev) * 2).half()
    kw = {}
    if masked:
        mask = torch.rand(B, L, device=dev) > 0.3
        mask[:, 0] = True
        mask[0, L // 2 :] = False  # dead trailing key tiles in one batch element
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
        kw = dict(key_mask=mask.contiguous())
    bp = t64.pad_bias(bias)
    sc = dh**-0.5
    ref = _ref(q, k, v, bias, sc)
    ob = t64.core_h16().triattn_fwd_h16(q, k, v, bp, sc, False, **kw)[0]
    on = t64.core_o64().triattn_fwd_o64(q, k, v, bp, sc, False, **kw)[0]
    (rb, mb), (rn, mn) = _err(ob, ref), _err(on, ref)
    assert rn < max(1.5 * rb, 3e-3), (rn, rb)
    assert mn < max(2.0 * mb, 2e-2), (mn, mb)
    # lse / gate paths agree with the base to fp16 noise
    lse_n = t64.core_o64().triattn_fwd_o64(q, k, v, bp, sc, True, **kw)[1]
    lse_b = t64.core_h16().triattn_fwd_h16(q, k, v, bp, sc, True, **kw)[1]
    assert (lse_n - lse_b).abs().max().item() < 5e-2
