"""H100 TriangleAttention fp16 wgmma core of 64-channel heads at lengths that are multiples of 64, not of 128
(``h100_sources/triattn_d64_n64_sm90.cu``, ``h100_dh.ext_d64_n64``):

- the core against an fp64 reference of the same fp16 operands: masked keys, a fully masked sample half, a query row without an attended key
  (u = 0), a gate bias; every pair row, so both task kinds and the padding rows of the last task are covered;
- the module route at odd lengths (AF3 d512 x 8 heads, RF3, Chai-1, Chai-1 confidence, both nodes) against the fp32 PyTorch module.
"""

import copy

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_dh
from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import (
    TriangleAttentionAF3,
    TriangleAttentionChai1,
    TriangleAttentionChai1Confidence,
    TriangleAttentionRF3,
)

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _operands(L: int, H: int, seed: int):
    D, B = 64, 2
    scale = D**-0.5
    g = torch.Generator(device="cuda").manual_seed(seed)
    proj = torch.randn(B * L * L, 4 * H * D, device="cuda", generator=g).half()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[1, L // 2 :] = False
    mask[1, 3] = False
    bias = 2 * torch.randn(B, H, L, L, device="cuda", generator=g)
    bias[0, :, 7, :] = float("-inf")  # query 7 of sample 0: no attended key
    bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
    sbias = (bias / scale).half().contiguous()
    gb = torch.randn(H * D, device="cuda", generator=g)
    return B, D, scale, proj, mask, sbias, gb


@pytest.mark.parametrize(("L", "H"), [(192, 4), (320, 8), (448, 4), (576, 4), (704, 2)])
def test_core_matches_fp64(L: int, H: int) -> None:
    _needs_h100()
    B, D, scale, proj, mask, sbias, gb = _operands(L, H, 11)
    ext = h100_dh.ext_d64_n64()
    kt = hs.key_tiles(mask, L, ext.KEY_TILE)

    def run(kt):
        return ext.triattn_d64_forward(proj, sbias, gb, H, scale, kt)

    u = run(kt)
    assert torch.equal(u, run(kt))  # deterministic
    assert torch.equal(u, run(None))  # the skipped tiles change nothing
    assert torch.isfinite(u).all()
    P = proj.view(B, L, L, 4, H, D).double()
    for b in range(B):
        for n in range(L):
            q, k, v, gt = (P[b, n, :, i].permute(1, 0, 2) for i in range(4))  # [H, L, D]
            s = torch.einsum("hqd,hkd->hqk", q, k) * scale + sbias[b].double() * scale
            p = torch.softmax(s, -1).nan_to_num(0.0)
            o = torch.einsum("hqk,hkd->hqd", p, v)
            ref = torch.sigmoid(gt + gb.view(H, 1, D).double()) * o
            got = u.view(B, L, L, H, D)[b, n].permute(1, 0, 2).double()
            err = (got - ref).abs()
            assert err.max() < 1.5e-2 and err.pow(2).mean().sqrt() < 2e-3, (b, n, err.max().item())
    assert u.view(B, L, L, H, D)[0, :, 7].abs().max() == 0


def _module(cls, d: int, h: int, kw: dict, starting: bool):
    torch.manual_seed(0)
    m = cls(d, h, starting=starting, master_weights=True, backend="cuda", **kw).cuda().eval()
    with torch.no_grad():
        randomize(m, torch.Generator(device="cuda").manual_seed(1))
    return m


@pytest.mark.parametrize(
    "cls,d,h,kw",
    [
        (TriangleAttentionAF3, 512, 8, {}),
        (TriangleAttentionRF3, 64, 4, {"d_hidden": 256}),
        (TriangleAttentionChai1, 256, 4, {}),
        (TriangleAttentionChai1Confidence, 256, 4, {}),
    ],
)
@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L", [192, 320])
def test_module_route_odd(cls, d: int, h: int, kw: dict, starting: bool, L: int) -> None:
    _needs_h100()
    m = _module(cls, d, h, kw, starting)
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(1, L, L, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[:, L - 40 :] = False
    mask[:, 5] = False
    ref_m = copy.deepcopy(m).float().set_backend("pytorch")
    with torch.no_grad():
        assert m._cuda_route(x, mask)[0] == "dh"
        assert h100_dh.wgmma_d64(L, 64)
        out = m(x, mask)
        assert torch.equal(out, m(x, mask))  # deterministic
        ref = ref_m(x.float(), mask)
    upd, ref_upd = out.float() - x.float(), ref - x.float()
    assert torch.isfinite(out).all()
    err = (upd - ref_upd).norm() / ref_upd.norm()
    assert err < 1.5e-2, err


def test_route_split() -> None:
    assert [h100_dh.use_n64(L) for L in (192, 256, 1024, 1088, 1984, 2048)] == [True, False, False, True, True, False]
    assert not h100_dh.wgmma_d64(64, 64) and not h100_dh.wgmma_d64(192, 32)


def test_core_refuses_an_even_block_count() -> None:
    _needs_h100()
    _, _, scale, proj, _, sbias, gb = _operands(256, 2, 7)
    with pytest.raises(RuntimeError, match="odd multiple"):
        h100_dh.ext_d64_n64().triattn_d64_forward(proj, sbias, gb, 2, scale, None)


@pytest.mark.parametrize(("C", "H"), [(256, 4), (512, 8)])
@pytest.mark.parametrize("L", [192, 576])
@pytest.mark.parametrize(("trans", "flip"), [(False, False), (True, False), (True, True)])
def test_front_matches_fp64(C: int, H: int, L: int, trans: bool, flip: bool) -> None:
    """``h100_dh.ext_d64_front_n64``: y in the attention's row layout and the head-major bias (from those rows, or ``flip``: from the pair
    as it is), two samples, masked keys."""
    _needs_h100()
    B, eps, scale = 2, 1e-5, 0.125
    g = torch.Generator(device="cuda").manual_seed(L + C)
    x = torch.randn(B * L * L, C, device="cuda", generator=g).bfloat16()
    w = 1 + 0.2 * torch.randn(C, device="cuda", generator=g)
    b = 0.1 * torch.randn(C, device="cuda", generator=g)
    wb = torch.zeros(8, C, device="cuda", dtype=torch.float16)
    wb[:H] = (torch.randn(H, C, device="cuda", generator=g) / C**0.5).half()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[1, L - 40 :] = False
    mask[:, 5] = False
    ext = h100_dh.ext_d64_front_n64()
    y, sbias = ext.ln_bias(x, w, b, wb, mask, eps, L, trans, flip, H, scale)
    y2, sbias2 = ext.ln_bias(x, w, b, wb, mask, eps, L, trans, flip, H, scale)
    assert torch.equal(y, y2) and torch.equal(sbias, sbias2)  # deterministic
    ln = torch.nn.functional.layer_norm(x.double(), (C,), w.double(), b.double(), eps).view(B, L, L, C)
    rows = ln.transpose(1, 2) if trans else ln
    err = (y.double().view(B, L, L, C) - rows).abs()
    assert err.max() < 4e-3 and err.pow(2).mean().sqrt() < 6e-4, err.max().item()
    src = ln if flip else rows
    ref = torch.einsum("bijc,hc->bhij", src.half().double(), wb[:H].double()) / scale
    keep = mask[:, None, None, :].expand_as(ref)
    assert torch.equal(torch.isneginf(sbias), ~keep)
    err = (sbias.double() - ref)[keep].abs()
    assert err.max() < 7e-2 and err.pow(2).mean().sqrt() < 6e-3, err.max().item()
