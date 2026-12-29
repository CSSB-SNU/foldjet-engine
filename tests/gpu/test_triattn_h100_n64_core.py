"""H100 TriangleAttention fp16 inference core with native 64-granular tiles (``triattn_h16_n64_sm90.cu``), every multiple of 64: vs an fp64 reference
with masks, B > 1 and row counts that are not multiples of 2 / 6, each next to the base core (tail-tile copy, padded bias) built from its own unmodified
source in the same process (the native error must not exceed the base's by more than a noise margin); the lse and gate outputs against the base; the
dispatch (``fwd_odd`` / ``infer_route``)."""

import pytest
import torch

from foldjet_engine import _switches as _sw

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


def _inputs(B, N, L, H, dh, masked, seed):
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
        kw = {"key_mask": mask.contiguous()}
    return q, k, v, bias, kw


@pytest.mark.parametrize("core_name", ["core_n64", "core_n64d", "core_n64q"])
@pytest.mark.parametrize("dh", [32, 16])
@pytest.mark.parametrize("L", [64, 128, 192, 256, 320, 384, 448, 512, 640])
@pytest.mark.parametrize(
    "B,N,H,masked,seed", [(1, 96, 4, False, 0), (2, 37, 4, True, 1), (1, 5, 4, False, 2), (3, 7, 2, True, 3), (1, 1, 4, False, 4)]
)
def test_n64_core_vs_fp64_and_base(core_name: str, dh: int, L: int, B: int, N: int, H: int, masked: bool, seed: int) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    q, k, v, bias, kw = _inputs(B, N, L, H, dh, masked, seed)
    bp = t64.pad_bias(bias)
    sc = dh**-0.5
    ref = _ref(q, k, v, bias, sc)
    ob = t64.core_h16().triattn_fwd_h16(q, k, v, bp, sc, False, **kw)[0]
    core = getattr(t64, core_name)()
    on = core.triattn_fwd_n64(q, k, v, bp, sc, False, **kw)[0]
    (rb, mb), (rn, mn) = _err(ob, ref), _err(on, ref)
    assert rn < max(1.5 * rb, 3e-3), (rn, rb)
    assert mn < max(2.0 * mb, 2e-2), (mn, mb)
    # the unpadded bias is read as it is
    on2 = core.triattn_fwd_n64(q, k, v, bias.contiguous(), sc, False, **kw)[0]
    assert torch.equal(on, on2)
    # lse path agrees with the base to fp16 noise
    lse_n = core.triattn_fwd_n64(q, k, v, bp, sc, True, **kw)[1]
    lse_b = t64.core_h16().triattn_fwd_h16(q, k, v, bp, sc, True, **kw)[1]
    assert (lse_n - lse_b).abs().max().item() < 5e-2


@pytest.mark.parametrize("core_name", ["core_n64", "core_n64d", "core_n64q"])
@pytest.mark.parametrize("dh", [32, 16])
@pytest.mark.parametrize("L", [192, 256])
def test_n64_core_gate_matches_base(core_name: str, dh: int, L: int) -> None:
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    B, N, H = 1, 37, 4
    q, k, v, bias, kw = _inputs(B, N, L, H, dh, True, 5)
    gate = torch.randn(B, N, L, H, dh, device="cuda").half()
    bp = t64.pad_bias(bias)
    sc = dh**-0.5
    ub = t64.core_h16().triattn_fwd_h16(q, k, v, bp, sc, False, gate, False, **kw)[3]
    un = getattr(t64, core_name)().triattn_fwd_n64(q, k, v, bp, sc, False, gate, False, **kw)[3]
    assert (ub.float() - un.float()).abs().max().item() < 2e-2


@pytest.mark.parametrize("L", [192, 256, 320, 448, 576])
@pytest.mark.parametrize("B,N,H,masked,seed", [(1, 96, 4, False, 0), (2, 37, 4, True, 1), (3, 7, 2, True, 3)])
def test_n64_core_bias_transposed_is_the_same_read(L: int, B: int, N: int, H: int, masked: bool, seed: int) -> None:
    """16-channel heads, AF3's ending node: a bias stored [B, H, key, query] and read through ldmatrix.trans gives the bits of the same bias stored [B, H, query, key]."""
    _needs_h100()
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    q, k, v, bias, kw = _inputs(B, N, L, H, 16, masked, seed)
    gate = torch.randn(B, N, L, H, 16, device="cuda").half()
    core = t64.core_n64d()
    bias = bias.contiguous()
    stored = bias.transpose(-1, -2).contiguous()
    plain = core.triattn_fwd_n64(q, k, v, bias, 0.25, False, gate, True, **kw)
    trans = core.triattn_fwd_n64(q, k, v, stored, 0.25, False, gate, True, bias_transposed=True, **kw)
    assert torch.equal(plain[0], trans[0])
    assert torch.equal(plain[3], trans[3])


def test_infer_route_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

    monkeypatch.delitem(_sw.ENV, "FJE_T64_INFER", raising=False)
    assert [t64.infer_route(L) for L in (64, 128, 192, 704, 960, 1024, 1088)] == ["n64", "tail", "n64", "n64", "n64", "tail", "tail"]
    assert [t64.infer_route(L, 16) for L in (192, 576, 704, 960, 1024)] == ["n64", "n64", "n64", "n64", "tail"]
    assert t64.infer_route(192, 64) == "tail"
    monkeypatch.setitem(_sw.ENV, "FJE_T64_INFER", "tail")
    assert t64.infer_route(192) == "tail"
    monkeypatch.setitem(_sw.ENV, "FJE_T64_INFER", "n64")
    assert t64.infer_route(256) == "n64"
