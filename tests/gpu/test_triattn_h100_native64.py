"""H100 native-64 TriangleAttention training kernels: the uniform 64-query forward cores (64-key and 128-key steps) and the 64-key-task key-side backward, at every multiple of 64
(128-multiples included), against fp64; the key-side native route is bit-equal to the tail-merged / original kernels."""

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

H, D = 4, 32


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _inputs(S: int, N: int):
    g = torch.Generator(device="cuda").manual_seed(S + N)
    q, k, v, do = (torch.randn(1, N, S, H, D, device="cuda", generator=g).bfloat16() for _ in range(4))
    bias = torch.randn(1, H, S, S, device="cuda", generator=g).bfloat16() * 3
    bias[..., S - 5 :] = float("-inf")
    return q, k, v, do, bias


def _rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return ((a.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


@pytest.mark.parametrize("core", ["n64", "n128", "n64d"])
@pytest.mark.parametrize("S", [64, 128, 192, 256, 320, 384, 576, 704, 832, 960])
@pytest.mark.parametrize("N", [8, 5, 3])
def test_native_forward_matches_fp64(core: str, S: int, N: int) -> None:
    _needs_h100()
    q, k, v, _, bias = _inputs(S, N)
    sb = t64.pad_bias(bias)
    ext = {"n64": t64._core_native, "n128": t64._core_native128, "n64d": t64._core_n64d}[core]()
    o, lse, _, _ = ext.triattn_fwd(q, k, v, sb, D**-0.5, True)
    s = (torch.einsum("bnqhd,bnkhd->bnhqk", q.double(), k.double()) + bias[:, None].double()) * D**-0.5
    ref = torch.einsum("bnhqk,bnkhd->bnqhd", torch.softmax(s, -1), v.double())
    assert _rel(o, ref) < 6e-3
    ref_lse = torch.logsumexp(s, -1) * 1.4426950408889634  # base 2, [1, N, H, S]
    assert (lse.double() - ref_lse).abs().max().item() < 5e-2


@pytest.mark.parametrize("S", [64, 128, 192, 256, 320, 448, 512])
@pytest.mark.parametrize("N", [None, -3, 5])
def test_native_key_side_bit_equal(S: int, N: int | None) -> None:
    _needs_h100()
    n = S if N is None else S + N if N < 0 else N
    q, k, v, do, bias = _inputs(S, n)
    sb = t64.pad_bias(bias)
    o, lse, _, _ = t64._core_bf16().triattn_fwd(q, k, v, sb, D**-0.5, True)
    delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
    e = t64._bwd()
    a = e.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D**-0.5)
    b = e.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D**-0.5, None, None, True)
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)
    if S % 128 == 0:  # the original 128-key kernel
        c = hs._bwd().triattn_bwd_kv(q, k, v, bias, do, lse, delta, D**-0.5)
        for x, y in zip(b, c, strict=True):
            assert torch.equal(x, y)


@pytest.mark.parametrize("S,N,H", [(192, 8, 4), (192, 40, 4), (320, 33, 2), (448, 64, 4), (128, 16, 4)])
def test_bwd_q_stream_k_matches(S: int, N: int, H: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stream-K partition of the query-side backward (TB_SK=1: every CTA the same number of (tile, 8-row group) units, slab = the CTA's ordinal on a
    tile) against the static slabs: dq bitwise equal, dbias within fp32 summation order, repeatable bit for bit."""
    _needs_h100()
    g = torch.Generator(device="cuda").manual_seed(S + N)
    q, k, v, do = (torch.randn(1, N, S, H, D, device="cuda", generator=g).bfloat16() for _ in range(4))
    bias = torch.randn(1, H, S, S, device="cuda", generator=g).bfloat16()
    sb = t64.pad_bias(bias)
    o, lse, _, _ = t64._core_bf16().triattn_fwd(q, k, v, sb, D**-0.5, True)
    e = t64._bwd()
    delta = e.triattn_delta(do, o.view(1, N, S, H, D))

    def run():
        d = torch.zeros(1, H, S, S, device="cuda")
        return e.triattn_bwd_q(q, k, v, sb, do, lse, delta, D**-0.5, d, None, 0).float(), d

    monkeypatch.delenv("TB_SK", raising=False)
    dq0, db0 = run()
    monkeypatch.setenv("TB_SK", "1")
    dq1, db1 = run()
    dq2, db2 = run()
    assert torch.equal(dq0, dq1) and torch.equal(dq1, dq2)
    assert torch.equal(db1, db2), "not deterministic"
    assert (db1 - db0).pow(2).mean().sqrt() <= 1e-5 * db0.pow(2).mean().sqrt()
