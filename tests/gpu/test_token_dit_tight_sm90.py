"""The H100 token DiT inference served at a TIGHT extent (a multiple of 16, not of 64: 144, 160, 176, ...), bf16 (master) and fp32, and what the tight
extent must not change: the call is served (not refused) and as accurate as the 64-multiples beside it against the pytorch backend; the real rows of a
call at the tight extent equal those of the same call padded to the 64-multiple with the pad keys masked (bf16: bitwise; fp32: TF32 GEMM tiling only)."""

from __future__ import annotations

import copy
import typing

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules.token_dit import TokenDiTProtenix

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


needs_h100 = pytest.mark.skipif(not _h100(), reason="H100 (sm_90) token DiT")


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float(((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item())


def _module(dtype: str, d_pair: int):
    module = TokenDiTProtenix(d_single=768, d_cond=384, d_pair=d_pair, n_head=16, n=2).cuda().float()
    C.randomize(module, torch.Generator(device="cuda").manual_seed(0))
    out: typing.Any = C.cast(module, dtype)
    return out


def _inputs(m, length: int, dtype: torch.dtype, samples: int = 5):
    g = torch.Generator(device="cuda").manual_seed(1)
    return m.make_inputs(length=length, samples=samples, depth=None, dtype=dtype, device="cuda", generator=g)


def _ctx(dtype: str):
    return torch.autocast("cuda", dtype=torch.bfloat16) if dtype == "master" else torch.autocast("cuda", enabled=False)


def _pad(inp: dict, L: int, Lp: int) -> dict:
    out = {}
    for k, v in inp.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
        elif v.dtype is torch.bool:
            z = torch.zeros(*v.shape[:-1], Lp, dtype=v.dtype, device=v.device)
            z[..., :L] = v
            out[k] = z
        elif v.ndim >= 3 and v.shape[-2] == L and v.shape[-3] == L:
            z = torch.zeros(*v.shape[:-3], Lp, Lp, v.shape[-1], dtype=v.dtype, device=v.device)
            z[..., :L, :L, :] = v
            out[k] = z
        elif v.ndim >= 3 and v.shape[-2] == L:
            z = torch.zeros(*v.shape[:-2], Lp, v.shape[-1], dtype=v.dtype, device=v.device)
            z[..., :L, :] = v
            out[k] = z
        else:
            out[k] = v
    return out


@needs_h100
@pytest.mark.parametrize("dtype,act", [("master", torch.bfloat16), ("float32", torch.float32)])
@pytest.mark.parametrize("d_pair", [128, 256])
def test_tight_extent_served_and_accurate(dtype: str, act: torch.dtype, d_pair: int) -> None:
    if dtype == "float32" and d_pair != 128:
        pytest.skip("fp32 at pair 256: its pair-bias rows take L % 32; served at the 64-multiples only")
    base = _module(dtype, d_pair).eval()
    errs = {}
    for L in (128, 144, 160, 176, 192, 208, 256):
        cuda, ref = copy.deepcopy(base).set_backend("cuda"), copy.deepcopy(base).set_backend("pytorch")
        inp = _inputs(cuda, L, act)
        with torch.no_grad(), _ctx(dtype):
            assert cuda.unsupported(**inp) is None, f"L={L}: {cuda.unsupported(**inp)}"
            y, y0 = cuda(**inp), ref(**inp)
        assert y.shape == y0.shape and torch.isfinite(y).all()
        errs[L] = _rel(y, y0)
    neighbours = max(errs[128], errs[192], errs[256])
    for L in (144, 160, 176, 208):
        assert errs[L] <= 2.0 * neighbours + 1e-4, errs


@needs_h100
@pytest.mark.parametrize("dtype,act", [("master", torch.bfloat16), ("float32", torch.float32)])
@pytest.mark.parametrize("real,tight", [(130, 144), (160, 160), (176, 176)])
def test_tight_extent_equals_bucket_padded_call(dtype: str, act: torch.dtype, real: int, tight: int) -> None:
    """``real`` tokens at the tight extent (rows past ``real`` masked) vs the same tokens at the 64-bucket: the real rows agree."""
    base = _module(dtype, 128).eval()
    bucket = -(-real // 64) * 64
    cuda = copy.deepcopy(base).set_backend("cuda")
    inp = _inputs(cuda, tight, act)
    for k, v in inp.items():
        if isinstance(v, torch.Tensor) and v.dtype is torch.bool:
            v[..., real:] = False
    padded = _pad(inp, tight, bucket)
    with torch.no_grad(), _ctx(dtype):
        assert cuda.unsupported(**inp) is None and cuda.unsupported(**padded) is None
        y_t, y_b = cuda(**inp)[..., :real, :], cuda(**padded)[..., :real, :]
    assert torch.isfinite(y_t).all()
    if dtype == "master":
        assert torch.equal(y_t, y_b)
    else:
        assert _rel(y_t, y_b) < 5e-4
