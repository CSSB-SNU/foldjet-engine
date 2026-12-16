"""The H100 token DiT served natively at the odd multiples of 64 (192, 320, ...): inference and training, bf16 (master) and fp32, against the
pytorch backend; the error at an odd length is as small as at the 128-multiples beside it, and the call is served (not refused)."""

from __future__ import annotations

import copy
import typing

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules.token_dit import TokenDiTProtenix

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

LENGTHS = (128, 192, 256, 320)


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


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


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) token DiT")
@pytest.mark.parametrize("dtype,act", [("master", torch.bfloat16), ("float32", torch.float32)])
@pytest.mark.parametrize("d_pair", [128, 256])
def test_inference_odd64_served_and_accurate(dtype: str, act: torch.dtype, d_pair: int) -> None:
    base = _module(dtype, d_pair).eval()
    errs = {}
    for L in LENGTHS:
        cuda, ref = copy.deepcopy(base).set_backend("cuda"), copy.deepcopy(base).set_backend("pytorch")
        inp = _inputs(cuda, L, act)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dtype == "master" else torch.autocast("cuda", enabled=False)
        with torch.no_grad(), ctx:
            assert cuda.unsupported(**inp) is None, f"L={L}: {cuda.unsupported(**inp)}"
            y, y0 = cuda(**inp), ref(**inp)
        assert y.shape == y0.shape and torch.isfinite(y).all()
        errs[L] = _rel(y, y0)
    neighbours = max(errs[128], errs[256])
    for L in (192, 320):
        assert errs[L] <= 2.0 * neighbours + 1e-4, errs


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) token DiT")
@pytest.mark.parametrize("dtype,act", [("master", torch.bfloat16), ("float32", torch.float32)])
def test_training_odd64_grads_accurate(dtype: str, act: torch.dtype) -> None:
    base = _module(dtype, 128).train()
    errs = {}
    for L in LENGTHS:
        cuda, ref = copy.deepcopy(base).set_backend("cuda"), copy.deepcopy(base).set_backend("pytorch")
        inp = _inputs(cuda, L, act, samples=2)
        gens = []
        for m in (cuda, ref):
            args = {k: (v.detach().clone().requires_grad_(v.is_floating_point()) if torch.is_tensor(v) else v) for k, v in inp.items()}
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dtype == "master" else torch.autocast("cuda", enabled=False)
            with ctx:
                y = m(**args)
            g = torch.Generator(device="cuda").manual_seed(2)
            y.backward(torch.randn(y.shape, device="cuda", dtype=y.dtype, generator=g))
            gens.append((y, args, m))
        (yc, ac, mc), (yr, ar, mr) = gens
        e = [_rel(yc, yr)]
        e.extend(_rel(ac[k].grad, ar[k].grad) for k in ("single", "cond", "pair") if k in ac and ac[k].grad is not None)
        e.extend(
            _rel(p.grad, q.grad) for p, q in zip(mc.parameters(), mr.parameters(), strict=True) if p.grad is not None and q.grad is not None
        )
        errs[L] = max(e)
    neighbours = max(errs[128], errs[256])
    for L in (192, 320):
        assert errs[L] <= 2.0 * neighbours + 1e-3, errs


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) token DiT")
@pytest.mark.parametrize("d_pair", [128, 256])
@pytest.mark.parametrize("native64", [False, True])
def test_inference_fp32_native64_tiles_accurate(monkeypatch, d_pair: int, native64: bool) -> None:
    """fp32 inference on the native 64-row tiles (SwiGLU, squeeze, 64-row attention core at every length): the error against the pytorch backend at
    the odd multiples (192, 320, 576) is as small as at the 128-multiples beside them; the route is a switch (``_NATIVE64``)."""
    from foldjet_engine.kernels.conditioned_transition import cuda as cuda_mod

    monkeypatch.setattr(cuda_mod, "_NATIVE64", native64)
    base = _module("float32", d_pair).eval()
    errs = {}
    for L in (128, 192, 256, 320, 512, 576, 640):
        cuda, ref = copy.deepcopy(base).set_backend("cuda"), copy.deepcopy(base).set_backend("pytorch")
        inp = _inputs(cuda, L, torch.float32)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            assert cuda.unsupported(**inp) is None, f"L={L}: {cuda.unsupported(**inp)}"
            y, y0 = cuda(**inp), ref(**inp)
        assert torch.isfinite(y).all()
        errs[L] = _rel(y, y0)
    for e in errs.values():
        assert e <= 2.0 * max(errs[128], errs[256]) + 1e-4, errs


@pytest.mark.parametrize("length", [320, 448])
@pytest.mark.parametrize("samples", [2, 5])
def test_training_fp32_ragged_tf32_cores_bitwise(monkeypatch: pytest.MonkeyPatch, length: int, samples: int) -> None:
    """The fp32 training step at an odd multiple of 64 from 320 on runs the TF32 forward / dQ+dbias / dK+dV cores as 128-row tiles with the
    half-empty last tile not stored (``attn_tf32_rq.cu``): outputs and every gradient are the bits of the 64-row-tile build."""
    from foldjet_engine.kernels.augmented_attention import cuda as sm90

    base = _module("float32", 128).train()
    runs = []
    for ragged in (False, True):
        monkeypatch.setattr(sm90, "TF32_RAGGED", ragged)
        monkeypatch.setattr(sm90, "TF32_ROUTE", "rq")
        m = copy.deepcopy(base).set_backend("cuda")
        inp = _inputs(m, length, torch.float32, samples=samples)
        args = {k: (v.detach().clone().requires_grad_(v.is_floating_point()) if torch.is_tensor(v) else v) for k, v in inp.items()}
        with torch.autocast("cuda", enabled=False):
            y = m(**args)
        g = torch.Generator(device="cuda").manual_seed(2)
        y.backward(torch.randn(y.shape, device="cuda", dtype=y.dtype, generator=g))
        grads = [a.grad for a in args.values() if torch.is_tensor(a) and a.grad is not None] + [
            p.grad for p in m.parameters() if p.grad is not None
        ]
        runs.append((y.detach(), grads))
    (y0, g0), (y1, g1) = runs
    assert torch.equal(y0, y1) and len(g0) == len(g1)
    assert all(torch.equal(a, b) for a, b in zip(g0, g1, strict=True))


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) token DiT")
@pytest.mark.parametrize("length", [256, 320, 448])
@pytest.mark.parametrize("samples", [2, 5])
def test_training_fp32_native64_tf32_cores_bitwise(monkeypatch: pytest.MonkeyPatch, length: int, samples: int) -> None:
    """``TF32_ROUTE='t64'`` (``attn_tf32_t64.cu``: 64-row / 64-key tiles by design, two backward CTAs per SM) gives the bits of the 128-row route."""
    from foldjet_engine.kernels.augmented_attention import cuda as sm90

    base = _module("float32", 128).train()
    runs = []
    for route in ("128", "t64"):
        monkeypatch.setattr(sm90, "TF32_ROUTE", route)
        m = copy.deepcopy(base).set_backend("cuda")
        inp = _inputs(m, length, torch.float32, samples=samples)
        args = {k: (v.detach().clone().requires_grad_(v.is_floating_point()) if torch.is_tensor(v) else v) for k, v in inp.items()}
        with torch.autocast("cuda", enabled=False):
            y = m(**args)
        g = torch.Generator(device="cuda").manual_seed(2)
        y.backward(torch.randn(y.shape, device="cuda", dtype=y.dtype, generator=g))
        grads = [a.grad for a in args.values() if torch.is_tensor(a) and a.grad is not None] + [
            p.grad for p in m.parameters() if p.grad is not None
        ]
        runs.append((y.detach(), grads))
    (y0, g0), (y1, g1) = runs
    assert torch.equal(y0, y1) and len(g0) == len(g1)
    assert all(torch.equal(a, b) for a, b in zip(g0, g1, strict=True))


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) token DiT")
@pytest.mark.parametrize("rows", [2880, 3200, 3520, 3840, 4160])
def test_squeeze_128_row_tile_accurate(rows: int) -> None:
    """``gemm_tf32_sk`` on TF32-rounded operands (with and without a 64-row tail tile): the error against their float64 product next to cuBLAS's on the same operands (the TF32 core's
    fp32 accumulation is the error of both)."""
    from foldjet_engine.kernels._device import num_sms
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_tf32_sk as sk

    g = torch.Generator(device="cuda").manual_seed(rows)
    a = sk.round_tf32(torch.randn(rows, 1536, device="cuda", generator=g))
    w = sk.round_tf32(torch.randn(768, 1536, device="cuda", generator=g))
    out = sk.mm(a, w, num_sms(torch.cuda.current_device()))
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        cublas = a @ w.t()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    ref = a.double() @ w.double().t()

    def errors(x: torch.Tensor) -> tuple[float, float]:
        e = (x.double() - ref).abs()
        return float(e.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), float(e.max() / ref.abs().max())

    (rms, mx), (rms_c, mx_c) = errors(out), errors(cublas)
    print(f"rows {rows}: rms {rms:.3e} (cuBLAS {rms_c:.3e}), max {mx:.3e} (cuBLAS {mx_c:.3e})")
    assert rms < 1.5 * rms_c + 1e-7
    assert mx < 1.5 * mx_c + 1e-7


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) token DiT")
@pytest.mark.parametrize("length", [256, 320])
def test_inference_fp32_capture_reads_live_weights(length: int) -> None:
    """A capture outside ``static_weights()`` makes its own weight packs (the fp32 SwiGLU / squeeze forms included): a replay after an in-place
    weight update is bitwise the eager call with the updated weights."""
    from foldjet_engine.capture import clear_weight_caches

    m = _module("float32", 128).eval().requires_grad_(False).set_backend("cuda")
    inp = _inputs(m, length, torch.float32)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    first = m(**inp).clone()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                out = m(**inp)
            for factor in (1.01, 1.02):
                for p in m.parameters():
                    p.mul_(factor)
                graph.replay()
                torch.cuda.synchronize()
                got = out.clone()
                ref = m(**inp)
                assert not torch.equal(got, first)
                assert torch.equal(got, ref), (factor, float((got - ref).abs().max()))
    finally:
        del graph
        clear_weight_caches()
