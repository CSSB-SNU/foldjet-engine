"""LayerNorm, Transition, OuterProductMean, PairformerBlock, ParallelResidual and the pair embeddings at the odd 64-multiples on H100.

Each class is built from its own requirements rows (one case per distinct row, the first width of each), run at 64 / 192 / 320 / 448 tokens
on the cuda backend in inference (no refusal, no padding to the next 128) and compared with the pytorch backend (training takes
128-token buckets), to the bf16 rounding floor.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules.primitives import unpadded_masks

pytestmark = [pytest.mark.gpu]

_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not _H100, reason="H100 (sm_90)")

MODULES = ["LayerNorm", "Transition", "OuterProductMean", "PairformerBlock", "ParallelResidual", "PairEmbedGeom", "PairEmbedCA", "TokenPairInit"]


def _cases() -> list:
    cfg = C.from_dict({"modules": MODULES, "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})
    seen, out = set(), []
    for case in C.cases(cfg):
        if case.stream.startswith("atom") or case.stream == "noise" or case.mode != "eval":
            continue
        key = (case.module, case.stream, case.dtype)
        if key in seen or len([k for k in seen if k[0] == case.module]) >= 3:
            continue
        seen.add(key)
        out.append(case)
    return out


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12))


def _run(base, case, backend: str, train: bool):
    module = copy.deepcopy(base)
    module.set_backend(backend)
    module.train(train)
    dev = torch.device("cuda")
    with unpadded_masks():
        inputs = C.inputs(case, module, device=dev)
    inputs = {k: (v.detach().clone().requires_grad_(train and v.is_floating_point()) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    ac = C.autocast(case)
    with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=ac, enabled=ac is not None):
        if backend == "cuda":
            assert module.unsupported(**inputs) is None
        out = module(**inputs)
    outs = [t for t in (out if isinstance(out, (tuple, list)) else (out,)) if torch.is_tensor(t) and t.is_floating_point()]
    if not train:
        return outs, []
    sum(o.float().square().sum() for o in outs).backward()
    grads = [v.grad for v in inputs.values() if torch.is_tensor(v) and v.grad is not None] + [p.grad for p in module.parameters() if p.grad is not None]
    return outs, grads


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320, 448])
@pytest.mark.parametrize("train", [False])  # inference only: training takes 128-token buckets
@pytest.mark.parametrize("case", _cases(), ids=lambda c: f"{c.module}-{c.stream}-{c.dtype}")
def test_odd_64_matches_pytorch(case, length: int, train: bool) -> None:
    if train and case.module in ("PairformerBlock", "ParallelResidual"):
        pytest.skip("covered by the TriMul / TriAttn tests (their sources are other tracks')")
    case = dataclasses.replace(case, length=length, mode="train" if train else "eval")
    base = C.build(case, device=torch.device("cuda"))
    a, ga = _run(base, case, "cuda", train)
    b, gb = _run(base, case, "pytorch", train)
    assert all(torch.isfinite(x.float()).all() for x in a)
    assert all(_rel(x, y) < 0.03 for x, y in zip(a, b, strict=True))
    assert len(ga) == len(gb) and all(_rel(x, y) < 0.1 for x, y in zip(ga, gb, strict=True))


def _transition_weights(d: int, n: int, dev):
    g = torch.randn(d, device=dev).abs().add(0.5).float()
    b = torch.randn(d, device=dev).float() * 0.1
    h = n * d
    wa = (torch.randn(h, d, device=dev) / d**0.5).bfloat16()
    wb = (torch.randn(h, d, device=dev) / d**0.5).bfloat16()
    ws = (torch.randn(d, h, device=dev) / h**0.5).bfloat16()
    return g, b, wa, wb, ws


def _transition_ref(x, g, b, wa, wb, ws):
    xf = x.double()
    xn = (xf - xf.mean(-1, keepdim=True)) / (xf.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt() * g.double() + b.double()
    return xf + (torch.nn.functional.silu(xn @ wa.double().T) * (xn @ wb.double().T)) @ ws.double().T


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320, 704])
@pytest.mark.parametrize("d,n", [(384, 4), (384, 2), (512, 4), (512, 2)])
def test_transition_wide_tail_is_bit_identical(d: int, n: int, length: int) -> None:
    """The wave-balanced D384 / D512 forward cuts only the schedule: inference and saving outputs equal the plain build's bits."""
    from foldjet_engine.kernels.transition.cuda import fused_wide_sm90a as fw

    torch.manual_seed(0)
    dev = torch.device("cuda")
    g, b, wa, wb, ws = _transition_weights(d, n, dev)
    x = torch.randn(length * length, d, device=dev).bfloat16()
    outs = {}
    saved = fw.TAIL_BALANCE
    try:
        for tail in (False, True):
            fw.TAIL_BALANCE = tail
            outs[tail] = [[t.clone() for t in fw._fwd_launch(x, g, b, wa, wb, ws, 1e-5, save, None)] for save in (False, True)]
    finally:
        fw.TAIL_BALANCE = saved
    assert torch.equal(outs[False][0][0], outs[True][0][0])  # inference: out only (xn / rstd / c1 / h are uninitialised placeholders)
    assert all(torch.equal(p, q) for p, q in zip(outs[False][1], outs[True][1], strict=True))  # saving: out, xn, rstd, c1, h


@needs_h100
@pytest.mark.parametrize("length", [192, 320, 704])
@pytest.mark.parametrize("n", [2, 4])
def test_transition_d128_tail_accuracy(n: int, length: int) -> None:
    """D128 tail pieces: whole-wave rows bit-identical to the plain build, every row as accurate as the plain build against fp64."""
    from foldjet_engine.kernels.transition.cuda import fused_sm90a as f1

    torch.manual_seed(0)
    dev = torch.device("cuda")
    g, b, wa, wb, ws = _transition_weights(128, n, dev)
    wst = ws.t().contiguous()
    x = torch.randn(length * length, 128, device=dev).bfloat16()
    outs = {}
    saved = f1.TAIL_BALANCE
    try:
        for tail in (False, True):
            f1.TAIL_BALANCE = tail
            outs[tail] = f1._fwd_launch(x, g, b, wa, wb, wst, 1e-5, False)[0].clone()
    finally:
        f1.TAIL_BALANCE = saved
    y = _transition_ref(x, g, b, wa, wb, ws)
    whole = (length * length // 128) // 132 * 132 * 128
    assert torch.equal(outs[False][:whole], outs[True][:whole])
    err = [float((o.double() - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt()) for o in (outs[False], outs[True])]
    assert err[1] <= err[0] * 1.01


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320, 448, 704])
@pytest.mark.parametrize("n", [2, 4])
def test_transition_d256_native64_accuracy(n: int, length: int) -> None:
    """D256 inference forward, native 64-row kernel: finite, and as accurate against fp64 as the 128-row route (rms within 5 %)."""
    from foldjet_engine.kernels.transition.cuda import fused_wide_sm90a as fw

    torch.manual_seed(0)
    dev = torch.device("cuda")
    g, b, wa, wb, ws = _transition_weights(256, n, dev)
    wst = ws.t().contiguous()
    x = torch.randn(length * length, 256, device=dev).bfloat16()
    outs = {}
    try:
        for native in (False, True):
            fw.NATIVE64_D256 = native
            outs[native] = fw._fwd_launch(x, g, b, wa, wb, ws, 1e-5, False, wst)[0].clone()
    finally:
        fw.NATIVE64_D256 = None
    for sel in (slice(0, 20000), slice(x.shape[0] - 20000, x.shape[0])):
        y = _transition_ref(x[sel], g, b, wa, wb, ws)
        err = [float((o[sel].double() - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt()) for o in (outs[False], outs[True])]
        assert err[1] <= err[0] * 1.05
    assert torch.isfinite(outs[True].float()).all()


@needs_h100
@pytest.mark.parametrize("rows", [64, 192, 320, 448, 576, 704, 960])
@pytest.mark.parametrize("n", [2, 4])
def test_transition_d256_token_rows_served_natively(n: int, rows: int) -> None:
    """D256 Transition on a token-stream row count that is no multiple of 128: served by the native 64-row kernel (default route), accurate vs fp64."""
    from foldjet_engine.kernels.transition.cuda import fused_wide_sm90a as fw

    torch.manual_seed(0)
    dev = torch.device("cuda")
    g, b, wa, wb, ws = _transition_weights(256, n, dev)
    x = torch.randn(rows, 256, device=dev).bfloat16()
    assert fw.supported(x, wa, ws)
    assert fw.native64_applies(256, rows) == (rows % 128 != 0)
    y = fw.transition_wide_sm90a(x, g, b, wa, wb, ws, 1e-5)
    ref = _transition_ref(x, g, b, wa, wb, ws)
    assert torch.isfinite(y.float()).all()
    assert float((y.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()) < 0.01


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320, 448, 576, 704])
def test_transition_d128_n2_native64_is_bit_identical(length: int) -> None:
    """The resident-weight native 64-row forward (r64, D128 n = 2) adds the hidden chunks in the 128-row kernel's order: equal bits; it also serves
    rows that are not a multiple of 128; the hidden-split t64 build is as accurate as the 128-row kernel against fp64."""
    from foldjet_engine.kernels.transition.cuda import fused_sm90a as f1

    torch.manual_seed(0)
    dev = torch.device("cuda")
    g, b, wa, wb, ws = _transition_weights(128, 2, dev)
    wst = ws.t().contiguous()
    x = torch.randn(length * length, 128, device=dev).bfloat16()
    outs = {}
    saved = f1.T64
    try:
        for mode in (False, "r64", "t64"):
            f1.T64 = mode
            outs[mode] = f1._fwd_launch(x, g, b, wa, wb, wst, 1e-5, False)[0].clone()
        f1.T64 = "r64"
        half = x[: 64 * 3]                                  # three 64-row units: not a multiple of 128
        assert f1.supported(half, wa, ws) or torch.is_grad_enabled()
        part = f1._fwd_launch(half, g, b, wa, wb, wst, 1e-5, False)[0]
        assert torch.equal(part, outs[False][: 64 * 3])
    finally:
        f1.T64 = saved
    assert torch.equal(outs[False], outs["r64"])
    y = _transition_ref(x[:4096], g, b, wa, wb, ws)
    e = [float((outs[k][:4096].double() - y).pow(2).mean().sqrt() / y.pow(2).mean().sqrt()) for k in (False, "t64")]
    assert e[1] <= e[0] * 1.01


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320])
def test_transition_d128_n4_s64_is_bit_identical(length: int) -> None:
    """The streamed per-warpgroup native 64-row forward (s64, D128 n = 4, selectable, off by default) adds the hidden chunks in the 128-row kernel's order."""
    from foldjet_engine.kernels.transition.cuda import fused_sm90a as f1

    torch.manual_seed(0)
    dev = torch.device("cuda")
    g, b, wa, wb, ws = _transition_weights(128, 4, dev)
    wst = ws.t().contiguous()
    x = torch.randn(length * length, 128, device=dev).bfloat16()
    saved = f1.T64
    try:
        f1.T64 = False
        ref = f1._fwd_launch(x, g, b, wa, wb, wst, 1e-5, False)[0].clone()
        f1.T64 = "s64"
        out = f1._fwd_launch(x, g, b, wa, wb, wst, 1e-5, False)[0].clone()
    finally:
        f1.T64 = saved
    assert torch.equal(ref, out)
