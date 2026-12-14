"""H100: ``TransitionAF2``'s ``cuda`` (sm_90a) and ``triton`` kernels against the float64 reference.

The AlphaFold-Multimer widths: the evoformer / extra-MSA pair transition (d 128, n 4) and the template pair stack's (d 64, n 2), at a
length that is not a multiple of the 128-row tile (215 tokens: a BindCraft binder design) and at one that is (256).

Read this module by rms. One unit per few thousand whose pre-activation sits within a bf16 ulp of zero flips sides of the ReLU kink,
and that element alone moves by O(1) in the input gradient -- AlphaFold 2's own fp32 run does the same against float64, so the max of
``d pair`` is not a measure of the kernel.
"""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.modules.transition import Transition, TransitionAF2

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

WIDTHS = [(128, 4), (64, 2)]
LENGTHS = [215, 256]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _make(d: int, n: int, seed: int) -> TransitionAF2:
    g = torch.Generator().manual_seed(seed)
    m = Transition(d, n, model="af2")
    assert isinstance(m, TransitionAF2)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return m


def _run(module: TransitionAF2, x: torch.Tensor, cot: torch.Tensor, backend: str, dtype: torch.dtype):
    m = module.double() if dtype is torch.float64 else module
    if dtype is not torch.float64:
        for p in m.parameters():
            p.data = p.data.to(dtype)
    m = m.cuda()
    m.set_backend(backend)
    xx = x.to(dtype).detach().clone().requires_grad_(True)
    y = m(xx)
    assert m.backend == backend
    y.backward(cot.to(y.dtype))
    grads = {k: p.grad.detach().double().cpu() for k, p in m.named_parameters() if p.grad is not None}
    for p in m.parameters():
        p.grad = None
    return y.detach().double().cpu(), xx.grad.detach().double().cpu(), grads


def _rms(got: torch.Tensor, ref: torch.Tensor) -> float:
    """Relative rms against the float64 gold: rms(got - ref) / max|ref|."""
    d = (got.double() - ref.double()).pow(2).mean().sqrt()
    return float(d) / max(float(ref.double().abs().max()), 1e-30)


def _errors(got, ref) -> dict[str, float]:
    y, dx, gp = got
    ry, rdx, rgp = ref
    out = {"y": _rms(y, ry), "d_pair": _rms(dx, rdx)}
    for k in rgp:
        out["d " + k] = _rms(gp[k], rgp[k])
    return out


@pytest.mark.parametrize("backend", ["cuda", "triton"])
@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("d,n", WIDTHS)
def test_transition_af2_matches_float64(backend: str, length: int, d: int, n: int) -> None:
    _needs_h100()
    torch.manual_seed(0)
    x = (torch.randn(1, length, length, d) * 0.6).cuda()
    cot = (torch.randn(1, length, length, d) * 0.1).cuda()
    gold = _run(_make(d, n, 1), x, cot, "pytorch", torch.float64)
    ref = _errors(_run(_make(d, n, 1), x, cot, "pytorch", torch.bfloat16), gold)
    got = _errors(_run(_make(d, n, 1), x, cot, backend, torch.bfloat16), gold)
    for key, value in got.items():
        # the kernel's rms is of the reference's own order: bf16 arithmetic, not a different function
        assert value < max(4.0 * ref[key], 2e-3), f"{key}: {backend} rms {value:.3e} vs pytorch bf16 {ref[key]:.3e}"


@pytest.mark.parametrize("d,n", WIDTHS)
def test_transition_af2_cuda_is_the_h100_route(d: int, n: int) -> None:
    """On an H100 the `cuda` backend takes the call: `triton` being selected in a real run would be a bug."""
    _needs_h100()
    m = _make(d, n, 2).cuda().to(torch.bfloat16)
    m.set_backend("cuda")
    x = torch.randn(1, 215, 215, d, device="cuda", dtype=torch.bfloat16)
    assert m._supports_cuda(x) is None
    with torch.no_grad():
        assert m(x).shape == x.shape


@pytest.mark.parametrize("d,n", WIDTHS)
def test_transition_af2_cuda_inference_matches_training_forward(d: int, n: int) -> None:
    """The no-save forward and the saving one compute the same output."""
    _needs_h100()
    m = _make(d, n, 3).cuda().to(torch.bfloat16)
    m.set_backend("cuda")
    x = torch.randn(1, 130, 130, d, device="cuda", dtype=torch.bfloat16) * 0.5
    with torch.no_grad():
        infer = m(x)
    train = m(x.clone().requires_grad_(True))
    assert torch.equal(infer, train.detach())


@pytest.mark.parametrize("length", [215, 256])
@pytest.mark.parametrize("d,n", WIDTHS)
def test_transition_af2_cuda_gradients_are_bit_identical(length: int, d: int, n: int) -> None:
    """``db_1`` is summed as per-CTA partials inside the ``A_GATE`` epilogue, reduced in a fixed warp / CTA order with no atomics:
    every gradient must come back bit-identical run to run, or the accuracy tables are not reproducible."""
    _needs_h100()
    torch.manual_seed(0)
    m = _make(d, n, 5).cuda().to(torch.bfloat16)
    m.set_backend("cuda")
    x = (torch.randn(1, length, length, d, device="cuda", dtype=torch.bfloat16) * 0.6).requires_grad_(True)
    cot = torch.randn(1, length, length, d, device="cuda", dtype=torch.bfloat16) * 0.1
    runs = []
    for _ in range(3):
        m(x).backward(cot)
        runs.append({k: p.grad.detach().clone() for k, p in m.named_parameters()} | {"d_pair": x.grad.detach().clone()})
        for p in m.parameters():
            p.grad = None
        x.grad = None
    for later in runs[1:]:
        for key, first in runs[0].items():
            assert torch.equal(first, later[key]), key


@pytest.mark.parametrize("d,n", WIDTHS)
def test_transition_af2_cuda_fused_bias_grad_matches_a_plain_column_sum(d: int, n: int) -> None:
    """The epilogue's partials sum the fp32 pre-rounding value of ``dpre``; a column sum of the stored bf16 ``dpre`` is the same
    gradient one rounding later, so the two must agree to bf16's own accumulation error."""
    _needs_h100()
    from foldjet_engine.kernels.transition.cuda import af2_sm90a

    ext = af2_sm90a._ext()
    torch.manual_seed(0)
    rows, hid = 215 * 215, d * n
    dy = torch.randn(rows, d, device="cuda", dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(d, hid, device="cuda", dtype=torch.bfloat16) * 0.3
    h = (torch.randn(rows, hid, device="cuda", dtype=torch.bfloat16) * 0.5).relu()
    dpre, part = ext.gate_relu(dy, w2, h)
    fused = ext.bias_grad_reduce(part)
    plain = ext.bias_grad(dpre)
    gold = dpre.double().sum(0)
    scale = max(float(gold.abs().max()), 1e-30)
    assert fused.shape == (hid,) and torch.isfinite(fused).all()
    assert float((fused.double() - plain.double()).abs().max()) / scale < 1e-2
    assert float((fused.double() - gold).pow(2).mean().sqrt()) / scale < 1e-2


def test_transition_af2_cuda_master_weights_round_trip() -> None:
    """fp32 masters under bf16 activations: the gradients come back in the parameters' own dtype."""
    _needs_h100()
    m = _make(128, 4, 4)
    for p in m.parameters():
        p.data = p.data.float()
    m = m.cuda()
    m.set_master_weights()
    m.set_backend("cuda")
    x = torch.randn(1, 64, 64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    y = m(x.clone().requires_grad_(True))
    y.backward(torch.randn_like(y) * 0.1)
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert p.grad.dtype == p.dtype, name
        assert torch.isfinite(p.grad).all(), name
