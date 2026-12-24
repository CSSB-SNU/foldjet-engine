"""RTX A5000 / A6000 (sm_86) fp32 Transition training: ``f32_sm86.f32_forms_fast`` returns the bits of the wide extension's ``f32_forms`` (scales of 1 and the
slow path of scaled weights, with and without the transposed form) and ``wgrad_scaled`` equals scale * (a w^T) of an fp32-accumulated fp16 product."""

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6), reason="needs an sm_86 card"),
]


@pytest.mark.parametrize("gain", [1.0, 4.0e4])
@pytest.mark.parametrize("transposed", [False, True])
def test_forms_bit_identical(gain: float, transposed: bool) -> None:
    from foldjet_engine.kernels.transition.cuda import f32_sm86, fused_wide_sm80

    g = torch.Generator(device="cuda").manual_seed(0)
    d, h = 256, 512
    gamma, beta = torch.rand(d, device="cuda", generator=g) + 0.5, torch.randn(d, device="cuda", generator=g)
    wa, wb = (torch.randn(h, d, device="cuda", generator=g) * gain for _ in range(2))
    ws = torch.randn(d, h, device="cuda", generator=g) * gain
    old = fused_wide_sm80._ext().f32_forms(gamma, beta, wa, wb, ws, transposed)
    new = f32_sm86._ext().f32_forms_fast(gamma, beta, wa, wb, ws, transposed)
    for o, n in zip(old, new, strict=True):
        assert o.dtype == n.dtype and o.shape == n.shape
        assert torch.equal(o.view(torch.uint8), n.view(torch.uint8))


@pytest.mark.parametrize("cfg", [0, 2, 3, 11])
def test_wgrad_scaled(cfg: int) -> None:
    from foldjet_engine.kernels.transition.cuda import f32_sm86

    g = torch.Generator(device="cuda").manual_seed(1)
    m, k, n = 192, 128, 256
    a = torch.randn(m, k, device="cuda", generator=g).half()
    w = torch.randn(n, k, device="cuda", generator=g).half()
    bs = torch.tensor([0.5, 3.0, 7.0, 0, 0, 0, 0, 0], device="cuda")
    for idx in (0, 1):
        out = f32_sm86._ext().wgrad_scaled(a, w, bs, idx, cfg)
        ref = (a.double() @ w.double().t()) * bs[idx].double()
        assert (out.double() - ref).abs().max() <= 1e-4 * ref.abs().max()
