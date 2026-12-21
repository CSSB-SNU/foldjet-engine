"""``SmoothLddtLoss(..., weight)``: ``sum w (1 - lDDT) / max(sum w, 1)`` on every backend, value and x_pred gradient against the fp64 reference."""

import pytest
import torch

from foldjet_engine.modules.functional import smooth_lddt_loss
from foldjet_engine.modules.smooth_lddt import SmoothLddtLoss

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("backend", ["pytorch", "cuda", "triton"])
@pytest.mark.parametrize("n", [200, 1024])
def test_weighted_loss_matches_fp64(backend, n):
    g = torch.Generator(device="cuda").manual_seed(0)
    gt = torch.cumsum(torch.randn(1, n, 3, device="cuda", generator=g) * 1.5, 1)
    x = (gt[None] + torch.randn(8, 1, n, 3, device="cuda", generator=g) * 2).float().requires_grad_()
    nuc = torch.zeros(1, n, dtype=torch.bool, device="cuda")
    mask = torch.rand(1, n, device="cuda", generator=g) < 0.95
    w = torch.tensor([1, 0, 1, 1, 0, 1, 1, 1], device="cuda", dtype=torch.float32).view(8, 1)
    out = SmoothLddtLoss(backend=backend)(x, gt, nuc, mask, w)
    out.backward()
    x64 = x.detach().double().requires_grad_()
    ref = smooth_lddt_loss(x64, gt.double(), nuc, mask, w.double())
    ref.backward()
    assert abs(out.item() - ref.item()) < 1e-5
    err = (x.grad.double() - x64.grad).abs().max().item()
    assert err < 1e-5 * max(1.0, x64.grad.abs().max().item()) + 1e-6, err
    plain = SmoothLddtLoss(backend=backend)(x.detach(), gt, nuc, mask)
    assert abs(plain.item() - smooth_lddt_loss(x64.detach(), gt.double(), nuc, mask).item()) < 1e-5
