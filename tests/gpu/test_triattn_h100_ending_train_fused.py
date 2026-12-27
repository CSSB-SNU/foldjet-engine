"""H100 TriangleAttentionAF3 ending node, training (forward + backward, ``p_drop = 0.25``, d128 x 4 heads): the fused front / core / tail /
backward kernels read the pair transposed (``trans``) and AF3's bias orientation is laid right between the front and the core
(``flip_bias``; the core's dbias is transposed back before the front's backward) instead of the width-generic path.  Gradients of the pair
and of every parameter against an fp64 PyTorch gold (the same dropout draw), the error no larger than the width-generic path's (the
control, ``FLIP_FUSED_TRAIN = False``) by more than a few percent, a key mask included; two runs bitwise equal (deterministic)."""

import copy

import pytest
import torch

from foldjet_engine.kernels.integrations import triattn_h100_sm90 as integ
from foldjet_engine.modules.triangle import TriangleAttentionAF3

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
P_DROP = 0.25


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _module(starting: bool) -> TriangleAttentionAF3:
    torch.manual_seed(0)
    m = TriangleAttentionAF3(128, 4, starting=starting, p_drop=P_DROP, master_weights=True, backend="cuda").cuda().train()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
            else:
                p.normal_(0, 0.3)
        m.ln_pair.weight.uniform_(0.5, 1.5)
    return m


def _grads(m, x, mask, up, seed):
    x = x.clone().requires_grad_(True)
    for p in m.parameters():
        p.grad = None
    torch.manual_seed(seed)
    out = m(x, mask)
    out.backward(up)
    names = ["pair"] + [n for n, _ in m.named_parameters()]
    return out.detach(), dict(zip(names, [x.grad, *[p.grad for p in m.parameters()]], strict=True))


def _gold(m, x, mask, up, seed):
    """fp64 PyTorch gold of ``x + s (update(x))`` with the cuda module's own dropout draw ``s``."""
    ref = copy.deepcopy(m).double()
    ref.set_backend("pytorch")
    ref.eval()  # no dropout inside: the draw is applied here
    torch.manual_seed(seed)
    s = m._make_drop_scale(x, P_DROP).double()
    xd = x.double().requires_grad_(True)
    out = xd + s * (ref(xd, mask) - xd)
    out.backward(up.double())
    names = ["pair"] + [n for n, _ in ref.named_parameters()]
    return dict(zip(names, [xd.grad, *[p.grad for p in ref.parameters()]], strict=True))


def _rel(a, b):
    return ((a.double() - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30)).item()


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("L", [128, 256, 384, 512, 768])
def test_ending_train_fused_vs_fp64(L: int, masked: bool) -> None:
    _needs_h100()
    m = _module(False)
    g = torch.Generator(device="cuda").manual_seed(1)
    B = 1
    x = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    up = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = (torch.rand(B, L, device="cuda", generator=g) > 0.15) if masked else None
    gold = _gold(m, x, mask, up, 7)
    err = {}
    runs = {}
    for fused in (False, True):
        integ.FLIP_FUSED_TRAIN = fused
        try:
            o1, g1 = _grads(m, x, mask, up, 7)
            o2, g2 = _grads(m, x, mask, up, 7)
        finally:
            integ.FLIP_FUSED_TRAIN = True
        assert torch.equal(o1, o2) and all(torch.equal(g1[k], g2[k]) for k in g1), f"fused={fused}: not deterministic"
        runs[fused] = (o1, g1)
        err[fused] = {k: _rel(v, gold[k]) for k, v in g1.items()}
    print(f"L{L} masked={masked}")
    for k in gold:
        print(
            f"  {k:28s} generic {err[False][k]:.3e}  fused {err[True][k]:.3e}  (fused vs generic {_rel(runs[True][1][k], runs[False][1][k].double()):.3e})"
        )
    for k in gold:
        assert err[True][k] < 2e-2, k  # bf16 data: a few 1e-3 is the floor
        assert err[True][k] <= 1.1 * err[False][k] + 1e-3, k
    # the forward is the fused path's: same as the starting node's kernels on the transposed pair
    assert torch.isfinite(runs[True][0].float()).all()
