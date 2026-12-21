"""RFD4 native sampler's pair-track glue (``kernels/rfd4_step_glue``) against fp64, with PyTorch's bf16-autocast statements as the yardstick.

``pair_init``: ``rms_norm(x, w) * gamma + beta`` (x = the pair features' Linear output, bf16 [B, N, N, D]) in one kernel, one rounding
into the trunk graph's bf16 input and (recycles) an fp32 state; ``recycle_norm``: the recycle projection's input; ``recycle_add``:
``bf16(state + y)``. The error to fp64 of each output must not exceed the recipe's (autocast: fp32 chain, one rounding to bf16)."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 only"
)


def _rms(x, w, eps=1e-5):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def _err(x, ref):
    d = x.double() - ref
    return (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item(), d.abs().max().item()


def _inputs(n=128, d=384, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (3 * torch.randn(1, n, n, d, device="cuda", generator=g)).bfloat16()
    w = (1 + 0.2 * torch.randn(d, device="cuda", generator=g)).bfloat16()
    gamma = torch.sigmoid(torch.randn(1, n, d, device="cuda", generator=g)).bfloat16()
    beta = (0.3 * torch.randn(1, n, d, device="cuda", generator=g)).bfloat16()
    return x, w, gamma, beta


@pytest.mark.parametrize(("n", "d"), [(128, 384), (64, 128), (192, 768)])
@pytest.mark.parametrize("state", [True, False])
def test_pair_init(n, d, state):
    from foldjet_engine.kernels.rfd4_step_glue.cuda import ops

    x, w, gamma, beta = _inputs(n, d)
    gold = _rms(x.double(), w.double()) * gamma.double()[:, :, None, :] + beta.double()[:, :, None, :]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        recipe32 = ops.reference_pair_init(x, w, gamma, beta)
    assert recipe32.dtype == torch.float32  # what the sampler's statements carry between the cycles
    out = torch.empty_like(x)
    s32 = ops.pair_init(x, w, gamma, beta, out, state=state)
    er, mr = _err(out, gold)
    rr, rm = _err(recipe32.bfloat16(), gold)
    assert er <= 1.05 * rr + 1e-6 and mr <= 1.05 * rm + 1e-5, (er, rr, mr, rm)
    if state:
        e32, m32 = _err(s32, gold)
        r32, rm32 = _err(recipe32, gold)
        assert e32 <= 1.05 * r32 + 1e-6 and m32 <= 1.05 * rm32 + 1e-5, (e32, r32)
        assert torch.equal(s32.bfloat16(), out)  # one rounding of the same fp32 value
    else:
        assert s32 is None


@pytest.mark.parametrize(("n", "d"), [(128, 384), (64, 128)])
def test_recycle_norm_and_add(n, d):
    from foldjet_engine.kernels.rfd4_step_glue.cuda import ops

    z, w, _, _ = _inputs(n, d, seed=1)
    gold = _rms(z.double(), w.double())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        recipe = ops.reference_recycle_norm(z, w).bfloat16()  # the Linear's autocast cast
    ours = ops.recycle_norm(z, w)
    assert ours.dtype == torch.bfloat16
    er, mr = _err(ours, gold)
    rr, rm = _err(recipe, gold)
    assert er <= 1.05 * rr + 1e-6 and mr <= 1.05 * rm + 1e-5, (er, rr)
    state = torch.randn(1, n, n, d, device="cuda")
    y = torch.randn(1, n, n, d, device="cuda").bfloat16()
    out = torch.empty_like(y)
    ops.recycle_add(state, y, out)
    assert torch.equal(out, (state + y).bfloat16())


def test_serves():
    from foldjet_engine.kernels.rfd4_step_glue.cuda import ops

    x, w, _, _ = _inputs()
    assert ops.serves(x, w)
    assert not ops.serves(x.float(), w)
    assert not ops.serves(x[..., :380].contiguous(), w[:380])
