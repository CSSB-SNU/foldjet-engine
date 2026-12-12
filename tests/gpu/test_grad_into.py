"""grads_in_place: the engine backward passes add parameter gradients into existing ``.grad`` tensors, with the same values."""

import pytest
import torch

from foldjet_engine.kernels._grad_into import grads_in_place
from foldjet_engine.modules import RFD4Trunk, RFD4TrunkConfig

CONFIG = RFD4TrunkConfig(layers=3)


def _randomised(model, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                r = torch.randn(p.shape, generator=g)
                p.copy_(r / p.shape[-1] ** 0.5 if p.ndim >= 2 else 1 + 0.1 * r)
    return model


def _backward(model, inputs, in_place):
    s, z, cond, mask = inputs
    with torch.autocast("cuda", dtype=torch.bfloat16):
        s_out, z_out = model(s, z, cond, mask)
    direction = torch.randn(s_out.shape, generator=torch.Generator(s.device).manual_seed(2), device=s.device)
    pair = (mask[:, :, None] & mask[:, None, :])[..., None]
    loss = (s_out.float() * direction * mask[..., None]).sum() + 1e-2 * (z_out.float() * pair).square().sum()
    if in_place:
        with grads_in_place():
            loss.backward()
    else:
        loss.backward()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 cuda backend")
@pytest.mark.parametrize("batch", [1, 2])
def test_in_place_gradients_match_returned_ones(batch):
    model = _randomised(RFD4Trunk(CONFIG, backend="cuda"), 0).cuda().train()
    length = 128
    g = torch.Generator("cuda").manual_seed(1)
    mask = torch.ones(batch, length, dtype=torch.bool, device="cuda")
    mask[:, length - length // 16 :] = False
    s = torch.randn(batch, length, CONFIG.token_dim, generator=g, device="cuda").bfloat16()
    z = torch.randn(batch, length, length, CONFIG.pair_dim, generator=g, device="cuda").bfloat16()
    cond = torch.randn(batch, length, CONFIG.cond_dim, generator=g, device="cuda")
    inputs = (s, z, cond, mask)
    params = [p for p in model.parameters() if p.requires_grad]

    model.zero_grad(set_to_none=True)
    _backward(model, inputs, in_place=False)
    returned = [None if p.grad is None else p.grad.clone() for p in params]
    assert sum(r is not None for r in returned) > 0.9 * len(params)

    # in place: onto earlier gradients (as a kept, accumulating .grad), the same sum
    start = [torch.randn(p.shape, generator=g, device="cuda") for p in params]
    for p, s0 in zip(params, start, strict=True):
        p.grad = s0.clone()
    _backward(model, inputs, in_place=True)
    for name_p, s0, r in zip(params, start, returned, strict=True):
        got = name_p.grad - s0
        if r is None:
            assert got.abs().max() == 0
            continue
        err = float((got - r).norm() / r.norm().clamp_min(1e-30))
        # the same sums; only the fp32 rounding of the final add differs (the GEMMs accumulate with beta = 1)
        assert err <= 1e-5 + 1e-6 * float(s0.norm() / r.norm().clamp_min(1e-30)), (tuple(name_p.shape), err)

    # outside the context nothing is written in place: the earlier gradients plus the returned ones, through autograd
    for p, s0 in zip(params, start, strict=True):
        p.grad = s0.clone()
    _backward(model, inputs, in_place=False)
    for p, s0, r in zip(params, start, returned, strict=True):
        if r is not None:
            assert float((p.grad - s0 - r).norm() / r.norm().clamp_min(1e-30)) <= 1e-5 + 1e-6 * float(s0.norm() / r.norm())


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 cuda backend")
def test_zeroed_mode_writes_the_same_gradients():
    model = _randomised(RFD4Trunk(CONFIG, backend="cuda"), 0).cuda().train()
    length = 128
    g = torch.Generator("cuda").manual_seed(3)
    mask = torch.ones(2, length, dtype=torch.bool, device="cuda")
    mask[1, length - length // 8 :] = False
    s = torch.randn(2, length, CONFIG.token_dim, generator=g, device="cuda").bfloat16()
    z = torch.randn(2, length, length, CONFIG.pair_dim, generator=g, device="cuda").bfloat16()
    cond = torch.randn(2, length, CONFIG.cond_dim, generator=g, device="cuda")
    inputs = (s, z, cond, mask)
    params = [p for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    _backward(model, inputs, in_place=False)
    returned = [None if p.grad is None else p.grad.clone() for p in params]
    for p in params:
        p.grad = torch.zeros_like(p)
    s0, z0 = s, z
    with grads_in_place(zeroed=True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s_out, z_out = model(s0, z0, cond, mask)
        direction = torch.randn(s_out.shape, generator=torch.Generator("cuda").manual_seed(2), device="cuda")
        pair = (mask[:, :, None] & mask[:, None, :])[..., None]
        loss = (s_out.float() * direction * mask[..., None]).sum() + 1e-2 * (z_out.float() * pair).square().sum()
        loss.backward()
    for p, r in zip(params, returned, strict=True):
        if r is None:
            assert p.grad.abs().max() == 0
        else:
            assert float((p.grad - r).norm() / r.norm().clamp_min(1e-30)) <= 1e-5, tuple(p.shape)
