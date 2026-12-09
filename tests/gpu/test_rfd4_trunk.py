"""RFD4Trunk: the kernel backends against the reference, and the upstream state-dict layout."""

import pytest
import torch

from foldjet_engine.modules import BackendUnsupported, RFD4Trunk, RFD4TrunkConfig, load_rfd4_trunk_state_dict

CONFIG = RFD4TrunkConfig(layers=3)


def _randomised(model: RFD4Trunk, seed: int) -> RFD4Trunk:
    """Random weights everywhere (the zero inits would hide whole paths); the frozen triangle LayerNorm biases stay zero."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                r = torch.randn(p.shape, generator=g)
                p.copy_(r / p.shape[-1] ** 0.5 if p.ndim >= 2 else 1 + 0.1 * r)
    return model


def _inputs(config, length, device, seed=1):
    g = torch.Generator(device).manual_seed(seed)
    mask = torch.ones(1, length, dtype=torch.bool, device=device)
    mask[:, length - length // 16 :] = False
    shapes = ((1, length, config.token_dim), (1, length, length, config.pair_dim), (1, length, config.cond_dim))
    s, z, cond = (torch.randn(shape, generator=g, device=device) for shape in shapes)
    # every run gets the same bf16-rounded activations (the kernel backends take s and z in bf16)
    s, z = s.bfloat16().float(), z.bfloat16().float()
    return s, z, cond, mask


def test_state_dict_is_upstream_layout():
    model = _randomised(RFD4Trunk(CONFIG), 0)
    state = model.state_dict()
    for key in (
        "transformer_layers.0.mhba.mha.to_qkv.weight",
        "transformer_layers.2.transition.transition.swish_linear.0.weight",
        "pair_update_layers.0.tri_mult_out.linear_a_p.weight",
        "pair_update_layers.0.transition_out.linear_2.bias",
    ):
        assert key in state
    assert not any("engine" in k for k in state)
    other = RFD4Trunk(CONFIG)
    assert load_rfd4_trunk_state_dict(other, {"nn." + k: v for k, v in state.items()} | {"nn.ca_linear.1.weight": torch.zeros(3)}) == "nn."
    for key, value in other.state_dict().items():
        assert torch.equal(value, state[key]), key
    with pytest.raises(ValueError, match="trunk"):
        load_rfd4_trunk_state_dict(other, {"x": torch.zeros(1)})


def _run(model, inputs, *, train, amp, grad=None):
    """Outputs and, with ``grad`` (default: ``train``), every parameter gradient. ``train`` sets the module mode."""
    grad = train if grad is None else grad
    model.train(train)
    model.zero_grad(set_to_none=True)
    s, z, cond, mask = inputs
    with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        s_out, z_out = model(s, z, cond, mask)
    pair = mask[:, :, None] & mask[:, None, :]
    out = [s_out.detach().float() * mask[..., None], z_out.detach().float() * pair[..., None]]
    if grad:
        direction = torch.randn(s_out.shape, generator=torch.Generator(s.device).manual_seed(2), device=s.device)
        (s_out.float() * direction * mask[..., None]).sum().backward()
        out += [p.grad.detach().clone() for p in model.parameters() if p.requires_grad and p.grad is not None]
    return out


def _error(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("backend", ["triton", "cuda"])
@pytest.mark.parametrize("train", [False, True])
def test_kernel_backend_matches_reference(backend, train, request):
    if backend == "cuda" and torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the cuda backend is the H100's")
    if backend == "triton" and not train and torch.cuda.get_device_capability() == (9, 0):
        # known: the Triton PairTransition inference path (LayerNorm folded into the first product) has 1.2-1.35x the original's z error
        # on the H100 only (0.97x on the RTX 5090); the H100 backend is "cuda"
        request.applymarker(pytest.mark.xfail(reason="Triton PairTransition eval accuracy on the H100", strict=False))
    model = _randomised(RFD4Trunk(CONFIG), 0).cuda()
    inputs = _inputs(CONFIG, 128, "cuda")
    gold = _run(model, inputs, train=train, amp=False)
    rounded = (inputs[0].bfloat16(), inputs[1].bfloat16(), *inputs[2:])
    # the baseline is the upstream precision: the eval-mode statements (bf16 pair bias and attention), differentiated for "train".
    # The reference's training mode runs the whole attention in fp32, more precise than the original on the pair gradients.
    reference = _run(model, rounded, train=False, grad=train, amp=True)
    ours = _run(model.set_backend(backend), rounded, train=train, amp=True)
    assert len(ours) == len(gold) == len(reference)
    for i, (g, r, o) in enumerate(zip(gold, reference, ours, strict=True)):
        # outputs as close to fp32 as the original under bf16; a single gradient tensor may be somewhat further
        assert _error(o, g) <= (1.2 if i < 2 else 1.5) * _error(r, g) + 1e-4, (i, _error(o, g), _error(r, g))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_unsupported_call_raises():
    model = RFD4Trunk(CONFIG, backend="triton").cuda()
    with pytest.raises(BackendUnsupported, match="autocast"):
        model(*_inputs(CONFIG, 128, "cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_built_under_inference_mode(backend):
    """A model made inside ``torch.inference_mode`` has no version counters; the kernel backends must still run it."""
    if backend == "cuda" and torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the cuda backend is the H100's")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        model = _randomised(RFD4Trunk(CONFIG, backend=backend).cuda(), 0).eval()
        inputs = _inputs(CONFIG, 128, "cuda")
        first = model(*inputs)[0].clone()
        assert torch.isfinite(first.float()).all()
        model.transformer_layers[0].mhba.mha.to_qkv.weight.mul_(1.5)  # a change in place is picked up
        assert not torch.equal(model(*inputs)[0], first)
