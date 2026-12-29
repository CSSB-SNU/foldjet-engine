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
def test_kernel_backend_matches_reference(backend, train):
    if backend == "cuda" and torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the cuda backend is the H100's")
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_graph_replay_follows_inputs_and_mask(backend):
    """A no-grad pass captured with one padding mask and replayed with others equals the eager call: nothing the kernels derive from the
    mask (the rows they skip) or from the inputs may be fixed at capture."""
    if backend == "cuda" and torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("the cuda backend is the H100's")
    from foldjet_engine.capture import clear_weight_caches

    length = 256
    model = _randomised(RFD4Trunk(CONFIG, backend=backend).cuda(), 0).eval()

    def case(real: int, seed: int):
        s, z, cond, mask = _inputs(CONFIG, length, "cuda", seed=seed)
        mask = torch.arange(length, device="cuda")[None] < real
        return s.bfloat16(), z.bfloat16(), cond, mask

    def run(inputs):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return model(*inputs)

    static = [t.clone() for t in case(length, 1)]
    for _ in range(2):
        run(static)
    clear_weight_caches()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(static)
    for real, seed in ((150, 2), (length, 3), (67, 4), (200, 5)):
        inputs = case(real, seed)
        eager = run(inputs)
        for buffer, value in zip(static, inputs, strict=True):
            buffer.copy_(value)
        graph.replay()
        mask = inputs[3]
        assert torch.equal(out[0] * mask[..., None], eager[0] * mask[..., None]), ("s", real)
        pair = (mask[:, :, None] & mask[:, None, :])[..., None]
        assert torch.equal(out[1] * pair, eager[1] * pair), ("z", real)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="the H100 backend")
def test_h100_inference_takes_steps_of_64_and_training_does_not():
    """N = 192: without autograd the kernels match the reference as at 128; with it the call is refused."""
    model = _randomised(RFD4Trunk(CONFIG), 0).cuda().eval()
    fast = RFD4Trunk(CONFIG, backend="cuda").cuda().eval()
    fast.load_state_dict(model.state_dict())
    inputs = _inputs(CONFIG, 192, "cuda")
    gold = _run(model, inputs, train=False, amp=False)
    rounded = (inputs[0].bfloat16(), inputs[1].bfloat16(), *inputs[2:])
    base = _run(model, rounded, train=False, amp=True)
    ours = _run(fast, rounded, train=False, amp=True)
    for index in (0, 1):  # s, z (masked by _run)
        assert _error(ours[index], gold[index]) <= 1.2 * _error(base[index], gold[index])
    with torch.autocast("cuda", dtype=torch.bfloat16), pytest.raises(BackendUnsupported, match="multiple of 128"):
        fast(*rounded)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="the H100 backend")
@pytest.mark.parametrize("length", [80, 208, 272, 336])
def test_h100_inference_takes_ragged_extents_of_16(length):
    """N a multiple of 16 but not of 64 (the tight extent of a design inside its bucket): the ragged attention tail, the pair-bias pass and the pair
    write match the reference as at a 64-multiple; the next 64-multiple gives the same valid rows up to the bf16 noise."""
    model = _randomised(RFD4Trunk(CONFIG), 0).cuda().eval()
    fast = RFD4Trunk(CONFIG, backend="cuda").cuda().eval()
    fast.load_state_dict(model.state_dict())
    inputs = _inputs(CONFIG, length, "cuda")
    gold = _run(model, inputs, train=False, amp=False)
    rounded = (inputs[0].bfloat16(), inputs[1].bfloat16(), *inputs[2:])
    base = _run(model, rounded, train=False, amp=True)
    ours = _run(fast, rounded, train=False, amp=True)
    for index in (0, 1):  # s, z (masked by _run)
        assert _error(ours[index], gold[index]) <= 1.2 * _error(base[index], gold[index]), (index, _error(ours[index], gold[index]))
    wide = -(-length // 64) * 64
    pad = wide - length
    _s, _z, cond, mask = inputs
    padded = (
        torch.nn.functional.pad(rounded[0], (0, 0, 0, pad)),
        torch.nn.functional.pad(rounded[1], (0, 0, 0, pad, 0, pad)),
        torch.nn.functional.pad(cond, (0, 0, 0, pad)),
        torch.nn.functional.pad(mask, (0, pad)),
    )
    other = _run(fast, padded, train=False, amp=True)
    assert _error(other[0][:, :length], ours[0]) <= 3 * _error(base[0], gold[0]) + 1e-3
    assert _error(other[1][:, :length, :length], ours[1]) <= 3 * _error(base[1], gold[1]) + 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_triton_stacked_conditioning_weights():
    """The Triton backend keeps all blocks' conditioning weights stacked: an in-place change of one of them is picked up, and a graph
    captured after an eager call (it reads that stack) still replays after the engine's caches are cleared and the stack is rebuilt."""
    from foldjet_engine.capture import clear_weight_caches

    model = _randomised(RFD4Trunk(CONFIG, backend="triton").cuda(), 0).eval()
    s, z, cond, mask = _inputs(CONFIG, 128, "cuda")
    static = (s.bfloat16(), z.bfloat16(), cond, mask)

    def run():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return model(*static)

    first = run()[0].clone()
    weight = model.transformer_layers[1].mhba.adaln.to_beta.weight
    with torch.no_grad():
        weight.mul_(1.5)
    changed = run()[0].clone()
    assert not torch.equal(changed, first)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    with torch.no_grad():
        weight.mul_(0.5)
    clear_weight_caches()
    run()
    filler = [torch.full((4_000_000,), float("nan"), device="cuda") for _ in range(16)]
    graph.replay()
    # the graph holds the weights of its capture
    assert torch.equal(out[0], changed), len(filler)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="the H100 backend")
def test_h100_pair_update_inference_glue():
    """Without autograd the pair update's single-to-pair write is the engine's row kernel + GEMM and one pass over z, and the
    PairTransition's weight forms are cached: the result stays within the PyTorch bf16 recipe's distance of fp64, for a padded mask."""
    config = RFD4TrunkConfig(layers=3)
    model = _randomised(RFD4Trunk(config), 0).cuda().eval()
    fast = RFD4Trunk(config, backend="cuda").cuda().eval()
    fast.load_state_dict(model.state_dict())
    s, z, _cond, mask = _inputs(config, 192, "cuda")
    pair = mask[:, :, None] & mask[:, None, :]
    ref64 = RFD4Trunk(config).cuda().eval().double()
    ref64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    with torch.no_grad():
        gold = ref64.pair_update_layers[0](s.double(), z.double(), mask) * pair[..., None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            base = model.pair_update_layers[0](s.bfloat16(), z.bfloat16(), mask).float() * pair[..., None]
            ours = fast.pair_update_layers[0](s.bfloat16(), z.bfloat16(), mask).float() * pair[..., None]
    assert _error(ours.double(), gold) <= 1.2 * _error(base.double(), gold) + 1e-4, (_error(ours.double(), gold), _error(base.double(), gold))
    assert ours[~pair].abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="the H100 backend")
def test_h100_graph_capture_reads_warm_weight_forms():
    """A graph captured under ``static_weights()`` after an eager warm-up replays equal to the eager call, and its replays re-run no
    weight cast (the bf16 weights of the token blocks and the PairTransition are forms the capture reads)."""
    from foldjet_engine.capture import static_weights

    length = 128
    model = _randomised(RFD4Trunk(CONFIG, backend="cuda").cuda(), 0).eval()
    s, z, cond, mask = _inputs(CONFIG, length, "cuda", seed=7)
    static = [s.bfloat16(), z.bfloat16(), cond, mask]

    def run():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            return model(*static)

    for _ in range(2):
        eager = run()
    graph = torch.cuda.CUDAGraph()
    with static_weights(), torch.cuda.graph(graph):
        out = run()
    graph.replay()
    assert torch.equal(out[0], eager[0]) and torch.equal(out[1], eager[1])
    kernels = [n for n in (graph_kernel_names(graph)) if "k_cast" in n]
    assert not kernels, kernels[:3]


def graph_kernel_names(graph) -> list[str]:
    """Kernel names of a captured graph, by replaying it under the profiler."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        graph.replay()
        torch.cuda.synchronize()
    return [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
