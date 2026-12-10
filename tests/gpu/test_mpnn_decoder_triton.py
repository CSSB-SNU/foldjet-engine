"""ProteinMPNN decoder Triton backend (``kernels/mpnn_decoder_preact``): ``DecoderLayer`` / ``PackedDecoderProjection`` / ``MPNNDecoder``.

Accuracy standard (not bit identity): the Triton output and every gradient (all parameters and the four inputs) must be at most as far from an
fp64 run of the same math (the pytorch backend on fp64 copies) as the PyTorch backend's own bf16-autocast result is, in rms and in max error
(rms and max relative to the reference magnitude; the measurer's GREEN rule max|x - gold| / max|gold| <= max(err_pytorch, 8e-3), and rms within 1.25x of the PyTorch backend, the rounding noise of the shared downstream statements). The cases cover odd
lengths, batches, padded residues, the three ``fixed_decoding_order_length`` forms (0, scalar, tensor), decoding patches, evaluation and
training (dropout 0 so the runs are comparable), and a CUDA-graph replay.
"""

import copy

import pytest
import torch

from foldjet_engine.modules.mpnn.layers import DecoderLayer, PackedDecoderProjection
from foldjet_engine.modules.mpnn.module import MPNNDecoder, ProteinMPNN, ProteinMPNNConfig, build_decoding_masks
from foldjet_engine.modules.primitives import BackendUnsupported

pytestmark = [pytest.mark.gpu]

K = 48
WIDTH = 128
#: the measurer's fixed accuracy standard for bf16 / master (``measure.config.FIXED``): tol = max(err_pytorch, FIXED)
FIXED_BF16 = 8.0e-3


def _randomize(module: torch.nn.Module, seed: int) -> None:
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            noise = torch.randn(p.shape, generator=g)
            p.add_((noise * (0.5 / max(p.shape[-1], 1) ** 0.5 if p.dim() > 1 else 0.1)).to(p.device, p.dtype))


def _graph(batch, length, fixed, groups, seed, k=K):
    g = torch.Generator(device="cuda").manual_seed(seed)
    residue_mask = torch.ones(batch, length, device="cuda")
    residue_mask[:, max(length - 3, 1) :] = 0.0
    if batch > 1:
        residue_mask[1, length // 2 :] = 0.0
    neighbor_indices = torch.randint(0, length, (batch, length, k), device="cuda", generator=g)
    neighbor_indices[:, :, 0] = torch.arange(length, device="cuda")  # a self edge, as the KNN graph has
    neighbor_mask = residue_mask.unsqueeze(-1) * torch.gather(
        residue_mask.unsqueeze(1).expand(-1, length, -1), 2, neighbor_indices
    )
    decoding_order = torch.argsort(torch.rand(batch, length, device="cuda", generator=g), dim=-1)
    patch_index = torch.arange(length, device="cuda").expand(batch, length).contiguous() // groups
    if fixed == "tensor":
        fixed_length = torch.tensor([length // 4, 0, 5][:batch] + [3] * max(0, batch - 3), device="cuda")
    elif fixed == "scalar":
        fixed_length = length // 5
    else:
        fixed_length = 0
    future, past = build_decoding_masks(neighbor_indices, residue_mask, decoding_order, patch_index, fixed_length, neighbor_mask)
    return neighbor_indices, residue_mask, neighbor_mask, future, past


def _inputs(batch, length, seed, k=K):
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    node = torch.randn(batch, length, WIDTH, device="cuda", generator=g)
    edge = torch.randn(batch, length, k, WIDTH, device="cuda", generator=g).to(torch.bfloat16)
    sequence = torch.randn(batch, length, WIDTH, device="cuda", generator=g)
    encoder = torch.randn(batch, length, WIDTH, device="cuda", generator=g)
    return node, edge, sequence, encoder


def _errors(got, ref):
    got, ref = got.double(), ref.double()
    rms = ((got - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-30)).item()
    mx = ((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
    return rms, mx


def _layer(backend, seed=0, dtype=torch.float32):
    torch.manual_seed(seed)  # the initialiser draws from the global generator: every backend gets the same weights
    layer = DecoderLayer(WIDTH, WIDTH, WIDTH, 0.0, K).cuda()
    _randomize(layer, seed)
    layer = layer.to(dtype)
    layer.set_backend(backend)
    for sub in layer.modules():
        if sub is not layer and hasattr(sub, "has_backend") and sub.has_backend(backend):
            sub.set_backend(backend)
    return layer


def _run(layer, inputs, graph, grad, autocast, dtype):
    # as MPNNDecoder does under autocast: the edge states reach the layers in the autocast dtype
    node, edge, sequence, encoder = (
        t.detach().to(torch.bfloat16 if (autocast and t.dim() == 4) else dtype).requires_grad_(grad) for t in inputs
    )
    indices, residue_mask, edge_mask, future, past = graph
    args = (node, edge, sequence, encoder, indices, future.to(dtype) if future.is_floating_point() else future,
            past.to(dtype) if past.is_floating_point() else past, residue_mask.to(dtype), edge_mask.to(dtype))
    with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        out = layer(*args)
    grads = {}
    if grad:
        g = torch.Generator(device="cuda").manual_seed(99)
        weight = torch.randn(out.shape, device="cuda", generator=g).to(out.dtype)
        out.backward(weight)
        grads = {"d_node": node.grad, "d_edge": edge.grad, "d_sequence": sequence.grad, "d_encoder": encoder.grad}
        grads |= {f"d_{n}": p.grad for n, p in layer.named_parameters()}
    return out.detach(), grads


def _check(batch, length, fixed, groups, grad, k=K):
    seed = 3 * length + batch
    graph = _graph(batch, length, fixed, groups, seed, k)
    inputs = _inputs(batch, length, seed, k)
    reference = _layer("pytorch", seed, torch.float64)
    ref_out, ref_grads = _run(reference, inputs, graph, grad, False, torch.float64)
    torch_layer = _layer("pytorch", seed)
    torch_out, torch_grads = _run(torch_layer, inputs, graph, grad, True, torch.float32)
    triton_layer = _layer("triton", seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert triton_layer.unsupported(*_layer_args(inputs, graph)) is None
    triton_out, triton_grads = _run(triton_layer, inputs, graph, grad, True, torch.float32)
    rows = [("out", triton_out, torch_out, ref_out)] + [(n, triton_grads[n], torch_grads[n], ref_grads[n]) for n in ref_grads]
    worst = []
    for name, tri, py, ref in rows:
        tri_rms, tri_max = _errors(tri, ref)
        py_rms, py_max = _errors(py, ref)
        worst.append((name, tri_rms, py_rms, tri_max, py_max))
        print(f"B={batch} L={length} fixed={fixed} grad={grad} {name}: rms triton {tri_rms:.3e} torch {py_rms:.3e}; max triton {tri_max:.3e} torch {py_max:.3e}")
    for name, tri_rms, py_rms, tri_max, py_max in worst:
        assert tri_rms <= py_rms * 1.25 + 1e-6, (name, tri_rms, py_rms)  # downstream bf16 rounding noise is shared by both backends
        assert tri_max <= max(py_max, FIXED_BF16), (name, tri_max, py_max)  # the measurer's GREEN rule: tol = max(err_pytorch, fixed)


def _layer_args(inputs, graph):
    node, edge, sequence, encoder = (t.detach() for t in inputs)
    indices, residue_mask, edge_mask, future, past = graph
    edge = edge.to(torch.bfloat16)
    return node, edge, sequence, encoder, indices, future, past, residue_mask, edge_mask


@pytest.mark.parametrize(("batch", "length"), [(1, 64), (1, 200), (3, 77), (1, 1024), (3, 200)])
@pytest.mark.parametrize("fixed", [0, "scalar", "tensor"])
def test_decoder_layer_eval(batch, length, fixed):
    _check(batch, length, fixed, groups=1 if fixed != "tensor" else 3, grad=False)


@pytest.mark.parametrize(("batch", "length"), [(1, 64), (1, 200), (3, 77), (1, 1024)])
@pytest.mark.parametrize("fixed", [0, "scalar", "tensor"])
def test_decoder_layer_train(batch, length, fixed):
    _check(batch, length, fixed, groups=2 if fixed != "scalar" else 1, grad=True)


def test_decoder_layer_eval_4096():
    _check(1, 4096, "scalar", groups=1, grad=False)


def test_refuses_outside_range_with_a_reason():
    graph = _graph(1, 64, 0, 1, 0)
    inputs = _inputs(1, 64, 0)
    layer = _layer("triton")
    args = list(_layer_args(inputs, graph))
    args[1] = args[1].float()  # fp32 edge states: outside the bf16 kernels
    assert "bf16" in layer.unsupported(*args)
    with pytest.raises(BackendUnsupported):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            layer(*args)


def test_decoder_layer_cuda_graph_replay():
    graph = _graph(1, 200, "scalar", 1, 5)
    inputs = _inputs(1, 200, 5)
    layer = _layer("triton")
    args = _layer_args(inputs, graph)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        eager = layer(*args).clone()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            layer(*args)
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            out = layer(*args)
    captured.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def _model(backend, seed, dtype):
    config = ProteinMPNNConfig(k_neighbors=K, dropout=0.0, coordinate_noise=0.0)
    torch.manual_seed(seed)
    model = ProteinMPNN(config).cuda()
    _randomize(model, seed)
    model = model.to(dtype)
    model.set_backend(backend)
    return model


@pytest.mark.parametrize(("batch", "length", "train"), [(1, 1100, False), (2, 1030, False), (1, 1100, True), (2, 1030, True)])
def test_full_model_decoder_triton(batch, length, train):
    seed = 7 + length
    reference = _model("pytorch", seed, torch.float64)
    torch_model = _model("pytorch", seed, torch.float32)
    triton_model = _model("triton", seed, torch.float32)
    for m in (reference, torch_model, triton_model):
        m.train(train)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    inputs = torch_model.make_inputs(length=length, samples=batch, depth=None, dtype=torch.float32, device="cuda", generator=generator)
    inputs["fixed_decoding_order_length"] = 3

    def run(model, dtype, autocast):
        kwargs = {k: (v.to(dtype) if k == "backbone" else v) for k, v in inputs.items()}
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            out = model(**kwargs, return_log_prob=True)
        grads = {}
        if train:
            weights = torch.randn(out.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)).to(out.dtype)
            out.backward(weights)
            grads = {n: p.grad for n, p in model.named_parameters() if n.startswith(("decoder.", "sequence_embedding", "output_projection"))}
        return out.detach(), grads

    ref_out, ref_grads = run(reference, torch.float64, False)
    py_out, py_grads = run(torch_model, torch.float32, True)
    tri_out, tri_grads = run(triton_model, torch.float32, True)
    tri_rms, tri_max = _errors(tri_out, ref_out)
    py_rms, py_max = _errors(py_out, ref_out)
    print(f"model B={batch} L={length} train={train}: log-prob rms triton {tri_rms:.3e} torch {py_rms:.3e}; max {tri_max:.3e} {py_max:.3e}")
    assert tri_rms <= py_rms * 1.25 + 1e-6
    for name, ref in ref_grads.items():
        tri_rms, tri_max = _errors(tri_grads[name], ref)
        py_rms, py_max = _errors(py_grads[name], ref)
        print(f"  {name}: rms triton {tri_rms:.3e} torch {py_rms:.3e}; max {tri_max:.3e} {py_max:.3e}")
        assert tri_rms <= py_rms * 1.25 + 1e-6, name


def test_decoder_stack_and_projection_backends_exist():
    assert "triton" in MPNNDecoder.backends and "triton" in PackedDecoderProjection.backends and "triton" in DecoderLayer.backends
    assert copy.copy(DecoderLayer.backends) == ("pytorch", "triton")


def _projection(backend, seed, dtype):
    torch.manual_seed(seed)
    projection = PackedDecoderProjection(WIDTH, WIDTH, WIDTH).cuda()
    _randomize(projection, seed)
    return projection.to(dtype).set_backend(backend)


@pytest.mark.parametrize(("batch", "length", "fixed"), [(1, 200, "scalar"), (3, 77, "tensor"), (1, 1024, 0)])
def test_preactivation_stage_is_at_least_as_accurate_as_pytorch(batch, length, fixed):
    """The edge-sized stage alone (the preactivation and the gradients of its inputs and parameters), where the kernel's single rounding
    against the reference's five shows: strictly no worse than the PyTorch backend, in rms and in max."""
    seed = 5 * length + batch
    graph = _graph(batch, length, fixed, 2, seed)
    inputs = _inputs(batch, length, seed)
    indices, _, _, future, past = graph
    results = {}
    for name, backend, dtype, autocast in (("ref", "pytorch", torch.float64, False), ("torch", "pytorch", torch.float32, True), ("triton", "triton", torch.float32, True)):
        projection = _projection(backend, seed, dtype)
        node, edge, sequence, encoder = (
            t.detach().to(torch.bfloat16 if (autocast and t.dim() == 4) else dtype).requires_grad_() for t in inputs
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            pre = projection(node, edge, sequence, encoder, indices, future.to(dtype), past.to(dtype))
        weight = torch.randn(pre.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3)).to(pre.dtype)
        pre.backward(weight)
        results[name] = {
            "pre": pre.detach(), "d_node": node.grad, "d_edge": edge.grad, "d_sequence": sequence.grad, "d_encoder": encoder.grad,
            "d_weight": projection.weight.grad, "d_bias": projection.bias.grad,
        }
    for key, ref in results["ref"].items():
        tri_rms, tri_max = _errors(results["triton"][key], ref)
        py_rms, py_max = _errors(results["torch"][key], ref)
        print(f"preact stage B={batch} L={length} fixed={fixed} {key}: rms triton {tri_rms:.3e} torch {py_rms:.3e}; max triton {tri_max:.3e} torch {py_max:.3e}")
        assert tri_rms <= py_rms * 1.0 + 1e-9, key
        assert tri_max <= py_max * 1.0 + 1e-9, key


@pytest.mark.parametrize(("batch", "length"), [(1, 1), (3, 2), (1, 7), (2, 20), (1, 33)])
@pytest.mark.parametrize("grad", [False, True], ids=["eval", "train"])
def test_decoder_layer_short_chains(batch, length, grad):
    """Chains shorter than the 48 neighbours: the graph has K = L edges per node."""
    _check(batch, length, 0, groups=1, grad=grad, k=min(K, length))


@pytest.mark.parametrize(("batch", "length", "k"), [(1, 1, 1), (3, 77, 48), (2, 1030, 48)])
@pytest.mark.parametrize("fixed", [0, "scalar", "tensor"])
def test_decoding_masks_kernel_equals_the_reference(batch, length, k, fixed):
    from foldjet_engine.kernels.mpnn_decoder_preact.triton import decoding_masks_op

    g = torch.Generator(device="cuda").manual_seed(length + batch)
    indices = torch.randint(0, length, (batch, length, k), device="cuda", generator=g)
    indices[:, :, 0] = torch.arange(length, device="cuda")
    edge_mask = (torch.rand(batch, length, k, device="cuda", generator=g) > 0.2).float()
    order = torch.argsort(torch.rand(batch, length, device="cuda", generator=g), dim=-1)
    patch = (torch.arange(length, device="cuda").expand(batch, length) // 2).contiguous()
    if fixed == "tensor":
        lengths = torch.randint(0, length + 1, (batch,), device="cuda", generator=g)
    else:
        lengths = torch.full((batch,), 0 if fixed == 0 else length // 3, device="cuda")
    argument = lengths if fixed == "tensor" else int(lengths[0])
    want = build_decoding_masks(indices, edge_mask[..., 0], order, patch, argument, edge_mask)
    got = decoding_masks_op(indices, edge_mask, order, patch, lengths.contiguous())
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


@pytest.mark.parametrize("rows", [1, 77, 1030])
def test_node_update_with_dropout_vs_fp64(rows):
    """The fused message update + transition with dropout: the reference redraws the kernels' Philox masks, so output and every
    gradient are comparable element by element."""
    import triton
    import triton.language as tl

    from foldjet_engine.kernels.mpnn_transition.triton.main import residual_transition

    @triton.jit
    def draw(seed_ptr, out_ptr, count, BLOCK: tl.constexpr):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(out_ptr + offset, tl.rand(tl.load(seed_ptr), offset, n_rounds=7), mask=offset < count)

    probability, eps = 0.1, 1e-5
    g = torch.Generator(device="cuda").manual_seed(rows)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=g) * scale

    seed = torch.tensor([1234567, 7654321], device="cuda", dtype=torch.int64)
    masks = []
    for index in range(2):
        uniform = torch.empty(rows * WIDTH, device="cuda")
        draw[(triton.cdiv(rows * WIDTH, 1024),)](seed[index : index + 1], uniform, rows * WIDTH, BLOCK=1024)
        masks.append((uniform.view(rows, WIDTH) < 1.0 - probability).float() / (1.0 - probability))
    values = {
        "x": randn(rows, WIDTH), "w1": randn(4 * WIDTH, WIDTH, scale=WIDTH**-0.5), "b1": randn(4 * WIDTH, scale=0.1),
        "w2": randn(WIDTH, 4 * WIDTH, scale=(4 * WIDTH) ** -0.5), "b2": randn(WIDTH, scale=0.1), "gamma": 1 + randn(WIDTH, scale=0.1),
        "beta": randn(WIDTH, scale=0.1), "r": randn(rows, WIDTH), "wo": randn(WIDTH, WIDTH, scale=WIDTH**-0.5),
        "bo": randn(WIDTH, scale=0.1), "gamma0": 1 + randn(WIDTH, scale=0.1), "beta0": randn(WIDTH, scale=0.1),
    }  # fmt: skip
    scale = torch.rand(rows, device="cuda", generator=g)
    row_mask = (torch.rand(rows, device="cuda", generator=g) > 0.2).float() if rows > 1 else torch.ones(1, device="cuda")
    cotangent = randn(rows, WIDTH)

    def run(mode):
        dtype = torch.float64 if mode == "ref" else torch.float32
        v = {n: t.detach().to(dtype).requires_grad_() for n, t in values.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mode != "ref"):
            if mode == "triton":
                out = residual_transition(
                    v["x"], v["w1"], v["b1"], v["w2"], v["b2"], v["gamma"], v["beta"], eps=eps, probability=probability,
                    row_mask=row_mask, seed=seed, message=v["r"], message_weight=v["wo"], message_bias=v["bo"],
                    message_scale=scale, message_gamma=v["gamma0"], message_beta=v["beta0"],
                )  # fmt: skip
            else:
                F = torch.nn.functional
                message = F.linear(v["r"], v["wo"]) + scale.to(dtype)[:, None] * v["bo"]
                x = F.layer_norm(v["x"] + message * masks[1].to(dtype), (WIDTH,), v["gamma0"], v["beta0"], eps)
                hidden = F.gelu(F.linear(x, v["w1"], v["b1"]))
                update = F.linear(hidden, v["w2"], v["b2"])
                out = F.layer_norm(x + update * masks[0].to(dtype), (WIDTH,), v["gamma"], v["beta"], eps) * row_mask.to(dtype)[:, None]
        out.backward(cotangent.to(out.dtype))
        return {"out": out.detach()} | {f"d_{n}": t.grad for n, t in v.items()}

    reference, pytorch, ours = run("ref"), run("pytorch"), run("triton")
    for name, ref in reference.items():
        tri_rms, tri_max = _errors(ours[name], ref)
        py_rms, py_max = _errors(pytorch[name], ref)
        print(f"node update rows={rows} {name}: rms triton {tri_rms:.3e} torch {py_rms:.3e}; max {tri_max:.3e} {py_max:.3e}")
        assert tri_rms <= py_rms * 1.25 + 1e-6, name
        assert tri_max <= max(py_max, FIXED_BF16), name


@pytest.mark.parametrize(("batch", "length"), [(1, 1), (3, 77), (2, 1030)])
def test_bucket_embedding_matches_the_reference(batch, length):
    from foldjet_engine.kernels.mpnn_relative_position.triton import bucket_embed_op

    g = torch.Generator(device="cuda").manual_seed(length)
    index = torch.randint(0, 21, (batch, length), device="cuda", generator=g)
    table = torch.randn(21, WIDTH, device="cuda", generator=g)
    cotangent = torch.randn(batch, length, WIDTH, device="cuda", generator=g)
    reference = table.double().requires_grad_()
    torch.nn.functional.embedding(index, reference).backward(cotangent.double())
    ours = table.clone().requires_grad_()
    out = bucket_embed_op(index, ours)
    assert torch.equal(out, torch.nn.functional.embedding(index, table))
    out.backward(cotangent)
    rms, mx = _errors(ours.grad, reference.grad)
    assert mx <= 1e-5 and rms <= 1e-5
