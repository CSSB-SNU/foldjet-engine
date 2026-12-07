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


def _graph(batch, length, fixed, groups, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    residue_mask = torch.ones(batch, length, device="cuda")
    residue_mask[:, length - 3 :] = 0.0
    if batch > 1:
        residue_mask[1, length // 2 :] = 0.0
    neighbor_indices = torch.randint(0, length, (batch, length, K), device="cuda", generator=g)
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


def _inputs(batch, length, seed):
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    node = torch.randn(batch, length, WIDTH, device="cuda", generator=g)
    edge = torch.randn(batch, length, K, WIDTH, device="cuda", generator=g).to(torch.bfloat16)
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


def _check(batch, length, fixed, groups, grad):
    seed = 3 * length + batch
    graph = _graph(batch, length, fixed, groups, seed)
    inputs = _inputs(batch, length, seed)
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
