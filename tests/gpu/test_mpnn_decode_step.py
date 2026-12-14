"""The decoder projection's autoregressive step form (``modules.mpnn.layers.DecoderStepProjection``).

The property the whole thing stands on: a step, applied position by position with the node tables the step itself builds, IS
``PackedDecoderProjection``'s own teacher-forced forward over the full tensor -- on both backends, for the query term as well as the
gathers and the masks. Everything else here is the usual contract: the accuracy standard against an fp64 run of the same math (not bit
identity), the Triton range refused with a reason, a CUDA-graph capture and replay of a step, and the autograd backward of a step whose
node tables span more positions than its query rows.
"""

import pytest
import torch

from foldjet_engine.modules.mpnn.layers import DecoderStepProjection, PackedDecoderProjection
from foldjet_engine.modules.mpnn.module import build_decoding_masks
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


def _projection(backend: str, seed: int, dtype: torch.dtype) -> PackedDecoderProjection:
    torch.manual_seed(seed)  # the initialiser draws from the global generator: every backend gets the same weights
    projection = PackedDecoderProjection(WIDTH, WIDTH, WIDTH).cuda()
    _randomize(projection, seed)
    return projection.to(dtype).set_backend(backend)


def _graph(batch, length, fixed, seed, k=K):
    g = torch.Generator(device="cuda").manual_seed(seed)
    residue_mask = torch.ones(batch, length, device="cuda")
    residue_mask[:, max(length - 3, 1) :] = 0.0
    neighbor_indices = torch.randint(0, length, (batch, length, k), device="cuda", generator=g)
    neighbor_indices[:, :, 0] = torch.arange(length, device="cuda")  # a self edge, as the KNN graph has
    neighbor_mask = residue_mask.unsqueeze(-1) * torch.gather(
        residue_mask.unsqueeze(1).expand(-1, length, -1), 2, neighbor_indices
    )
    order = torch.argsort(torch.rand(batch, length, device="cuda", generator=g), dim=-1)
    patch = torch.arange(length, device="cuda").expand(batch, length).contiguous()
    future, past = build_decoding_masks(neighbor_indices, residue_mask, order, patch, fixed, neighbor_mask)
    return neighbor_indices, future, past


def _inputs(batch, length, seed, dtype, k=K):
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    node = torch.randn(batch, length, WIDTH, device="cuda", generator=g).to(dtype)
    edge = torch.randn(batch, length, k, WIDTH, device="cuda", generator=g).to(torch.bfloat16 if dtype != torch.float64 else dtype)
    sequence = torch.randn(batch, length, WIDTH, device="cuda", generator=g).to(dtype)
    encoder = torch.randn(batch, length, WIDTH, device="cuda", generator=g).to(dtype)
    return node, edge, sequence, encoder


def _errors(got, ref):
    got, ref = got.double(), ref.double()
    rms = ((got - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-30)).item()
    mx = ((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
    return rms, mx


def _step_over_positions(step, node, edge, sequence_table, encoder_table, indices, future, past):
    """The step form at one position at a time, stacked back into the full ``[B, L, K, 128]`` preactivation."""
    rows = []
    for position in range(node.shape[1]):
        window = slice(position, position + 1)
        rows.append(
            step(
                node[:, window].contiguous(),
                edge[:, window].contiguous(),
                sequence_table,
                encoder_table,
                indices[:, window].contiguous(),
                future[:, window].contiguous(),
                past[:, window].contiguous(),
            )
        )
    return torch.cat(rows, dim=1)


#: one ulp of bfloat16 (8 mantissa bits). The step's node-side query GEMM runs at M = S rows where the teacher-forced one runs at M = L
#: and cuBLAS promises no reduction order across M, so the two fp32 query terms can differ in their last bits: the result's bf16 rounding
#: then moves by at most one ulp.
BF16_ULP = 2.0**-8


@pytest.mark.parametrize("backend", ["pytorch", "triton"])
@pytest.mark.parametrize(("batch", "length", "fixed"), [(1, 64, 0), (8, 68, 0), (3, 77, "scalar"), (1, 200, "scalar")])
def test_step_by_step_reproduces_the_teacher_forced_forward(backend, batch, length, fixed):
    """``PackedDecoderProjection(x, E, s, x_enc, idx, f, p) == step(x, E, step.sequence_term(s, x), step.encoder_term(x_enc), ...)``, one
    position per call: the step is the projection's own forward, and no further from an fp64 run of that forward than the forward is."""
    seed = 11 * length + batch
    indices, future, past = _graph(batch, length, length // 5 if fixed == "scalar" else 0, seed)
    reference = _projection("pytorch", seed, torch.float64)
    node64, edge64, sequence64, encoder64 = _inputs(batch, length, seed, torch.float64)
    with torch.no_grad():
        gold = reference(node64, edge64, sequence64, encoder64, indices, future.double(), past.double())

    projection = _projection(backend, seed, torch.float32)
    step = projection.decode_step()
    assert step.backend == backend
    node, edge, sequence, encoder = _inputs(batch, length, seed, torch.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        full = projection(node, edge, sequence, encoder, indices, future, past)
        sequence_table = step.sequence_term(sequence, node)
        encoder_table = step.encoder_term(encoder)
        stepped = _step_over_positions(step, node, edge, sequence_table, encoder_table, indices, future, past)
    assert stepped.shape == full.shape and stepped.dtype == full.dtype
    rms, mx = _errors(stepped, full)
    step_rms, step_max = _errors(stepped, gold)
    full_rms, full_max = _errors(full, gold)
    print(
        f"{backend} B={batch} L={length} fixed={fixed}: step vs full rms {rms:.3e} max {mx:.3e}; "
        f"vs fp64 rms step {step_rms:.3e} full {full_rms:.3e}, max step {step_max:.3e} full {full_max:.3e}"
    )
    # where the two round: on "triton" the step accumulates in fp32 and lands ONE bf16 rounding from the full forward's; on "pytorch"
    # both accumulate in bf16 but in a different order (the step's sequence table is the two past-masked terms summed once, in fp32),
    # which puts them a few ulps apart -- and the step on the fp64-nearer side of the two
    ulps = 1 if backend == "triton" else 4
    assert mx <= ulps * BF16_ULP, (backend, mx)
    assert rms <= ulps * BF16_ULP, (backend, rms)
    assert step_rms <= full_rms * 1.25 + 1e-9, (backend, step_rms, full_rms)
    assert step_max <= max(full_max, FIXED_BF16), (backend, step_max, full_max)


@pytest.mark.parametrize(("batch", "length", "fixed"), [(1, 64, 0), (8, 68, 0), (3, 77, "scalar")])
def test_step_by_step_reproduces_the_teacher_forced_forward_in_fp64(batch, length, fixed):
    """The same equality on the reference backend, in fp64: the step merges the projection's two past-masked gathers into one table
    (``W_seq s + W_nbr x``, the factorisation that makes a step O(B K)), so the two differ only by that sum's rounding."""
    seed = 17 * length + batch
    indices, future, past = _graph(batch, length, length // 5 if fixed == "scalar" else 0, seed)
    projection = _projection("pytorch", seed, torch.float64)
    step = projection.decode_step()
    node, edge, sequence, encoder = _inputs(batch, length, seed, torch.float64)
    with torch.no_grad():
        full = projection(node, edge, sequence, encoder, indices, future.double(), past.double())
        stepped = _step_over_positions(
            step, node, edge, step.sequence_term(sequence, node), step.encoder_term(encoder), indices, future.double(), past.double()
        )
    rms, mx = _errors(stepped, full)
    print(f"pytorch fp64 B={batch} L={length} fixed={fixed}: step vs full forward rms {rms:.3e} max {mx:.3e}")
    assert rms <= 1e-14 and mx <= 1e-13, (rms, mx)


@pytest.mark.parametrize(("batch", "length", "fixed"), [(1, 64, 0), (8, 68, 0), (3, 77, "scalar")])
def test_step_accuracy_against_fp64(batch, length, fixed):
    """The accuracy standard: the Triton step is no further from an fp64 run of the same math than the PyTorch step is."""
    seed = 13 * length + batch
    indices, future, past = _graph(batch, length, length // 5 if fixed == "scalar" else 0, seed)
    results = {}
    for name, backend, dtype, autocast in (
        ("ref", "pytorch", torch.float64, False),
        ("torch", "pytorch", torch.float32, True),
        ("triton", "triton", torch.float32, True),
    ):
        step = _projection(backend, seed, dtype).decode_step()
        node, edge, sequence, encoder = _inputs(batch, length, seed, dtype)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            tables = (step.sequence_term(sequence, node), step.encoder_term(encoder))
            results[name] = _step_over_positions(step, node, edge, *tables, indices, future, past)
    tri_rms, tri_max = _errors(results["triton"], results["ref"])
    py_rms, py_max = _errors(results["torch"], results["ref"])
    print(f"B={batch} L={length} fixed={fixed}: rms triton {tri_rms:.3e} torch {py_rms:.3e}; max {tri_max:.3e} {py_max:.3e}")
    assert tri_rms <= py_rms * 1.25 + 1e-9
    assert tri_max <= max(py_max, FIXED_BF16)


def test_step_shares_the_projections_parameters_and_state_dict():
    projection = _projection("triton", 3, torch.float32)
    before = torch.cuda.get_rng_state(), torch.random.get_rng_state()
    step = projection.decode_step()
    assert step.weight is projection.weight and step.bias is projection.bias  # shared, not copied
    assert sorted(step.state_dict()) == sorted(projection.state_dict())  # one checkpoint loads into either
    after = (torch.cuda.get_rng_state(), torch.random.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert projection.decode_step(backend="pytorch").backend == "pytorch"
    # a weight write is seen: nothing of the weights is snapshotted, and the cached contiguous sequence block is keyed on the
    # weight's (data_ptr, _version), so it is rebuilt rather than served stale
    features = torch.randn(2, 4, WIDTH, device="cuda")
    nodes = torch.randn(2, 4, WIDTH, device="cuda")
    before_term = step.sequence_term(features, nodes).clone()
    with torch.no_grad():
        projection.weight.add_(0.125)
    assert step.weight is projection.weight
    after_term = step.sequence_term(features, nodes)
    assert not torch.allclose(before_term, after_term)
    assert torch.allclose(after_term, projection.node_side(nodes, features, nodes)[1])  # node_side's own second term


def test_step_refuses_outside_its_range_with_a_reason():
    batch, length = 2, 64
    indices, future, past = _graph(batch, length, 0, 1)
    step = _projection("triton", 1, torch.float32).decode_step()
    node, edge, sequence, encoder = _inputs(batch, length, 1, torch.float32)
    tables = (step.sequence_term(sequence, node), step.encoder_term(encoder))
    args = (node[:, :1].contiguous(), edge[:, :1].contiguous(), *tables, indices[:, :1].contiguous(), future[:, :1], past[:, :1])
    with torch.autocast("cuda", dtype=torch.bfloat16):  # fp32 masters are in range only under bf16 autocast, as everywhere here
        assert step.unsupported(*args) is None
        bad_edges = (*args[:1], args[1].float(), *args[2:])
        assert "bf16" in step.unsupported(*bad_edges)
        with pytest.raises(BackendUnsupported):
            step(*bad_edges)
        strided = tables[0][:, ::2]
        assert "contiguous" in step.unsupported(args[0], args[1], strided, tables[1], *args[4:])
        assert "positions" in step.unsupported(args[0], args[1], tables[0], tables[1][:, :-1].contiguous(), *args[4:])
    assert "bf16 parameters" in step.unsupported(*args)  # outside autocast the fp32 packed weight is refused with its own reason


def test_step_cuda_graph_capture_and_replay():
    """A step on the step form, captured and replayed: the replay must equal the eager step it was captured from, and the tables must be
    read at replay time (a write between replays shows)."""
    batch, length = 8, 68
    indices, future, past = _graph(batch, length, 0, 7)
    step = _projection("triton", 7, torch.float32).decode_step()
    node, edge, sequence, encoder = _inputs(batch, length, 7, torch.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        sequence_table = step.sequence_term(sequence, node)
        encoder_table = step.encoder_term(encoder)
        # every tensor a replay reads is allocated once, as a decode allocates them
        static = {
            "node": node[:, 3:4].contiguous(),
            "edge": edge[:, 3:4].contiguous(),
            "indices": indices[:, 3:4].contiguous(),
            "future": future[:, 3:4].contiguous(),
            "past": past[:, 3:4].contiguous(),
        }

        def one_step():
            return step(static["node"], static["edge"], sequence_table, encoder_table, static["indices"], static["future"], static["past"])

        eager = one_step().clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                one_step()
        torch.cuda.current_stream().wait_stream(stream)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            out = one_step()
    captured.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)

    # the sequence table's row for a decoded position is rewritten between steps: the replay must read the new values
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        sequence_table.copy_(step.sequence_term(sequence + 1.0, node))
        after = one_step().clone()
    captured.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, after) and not torch.equal(after, eager)


def test_step_backward_scatters_into_the_tables():
    """The step's autograd: the tables span L positions while the query rows are S < L, so their gradients have the TABLES' shape (the
    preactivation kernel's own scatter). Triton against the reference backend's own distance from fp64."""
    batch, length, window = 3, 77, 5
    indices, future, past = _graph(batch, length, 0, 23)
    grads = {}
    for name, backend, dtype, autocast in (
        ("ref", "pytorch", torch.float64, False),
        ("torch", "pytorch", torch.float32, True),
        ("triton", "triton", torch.float32, True),
    ):
        step = _projection(backend, 23, dtype).decode_step()
        node, edge, sequence, encoder = _inputs(batch, length, 23, dtype)
        tables = [step.sequence_term(sequence, node).detach().requires_grad_(), step.encoder_term(encoder).detach().requires_grad_()]
        query = node[:, :window].contiguous().detach().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            pre = step(query, edge[:, :window].contiguous(), *tables, indices[:, :window].contiguous(), future[:, :window], past[:, :window])
        g = torch.Generator(device="cuda").manual_seed(5)
        pre.backward(torch.randn(pre.shape, device="cuda", generator=g).to(pre.dtype))
        assert tuple(tables[0].grad.shape) == (batch, length, WIDTH)
        grads[name] = {"d_sequence": tables[0].grad, "d_encoder": tables[1].grad, "d_query": query.grad}
    for key, ref in grads["ref"].items():
        tri_rms, tri_max = _errors(grads["triton"][key], ref)
        py_rms, py_max = _errors(grads["torch"][key], ref)
        print(f"step backward {key}: rms triton {tri_rms:.3e} torch {py_rms:.3e}; max {tri_max:.3e} {py_max:.3e}")
        assert tri_rms <= py_rms * 1.25 + 1e-9, (key, tri_rms, py_rms)
        assert tri_max <= max(py_max, FIXED_BF16), (key, tri_max, py_max)


def test_step_class_is_state_dict_compatible_with_the_projection():
    projection = PackedDecoderProjection(WIDTH, WIDTH, WIDTH)
    step = DecoderStepProjection(WIDTH, WIDTH, WIDTH)
    report = step.load_state_dict(projection.state_dict())
    assert report.missing_keys == [] and report.unexpected_keys == []
    assert step.backends == ("pytorch", "triton") and step.version == 1
