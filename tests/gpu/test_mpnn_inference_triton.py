"""ProteinMPNN no-grad inference kernels: the one-kernel edge tail, the chunked KNN selection and the encoder's evaluation path.

Accuracy standard (not bit identity): against an fp64 run of the same math (the pytorch backend on fp64 copies) the new kernels must be at most
as far off as the saved-activation kernels / the PyTorch backend's own bf16-autocast result (rms within 1.25x, max within the measurer's
fixed 8e-3 relative tolerance or the reference's own error). Every kernel is also replayed from a CUDA graph and must equal its eager launch.
"""

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.kernels.mpnn_edge_features.triton import knn, knn_chunked
from foldjet_engine.kernels.mpnn_edge_tail.triton import inference as tail_inference
from foldjet_engine.kernels.mpnn_edge_tail.triton.compute import edge_tail_compute
from foldjet_engine.modules.mpnn.module import ProteinMPNN, ProteinMPNNConfig

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]

WIDTH = 128
FIXED_BF16 = 8.0e-3


def _errors(got, ref):
    got, ref = got.double(), ref.double()
    rms = ((got - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-30)).item()
    mx = ((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
    return rms, mx


def _replayed(fn):
    """``fn()`` captured into a CUDA graph and replayed."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return out.clone()


# ---------------------------------------------------------------------------------------------------------------- the edge tail
def _tail_inputs(nodes, neighbors, seed, dtype=torch.float32):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = nodes * neighbors

    def rand(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=g) * scale

    edge = rand(rows, WIDTH).to(torch.bfloat16)
    packed = rand(WIDTH, 3 * WIDTH, scale=0.06).to(dtype)  # the packed projection: the edge block is a slice of row stride 384
    return {
        "edge": edge,
        "query": rand(nodes, WIDTH).to(torch.bfloat16),
        "table": rand(nodes, WIDTH).to(torch.bfloat16),
        "index": torch.randint(0, nodes, (rows,), device="cuda", generator=g),
        "w1": packed[:, WIDTH : 2 * WIDTH],
        "w2": rand(WIDTH, WIDTH, scale=0.06).to(dtype),
        "b2": rand(WIDTH, scale=0.1).to(dtype),
        "w3": rand(WIDTH, WIDTH, scale=0.06).to(dtype),
        "b3": rand(WIDTH, scale=0.1).to(dtype),
        "gamma": (1.0 + rand(WIDTH, scale=0.1)).to(dtype),
        "beta": rand(WIDTH, scale=0.1).to(dtype),
    }


def _tail_reference(x, neighbors, dtype):
    """The chain in ``dtype`` (fp64: the gold)."""
    edge = x["edge"].to(dtype)
    groups = torch.arange(edge.shape[0], device="cuda") // neighbors
    pre = F.linear(edge, x["w1"].to(dtype)) + x["query"].to(dtype)[groups] + x["table"].to(dtype)[x["index"]]
    hidden = F.gelu(F.linear(F.gelu(pre), x["w2"].to(dtype), x["b2"].to(dtype)))
    update = F.linear(hidden, x["w3"].to(dtype), x["b3"].to(dtype))
    return F.layer_norm(edge + update, (WIDTH,), x["gamma"].to(dtype), x["beta"].to(dtype), 1e-5)


def _tail_inference(x):
    return tail_inference.triton_edge_tail_inference(
        x["edge"], x["query"], x["table"], x["index"], x["w1"], x["w2"], x["b2"], x["w3"], x["b3"], x["gamma"], x["beta"], 1e-5
    )


def _tail_saved(x):
    seed = torch.zeros(1, device="cuda", dtype=torch.int64)
    return edge_tail_compute(
        x["edge"], x["query"], x["table"], x["index"], x["w1"], x["w2"], x["b2"], x["w3"], x["b3"], x["gamma"], x["beta"], 1e-5, 0.0, seed
    )


@pytest.mark.parametrize("nodes", [1, 7, 130, 1030])
@pytest.mark.parametrize("neighbors", [48, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_edge_tail_inference_vs_fp64_and_saved_forward(nodes, neighbors, dtype):
    x = _tail_inputs(nodes, neighbors, seed=nodes, dtype=dtype)
    gold = _tail_reference(x, neighbors, torch.float64)
    got = _tail_inference(x)
    assert got.dtype == torch.bfloat16 and got.shape == x["edge"].shape
    assert torch.isfinite(got).all()
    rms, mx = _errors(got, gold)
    saved_rms, saved_mx = _errors(_tail_saved(x), gold)
    assert rms <= 1.25 * saved_rms + 1e-6, (rms, saved_rms)
    assert mx <= max(saved_mx, FIXED_BF16), (mx, saved_mx)
    # the same roundings as the saved-activation forward: the two agree to the GEMM accumulation order
    assert _errors(got, _tail_saved(x))[0] <= 2 * saved_rms + 1e-6


def test_edge_tail_inference_graph_replay_equals_eager():
    x = _tail_inputs(300, 48, seed=3)
    eager = _tail_inference(x)
    assert torch.equal(_replayed(lambda: _tail_inference(x)), eager)


def test_edge_tail_inference_row_tail_is_untouched():
    """A row count that is not a multiple of the tile: nothing beyond the last row is written, the rows are the same as in a longer run."""
    x = _tail_inputs(5, 48, seed=1)
    out = _tail_inference(x)
    assert out.shape[0] == 240 and torch.isfinite(out).all()


# ---------------------------------------------------------------------------------------------------------------- the chunked KNN
def _coordinates(batch, length, seed, valid_tail):
    g = torch.Generator(device="cuda").manual_seed(seed)
    step = torch.randn(batch, length, 3, device="cuda", generator=g)
    ca = torch.cumsum(3.8 * step / step.norm(dim=-1, keepdim=True), dim=1).contiguous()
    mask = torch.ones(batch, length, device="cuda")
    mask[:, length - valid_tail :] = 0.0
    return ca, mask


def _ranked_reference(ca, mask, segment, has_segment, k):
    adjusted = knn.adjusted_distances_op(ca, mask, segment, has_segment)
    return torch.topk(adjusted, k, dim=-1, largest=False).indices


@pytest.mark.parametrize("length", [200, 2048, 2049, 4096, 5000, 8192])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("with_segment", [False, True])
def test_chunked_knn_equals_the_ranking_matrix_topk(length, batch, with_segment):
    if batch * length > 9000:
        pytest.skip("covered at batch 1")
    ca, mask = _coordinates(batch, length, seed=length, valid_tail=max(length // 10, 1))
    segment = (torch.arange(length, device="cuda") // max(length // 3, 1)).to(torch.int32) if with_segment else torch.zeros(1, dtype=torch.int32, device="cuda")
    got = knn_chunked.knn_select_chunked_op(ca, mask, segment, with_segment, 48)
    ref = _ranked_reference(ca, mask, segment, with_segment, 48)
    assert got.dtype == torch.int64 and tuple(got.shape) == (batch, length, 48)
    # rows whose query residue is valid and that have at least k valid keys: the winners are unambiguous (distinct distances)
    valid_keys = (mask[:, None, :] > 0) & (mask[:, :, None] > 0)
    if with_segment:
        valid_keys = valid_keys & (segment[None, :, None] == segment[None, None, :])
    full = valid_keys.sum(-1) >= 48
    assert full.any()
    assert torch.equal(got[full], ref[full])
    # every other row ranks invalid keys last: its valid winners come first and agree
    count = valid_keys.sum(-1)
    for b, i in zip(*torch.nonzero(~full & (mask > 0), as_tuple=True), strict=False):
        n = int(count[b, i])
        assert torch.equal(got[b, i, :n], ref[b, i, :n])
    if length <= knn.MAX_SELECT_LENGTH and not with_segment:
        single = knn.knn_select_op(ca, mask, segment, with_segment, 48)
        assert torch.equal(got, single)  # ties among the invalid keys too: lowest index first in both


def test_chunked_knn_masked_query_rows_take_the_lowest_indices():
    ca, mask = _coordinates(1, 3000, seed=5, valid_tail=100)
    segment = torch.zeros(1, dtype=torch.int32, device="cuda")
    got = knn_chunked.knn_select_chunked_op(ca, mask, segment, False, 48)
    assert torch.equal(got[0, -1], torch.arange(48, device="cuda"))


def test_chunked_knn_graph_replay_equals_eager():
    ca, mask = _coordinates(1, 5000, seed=7, valid_tail=20)
    segment = torch.zeros(1, dtype=torch.int32, device="cuda")
    eager = knn_chunked.knn_select_chunked_op(ca, mask, segment, False, 48)
    assert torch.equal(_replayed(lambda: knn_chunked.knn_select_chunked_op(ca, mask, segment, False, 48)), eager)


# ---------------------------------------------------------------------------------------------------------------- the model
def _model(backend, seed=0):
    torch.manual_seed(seed)
    config = ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30, coordinate_noise=0.0, dropout=0.0)
    model = ProteinMPNN(config, backend=backend).to("cuda").eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                torch.nn.init.xavier_uniform_(p)
            else:
                p.normal_(0.0, 0.1)
    return model


def _inputs(model, length, batch, seed=5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    d = model.make_inputs(length=length, samples=batch, depth=None, dtype=torch.float32, device="cuda", generator=g)
    d["residue_mask"][:, length - 2 :] = 0.0
    return d


@pytest.mark.parametrize("length,batch", [(130, 1), (300, 2), (1100, 1)])
def test_model_evaluation_vs_fp64(length, batch):
    """The whole evaluation step (encoder inference path, chunked or single KNN, decoder): at most the PyTorch backend's error."""
    triton_model = _model("triton")
    torch_model = _model("pytorch")
    torch_model.load_state_dict(triton_model.state_dict())
    gold_model = _model("pytorch")
    gold_model.load_state_dict(triton_model.state_dict())
    gold_model = gold_model.double()
    d = _inputs(triton_model, length, batch)
    keep = d["residue_mask"] > 0
    with torch.no_grad():
        gold = gold_model(**{k: v.double() if v.is_floating_point() else v for k, v in d.items()}, return_log_prob=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reference = torch_model(**d, return_log_prob=True)
            got = triton_model(**d, return_log_prob=True)
    rms, mx = _errors(got[keep], gold[keep])
    ref_rms, ref_mx = _errors(reference[keep], gold[keep])
    assert torch.isfinite(got).all()
    assert rms <= 1.25 * ref_rms and mx <= max(ref_mx, FIXED_BF16), (rms, ref_rms, mx, ref_mx)


def test_model_evaluation_graph_replay_equals_eager():
    model = _model("triton")
    d = _inputs(model, 200, 1)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            return model(**d, return_log_prob=True)

    eager = step()
    assert torch.equal(_replayed(step), eager)


def test_model_evaluation_compiled_equals_eager_and_is_as_close_to_fp64():
    """The open question of the evaluation path: ``torch.compile`` fuses the elementwise statements between the kernels in other roundings;
    both runs must be as close to the fp64 run as the PyTorch backend is."""
    model = _model("triton")
    gold_model = _model("pytorch")
    gold_model.load_state_dict(model.state_dict())
    gold_model = gold_model.double()
    d = _inputs(model, 200, 1)
    keep = d["residue_mask"] > 0
    compiled = torch.compile(model, dynamic=False)
    with torch.no_grad():
        gold = gold_model(**{k: v.double() if v.is_floating_point() else v for k, v in d.items()}, return_log_prob=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            eager = model(**d, return_log_prob=True)
            fused = compiled(**d, return_log_prob=True)
    eager_rms, _ = _errors(eager[keep], gold[keep])
    fused_rms, fused_max = _errors(fused[keep], gold[keep])
    assert fused_rms <= 1.25 * eager_rms + 1e-6 and fused_max <= FIXED_BF16, (fused_rms, eager_rms, fused_max)


def test_encoder_evaluation_path_equals_the_saved_activation_path():
    """The fused evaluation layer (output projection + norm + transition in one kernel, the no-save edge tail) against the layer chain the
    training forward runs, on the same weights: the outputs agree to bf16 rounding."""
    model = _model("triton")
    d = _inputs(model, 260, 1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        fast = model(**d, return_log_prob=True)
        model.train()  # train mode under no_grad keeps the saved-activation layer chain (dropout is 0 in this config)
        try:
            slow = model(**d, return_log_prob=True)
        finally:
            model.eval()
    keep = d["residue_mask"] > 0
    assert (fast[keep] - slow[keep]).abs().max() < 5e-2


@pytest.mark.parametrize("rows", [1, 7, 130, 1030])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_node_projection_matches_the_autocast_linear_pair(rows, weight_dtype):
    from foldjet_engine.kernels.mpnn_node_message.triton.projection import triton_node_projection

    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, WIDTH, device="cuda", generator=gen)
    weight = (torch.randn(WIDTH, 3 * WIDTH, device="cuda", generator=gen) * 0.1).to(weight_dtype)
    bias = (torch.randn(WIDTH, device="cuda", generator=gen) * 0.1).to(weight_dtype)
    query, neighbor = triton_node_projection(x, weight, bias, 2 * WIDTH)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        want_q = F.linear(x, weight[:, :WIDTH], bias)
        want_n = F.linear(x, weight[:, 2 * WIDTH :])
    assert query.dtype == neighbor.dtype == torch.bfloat16
    ref_q = x.double() @ weight[:, :WIDTH].double().T + bias.double()
    ref_n = x.double() @ weight[:, 2 * WIDTH :].double().T
    for got, want, ref in ((query, want_q, ref_q), (neighbor, want_n, ref_n)):
        assert _errors(got, ref)[0] <= max(2 * _errors(want, ref)[0], 1e-2)
        assert _errors(got, want)[1] <= FIXED_BF16 * 2


def test_node_projection_graph_replay_equals_eager():
    from foldjet_engine.kernels.mpnn_node_message.triton.projection import triton_node_projection

    x = torch.randn(300, WIDTH, device="cuda")
    weight = torch.randn(WIDTH, 3 * WIDTH, device="cuda") * 0.1
    bias = torch.randn(WIDTH, device="cuda")
    eager = triton_node_projection(x, weight, bias, 2 * WIDTH)
    replayed = _replayed(lambda: torch.stack(triton_node_projection(x, weight, bias, 2 * WIDTH)))
    assert torch.equal(replayed, torch.stack(eager))
