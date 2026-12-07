"""ProteinMPNN ``BackboneFeatures`` on the ``"triton"`` backend (``kernels/mpnn_edge_features``) against the pytorch backend and an fp64 reference.

The fp64 reference is the pytorch backend's own math in fp64 on the neighbour graph the backend under test chose (so only the edge-feature
arithmetic is compared, not tie-breaks of the KNN); forward and the gradients of every parameter use one fixed cotangent (bf16-exact, so
all three paths see the same). Pass rule, applied to the forward and to every gradient, stated once:

    max error vs fp64 <= max(pytorch backend's own max error, 8e-3)   and   rms error <= 1.25 x the pytorch backend's rms error

(errors relative to the reference's rms / max). The 8e-3 floor is the bf16 quantisation of the projection weight and the radial basis, which
both backends share; under fp32 the Triton backend is two orders of magnitude below the pytorch backend (whose cdist is a matmul form).
"""

import copy

import pytest
import torch

from foldjet_engine.modules.mpnn.module import ProteinMPNN, ProteinMPNNConfig

pytestmark = [pytest.mark.gpu]
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device")
dev = "cuda"


def _err(a: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = a.double() - ref.double()
    rms = d.square().mean().sqrt() / ref.double().square().mean().sqrt().clamp_min(1e-30)
    return float(rms), float(d.abs().max() / ref.double().abs().max().clamp_min(1e-30))


def _check(what: str, triton_out, pytorch_out, ref) -> None:
    rms_t, max_t = _err(triton_out, ref)
    rms_p, max_p = _err(pytorch_out, ref)
    assert max_t <= max(max_p, 8e-3), f"{what}: max {max_t:.2e} vs pytorch {max_p:.2e}"
    assert rms_t <= 1.25 * rms_p + 1e-9, f"{what}: rms {rms_t:.2e} vs pytorch {rms_p:.2e}"


def _make(length: int, batch: int, padded: int, segments: bool):
    torch.manual_seed(0)
    model = ProteinMPNN(ProteinMPNNConfig(k_neighbors=48), backend="pytorch").to(dev)
    features = model.backbone_features
    features.coordinate_noise = 0.0
    with torch.no_grad():  # non-trivial parameters everywhere
        features.edge_norm.weight.uniform_(0.5, 1.5)
        features.edge_norm.bias.normal_(0, 0.2)
        features.relative_position.embedding.weight.normal_(0, 1.0)
        features.relative_position.bias.normal_(0, 0.3)
        features.edge_projection.weight.normal_(0, 0.1)
    g = torch.Generator(device=dev).manual_seed(0)
    inp = model.make_inputs(length=length, samples=batch, depth=None, dtype=torch.float32, device=dev, generator=g)
    mask = inp["residue_mask"].clone()
    if padded:
        mask[:, length - padded :] = 0
    chain = inp["chain_index"].clone()
    if length >= 64:
        chain[:, length // 3 :] += 1  # a second chain break
    seg = torch.tensor([length // 2, length - length // 2], device=dev) if segments else None
    return features, (inp["backbone"], mask, inp["residue_index"], chain, seg)


def _assert_exact_knn(features, args, graph) -> None:
    """The graph's valid neighbour sets equal the exact fp64 k-nearest sets of the same masked ranking."""
    backbone, mask, _, _, segment_lengths = args
    ca = features._atoms(backbone.double(), mask)[:, :, 1]
    _, indices, edge_mask = copy.deepcopy(features).double()._nearest_neighbors(ca, mask.double(), segment_lengths)
    # ATen's cdist at fp64 is the exact path only below its matmul threshold; recompute directly
    distance = (ca[:, :, None] - ca[:, None]).norm(dim=-1)
    pair = mask.double()[:, None] * mask.double()[:, :, None]
    if segment_lengths is not None:
        seg = torch.arange(segment_lengths.numel(), device=ca.device).repeat_interleave(segment_lengths)
        pair = pair * (seg[:, None] == seg[None, :])
    adjusted = distance * pair + (1 - pair) * ((distance * pair).max(-1, keepdim=True).values + 100)
    exact = torch.topk(adjusted, indices.shape[-1], dim=-1, largest=False).indices
    valid = graph.edge_mask.bool()
    ours = torch.where(valid, graph.neighbor_indices, torch.full_like(graph.neighbor_indices, -1)).sort(-1).values
    want = torch.where(torch.gather(pair, 2, exact).bool(), exact, torch.full_like(exact, -1)).sort(-1).values
    assert torch.equal(ours, want), "the Triton neighbour sets differ from the exact fp64 ones"


def _run(features, args, backend, train, autocast, cot):
    features.set_backend(backend).train(train)
    for p in features.parameters():
        p.grad = None
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast), torch.enable_grad():
        graph = features(*args)
        if train:
            (graph.edge_features.float() * cot).sum().backward()
    grads = {n: p.grad.clone() for n, p in features.named_parameters() if p.grad is not None}
    return graph, grads


def _reference(features, args, indices, cot):
    ref = copy.deepcopy(features).double().set_backend("pytorch").train(False)
    backbone, mask, residue_index, chain, _ = args

    def knn(ca, residue_mask, segment_lengths):
        neighbours = torch.gather(ca[:, None].expand(-1, ca.shape[1], -1, -1), 2, indices[..., None].expand(-1, -1, -1, 3))
        pair = (residue_mask[:, None] * residue_mask[:, :, None]).to(ca.dtype)
        if segment_lengths is not None:
            seg = torch.arange(segment_lengths.numel(), device=ca.device).repeat_interleave(segment_lengths)
            pair = pair * (seg[:, None] == seg[None, :])
        return (ca[:, :, None] - neighbours).norm(dim=-1), indices, torch.gather(pair, 2, indices)

    ref._nearest_neighbors = knn
    with torch.enable_grad():
        graph = ref(backbone.double(), mask, residue_index, chain, args[4])
        (graph.edge_features * cot.double()).sum().backward()
    return graph, {n: p.grad.clone() for n, p in ref.named_parameters() if p.grad is not None}


CASES = [
    (64, 1, 0, False),
    (64, 3, 10, False),
    (64, 1, 34, False),  # 30 valid residues: K = 48 exceeds the valid neighbours of every row
    (200, 1, 0, False),
    (200, 1, 0, True),  # segment_lengths
    (1024, 1, 100, False),
    (1024, 3, 100, False),
    (4096, 1, 0, False),
]


@requires_cuda
@pytest.mark.parametrize("train", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("autocast", [True, False], ids=["bf16", "fp32"])
@pytest.mark.parametrize("length,batch,padded,segments", CASES)
def test_triton_features_vs_pytorch_and_fp64(length, batch, padded, segments, autocast, train):
    features, args = _make(length, batch, padded, segments)
    full = (*args[:4], args[4])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        shape = features.set_backend("pytorch")(*full).edge_features.shape
    cot = torch.randn(shape, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
    if autocast:
        cot = cot.bfloat16().float()
    graph_p, grads_p = _run(features, full, "pytorch", train, autocast, cot)
    graph_t, grads_t = _run(features, full, "triton", train, autocast, cot)

    # the same neighbour graph (sets; the order of exactly tied distances is the KNN's own) and mask
    assert torch.equal(graph_t.edge_mask, graph_p.edge_mask)
    valid = graph_p.edge_mask.bool()
    for_sort = lambda g: torch.where(valid, g.neighbor_indices, torch.full_like(g.neighbor_indices, -1)).sort(-1).values  # noqa: E731
    # the neighbour graph: the Triton KNN is exact (compared with an fp64 selection); the pytorch backend's cdist is a matmul form, so its
    # own boundary neighbours may differ from the exact set by ~1e-3 A -- those rows are not required to agree with it
    _assert_exact_knn(features, full, graph_t)
    different = (for_sort(graph_t) != for_sort(graph_p)).any(-1)
    assert float(different.float().mean()) <= 0.01, "the pytorch backend's neighbour sets differ in more than 1% of the rows"
    assert graph_t.edge_features.dtype == (torch.bfloat16 if autocast else torch.float32)
    assert not graph_t.edge_features[~valid].any(), "masked edges must be exactly zero"

    ref_p, gref_p = _reference(features, full, graph_p.neighbor_indices, cot)
    ref_t, gref_t = _reference(features, full, graph_t.neighbor_indices, cot)
    _check("forward", graph_t.edge_features, graph_p.edge_features, ref_t.edge_features)  # triton vs fp64 on its own graph, pytorch on its own
    # (pytorch's error is measured against ITS graph's reference)
    rms_p, max_p = _err(graph_p.edge_features, ref_p.edge_features)
    rms_t, max_t = _err(graph_t.edge_features, ref_t.edge_features)
    assert max_t <= max(max_p, 8e-3) and rms_t <= 1.25 * rms_p + 1e-9
    if train:
        for name, ref in gref_t.items():
            rms_p, max_p = _err(grads_p[name], gref_p[name])
            rms_t, max_t = _err(grads_t[name], ref)
            assert max_t <= max(max_p, 8e-3), f"grad {name}: max {max_t:.2e} vs pytorch {max_p:.2e}"
            assert rms_t <= 1.25 * rms_p + 1e-9, f"grad {name}: rms {rms_t:.2e} vs pytorch {rms_p:.2e}"


@requires_cuda
def test_triton_features_refuses_outside_range():
    features, args = _make(64, 1, 0, False)
    features.set_backend("triton")
    assert features.unsupported(args[0].double(), *args[1:4]) is not None


@requires_cuda
def test_triton_features_cuda_graph_replay_matches_eager():
    features, args = _make(1024, 1, 100, False)
    features.set_backend("triton").eval()
    full = args

    def step():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            graph = features(*full)
        return graph.edge_features, graph.neighbor_indices

    eager_features, eager_indices = step()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        step()
    torch.cuda.synchronize()
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured):
        out_features, out_indices = step()
    captured.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_indices, eager_indices)
    assert torch.equal(out_features, eager_features)


@requires_cuda
def test_triton_features_torch_compile():
    features, args = _make(200, 1, 0, False)
    features.set_backend("triton").eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        eager = features(*args).edge_features
        compiled = torch.compile(features, fullgraph=False)(*args).edge_features
    assert torch.allclose(compiled.float(), eager.float(), atol=2e-2, rtol=2e-2)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize(("batch", "length"), [(1, 1), (3, 5), (2, 300)])
def test_backbone_atoms_kernel(batch, length, dtype):
    from foldjet_engine.kernels.mpnn_edge_features.triton import backbone_atoms_op
    from foldjet_engine.modules.mpnn.features import _virtual_cb

    g = torch.Generator(device=dev).manual_seed(length)
    backbone = (10 * torch.randn(batch, length, 4, 3, device=dev, generator=g)).to(dtype)
    mask = (torch.rand(batch, length, device=dev, generator=g) > 0.3).float()
    got = backbone_atoms_op(backbone, mask)
    masked = backbone.double() * mask[:, :, None, None]
    want = torch.cat((masked, _virtual_cb(masked).unsqueeze(2)), dim=2)
    assert torch.equal(got[:, :, :4], masked.to(dtype))
    tolerance = 1e-5 if dtype == torch.float32 else 8e-3
    assert float((got.double() - want).abs().max() / want.abs().max().clamp_min(1)) <= tolerance


@requires_cuda
@pytest.mark.parametrize("train", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize(("length", "batch"), [(1, 1), (2, 3), (7, 1), (20, 2)])
def test_short_chains_run(length, batch, train):
    features, args = _make(length, batch, 0, False)
    cot = torch.randn(batch, length, min(features.k_neighbors, length), 128, device=dev)
    graph_p, grads_p = _run(features, args, "pytorch", train, True, cot)
    graph_t, grads_t = _run(features, args, "triton", train, True, cot)
    assert torch.isfinite(graph_t.edge_features).all() and graph_t.edge_features.shape == graph_p.edge_features.shape
    assert all(torch.isfinite(g).all() for g in grads_t.values()) and grads_t.keys() == grads_p.keys()


@requires_cuda
@pytest.mark.parametrize("autocast", [True, False], ids=["bf16", "fp32"])
@pytest.mark.parametrize("length,batch,padded,segments", CASES[:7])
def test_triton_features_coordinate_gradient(length, batch, padded, segments, autocast):
    features, args = _make(length, batch, padded, segments)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        shape = features.set_backend("pytorch")(*args).edge_features.shape
    cot = torch.randn(shape, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
    if autocast:
        cot = cot.bfloat16().float()
    results = {}
    for backend in ("pytorch", "triton"):
        backbone = args[0].clone().requires_grad_(True)
        graph, _ = _run(features, (backbone, *args[1:]), backend, True, autocast, cot)
        results[backend] = (graph, backbone.grad.clone())
    errors = {}
    for backend, (graph, grad) in results.items():
        indices = graph.neighbor_indices
        reference = copy.deepcopy(features).double().set_backend("pytorch").train(False)

        def knn(ca, residue_mask, segment_lengths, indices=indices):
            neighbours = torch.gather(ca[:, None].expand(-1, ca.shape[1], -1, -1), 2, indices[..., None].expand(-1, -1, -1, 3))
            pair = (residue_mask[:, None] * residue_mask[:, :, None]).to(ca.dtype)
            if segment_lengths is not None:
                seg = torch.arange(segment_lengths.numel(), device=ca.device).repeat_interleave(segment_lengths)
                pair = pair * (seg[:, None] == seg[None, :])
            # the self edge has distance 0: vector_norm gives it a zero gradient, as cdist does
            return torch.linalg.vector_norm(ca[:, :, None] - neighbours, dim=-1), indices, torch.gather(pair, 2, indices)

        reference._nearest_neighbors = knn
        backbone = args[0].double().clone().requires_grad_(True)
        with torch.enable_grad():
            out = reference(backbone, *args[1:])
            (out.edge_features * cot.double()).sum().backward()
        errors[backend] = _err(grad, backbone.grad)
    (rms_p, max_p), (rms_t, max_t) = errors["pytorch"], errors["triton"]
    assert max_t <= max(max_p, 8e-3), f"d backbone: max {max_t:.2e} vs pytorch {max_p:.2e}"
    assert rms_t <= max(1.25 * rms_p, 2e-3), f"d backbone: rms {rms_t:.2e} vs pytorch {rms_p:.2e}"
