"""ProteinMPNN encoder edge tail in training: the fused forward / backward / weight-gradient kernels (``train_fused``).

Accuracy standard (not bit identity): against an fp64 run of the same math with the same dropout mask, the output and every one of the
ten gradients of the fused path must be no further off than the PyTorch bf16-autocast chain (rms within 1.1x; max within 1.5x or the
fixed 8e-3 relative tolerance), or, where the bf16 kernels of this family already differ from that chain (the output and the LayerNorm
gradients: the residual sum is stored in bf16), no further off than the staged kernels of ``compute.py`` (within 1.05x). The fused path
is forced on or off here, so small shapes reach it too.
"""

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.kernels._launch_config import gpu_key
from foldjet_engine.kernels.mpnn_edge_tail.triton import train_fused
from foldjet_engine.kernels.mpnn_edge_tail.triton.compute import edge_tail_compute

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]

WIDTH = 128
FIXED_BF16 = 8.0e-3
NAMES = ("out", "d_edge", "d_query", "d_table", "d_packed", "d_w2", "d_b2", "d_w3", "d_b3", "d_gamma", "d_beta")


def _errors(got, ref):
    got, ref = got.double(), ref.double()
    rms = ((got - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-30)).item()
    mx = ((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
    return rms, mx


def _inputs(nodes, neighbors, seed, dtype):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = nodes * neighbors

    def rand(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=g) * scale

    return {
        "edge": rand(rows, WIDTH).to(torch.bfloat16),
        "query": rand(nodes, WIDTH).to(torch.bfloat16),
        "table": rand(nodes, WIDTH).to(torch.bfloat16),
        "index": torch.randint(0, nodes, (rows,), device="cuda", generator=g),
        "packed": rand(WIDTH, 3 * WIDTH, scale=0.06).to(dtype),  # the edge block is a slice of row stride 384
        "w2": rand(WIDTH, WIDTH, scale=0.06).to(dtype),
        "b2": rand(WIDTH, scale=0.1).to(dtype),
        "w3": rand(WIDTH, WIDTH, scale=0.06).to(dtype),
        "b3": rand(WIDTH, scale=0.1).to(dtype),
        "gamma": (1.0 + rand(WIDTH, scale=0.1)).to(dtype),
        "beta": rand(WIDTH, scale=0.1).to(dtype),
        "cotangent": rand(rows, WIDTH, scale=1e-2).to(torch.bfloat16),
    }


LEAVES = ("edge", "query", "table", "packed", "w2", "b2", "w3", "b3", "gamma", "beta")


def _leaves(x, dtype=None):
    return {n: x[n].detach().clone().to(dtype or x[n].dtype).requires_grad_() for n in LEAVES}


def _kernel(x, probability, seed=None):
    if seed is None:
        seed = torch.tensor([11], device="cuda")
    p = _leaves(x)
    out = edge_tail_compute(
        p["edge"],
        p["query"],
        p["table"],
        x["index"],
        p["packed"][:, WIDTH : 2 * WIDTH],
        p["w2"],
        p["b2"],
        p["w3"],
        p["b3"],
        p["gamma"],
        p["beta"],
        1e-5,
        probability,
        seed,
    )
    grads = torch.autograd.grad(out, [p[n] for n in LEAVES], x["cotangent"])
    return dict(zip(NAMES, [out.detach(), *grads], strict=True))


def _chain(x, neighbors, scaled_mask, gold):
    """The PyTorch chain: fp64 (the gold), or bf16 autocast over the leaves' own dtypes (the reference)."""
    p = _leaves(x, torch.float64 if gold else None)
    groups = torch.arange(x["edge"].shape[0], device="cuda") // neighbors
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not gold):
        pre = F.linear(p["edge"], p["packed"][:, WIDTH : 2 * WIDTH]) + p["query"][groups] + p["table"][x["index"]]
        hidden = F.gelu(F.linear(F.gelu(pre), p["w2"], p["b2"]))
        update = F.linear(hidden, p["w3"], p["b3"]) * scaled_mask
        out = F.layer_norm(p["edge"] + update, (WIDTH,), p["gamma"], p["beta"], 1e-5)
    grads = torch.autograd.grad(out, [p[n] for n in LEAVES], x["cotangent"].to(out.dtype))
    return dict(zip(NAMES, [out.detach(), *grads], strict=True))


def _mask(x, neighbors, probability, seed=11):
    """The dropout mask of the kernels' Philox stream, as a scaled fp64 multiplier."""
    rows = x["edge"].shape[0]
    if not probability:
        return torch.ones((), device="cuda", dtype=torch.float64)
    keep = train_fused.forward(
        x["edge"],
        x["query"],
        x["table"],
        x["index"],
        x["packed"][:, WIDTH : 2 * WIDTH],
        x["w2"],
        x["b2"],
        x["w3"],
        x["b3"],
        x["gamma"],
        x["beta"],
        torch.tensor([seed], device="cuda"),
        1e-5,
        probability,
        neighbors,
    )[4].view(rows, WIDTH // 32)
    bits = (keep[:, :, None] >> torch.arange(32, device="cuda")) & 1
    return bits.reshape(rows, WIDTH).to(torch.float64) / (1.0 - probability)


def _force(monkeypatch, value):
    monkeypatch.setattr(train_fused, "enabled", lambda *a: value)


@pytest.mark.parametrize("nodes", [1, 7, 130, 1030])
@pytest.mark.parametrize("probability", [0.0, 0.1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_training_vs_fp64(monkeypatch, nodes, probability, dtype):
    neighbors = 48
    x = _inputs(nodes, neighbors, nodes, dtype)
    mask = _mask(x, neighbors, probability)
    gold = _chain(x, neighbors, mask, gold=True)
    reference = _chain(x, neighbors, mask.to(torch.float32), gold=False)
    _force(monkeypatch, False)
    staged = _kernel(x, probability)
    _force(monkeypatch, True)
    got = _kernel(x, probability)
    reference["out"] = reference["out"].to(torch.bfloat16)  # the kernel's output type (autocast leaves layer_norm in fp32)
    for name in NAMES:
        assert got[name].shape == reference[name].shape and torch.isfinite(got[name]).all(), name
        rms, mx = _errors(got[name], gold[name])
        ref_rms, ref_mx = _errors(reference[name], gold[name])
        staged_rms, staged_mx = _errors(staged[name], gold[name])
        assert rms <= max(1.1 * ref_rms, 1.05 * staged_rms) + 1e-6, (name, rms, ref_rms, staged_rms)
        assert mx <= max(1.5 * ref_mx, 1.05 * staged_mx, FIXED_BF16), (name, mx, ref_mx, staged_mx)


@pytest.mark.parametrize("neighbors", [32, 48])
def test_fused_matches_the_staged_kernels(monkeypatch, neighbors):
    """The same roundings and dropout stream as the seven kernels of ``compute.py``: equal to the GEMM accumulation order."""
    x = _inputs(777, neighbors, 5, torch.float32)
    _force(monkeypatch, False)
    staged = _kernel(x, 0.1)
    _force(monkeypatch, True)
    fused = _kernel(x, 0.1)
    for name in NAMES:
        assert _errors(fused[name], staged[name])[0] <= 5e-3, name


def test_fused_graph_replay_equals_eager(monkeypatch):
    seed = torch.tensor([11], device="cuda")  # made outside the capture
    x = _inputs(1500, 48, 3, torch.float32)
    _force(monkeypatch, True)
    eager = _kernel(x, 0.1, seed)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(2):
            _kernel(x, 0.1, seed)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _kernel(x, 0.1, seed)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    for name in NAMES:
        # the weight and vector gradients are fp32 atomic sums: their last bits (and so a few bf16 roundings of the weight
        # gradients) follow the program order
        assert _errors(captured[name], eager[name])[0] <= 5e-4, name


@pytest.mark.skipif(not (torch.cuda.is_available() and gpu_key() == "5090_sm120"), reason="the launch table of the RTX 5090")
def test_fused_path_is_gated_by_the_launch_table():
    device = torch.device("cuda")
    assert train_fused.enabled(48 * 1024, 48, device)
    assert train_fused.enabled(48 * 15 * 640, 48, device)
    assert train_fused.enabled(48 * 40000, 48, device)  # above the last rung: clamped to it
    assert not train_fused.enabled(48 * 256, 48, device)  # short inputs keep the staged kernels
    assert not train_fused.enabled(32 * 4096, 32, device)  # another neighbour count has no entry
