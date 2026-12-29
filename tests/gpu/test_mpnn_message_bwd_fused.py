"""The one-kernel backward of the ProteinMPNN node message (``kernels/mpnn_decoder_preact/triton/message_bwd_fused``), decoder and encoder.

Accuracy standard (not bit identity): against an fp64 run of the same math, every gradient of the fused path must be no further off than the
PyTorch bf16-autocast chain (rms within 1.1x; max within 1.5x or the fixed 8e-3 relative tolerance), or no further off than the older
kernels of the same family (within 1.05x). The fused path is forced on or off here, so small shapes reach it too.
"""

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.kernels._launch_config import gpu_key
from foldjet_engine.kernels.mpnn_decoder_preact.triton import decoder_message, message_bwd_fused
from foldjet_engine.kernels.mpnn_node_message.triton import triton_node_message_reduce_compute
from foldjet_engine.modules.mpnn.module import ProteinMPNN, ProteinMPNNConfig

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]

WIDTH = 128
SCALE = 30
FIXED_BF16 = 8.0e-3
DECODER_LEAVES = ("x", "edge", "s", "x_enc", "weight", "bias", "w2", "b2")
ENCODER_LEAVES = ("edge", "query", "table", "packed", "w2", "b2")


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

    mask = (torch.rand(rows, device="cuda", generator=g) > 0.1).float()
    past = mask * (torch.rand(rows, device="cuda", generator=g) > 0.5)
    node = lambda: rand(1, nodes, WIDTH)
    return {
        "x": node(),
        "s": node(),
        "x_enc": node(),
        "query": node().to(torch.bfloat16),
        "table": node().to(torch.bfloat16),
        "edge": rand(1, nodes, neighbors, WIDTH).to(torch.bfloat16),
        "index": torch.randint(0, nodes, (1, nodes, neighbors), device="cuda", generator=g),
        "weight": rand(WIDTH, 4 * WIDTH, scale=0.06).to(dtype),
        "packed": rand(WIDTH, 3 * WIDTH, scale=0.06).to(dtype),  # the edge block is a slice of row stride 384
        "bias": rand(WIDTH, scale=0.1).to(dtype),
        "w2": rand(WIDTH, WIDTH, scale=0.06).to(dtype),
        "b2": rand(WIDTH, scale=0.1).to(dtype),
        "mask": mask,
        "past": past,
        "future": mask - past,
        "cotangent": rand(1, nodes, WIDTH, scale=1e-2),
    }


def _leaves(x, names, dtype=None):
    return {n: x[n].detach().clone().to(dtype or x[n].dtype).requires_grad_() for n in names}


def _run(out, p, names, x):
    grads = torch.autograd.grad(out, [p[n] for n in names], x["cotangent"].to(out.dtype))
    return {"out": out.detach(), **dict(zip(names, grads, strict=True))}


def _decoder_kernel(x):
    p = _leaves(x, DECODER_LEAVES)
    out, _ = decoder_message(
        p["x"], p["edge"], p["s"], p["x_enc"], x["index"], p["weight"], p["bias"], x["future"], x["past"], p["w2"], p["b2"], x["mask"], SCALE
    )
    return _run(out, p, DECODER_LEAVES, x)


def _encoder_kernel(x):
    p = _leaves(x, ENCODER_LEAVES)
    out = triton_node_message_reduce_compute(
        p["edge"], p["query"], p["table"], x["index"], p["packed"][:, WIDTH : 2 * WIDTH], p["w2"], p["b2"],
        x["mask"].view(x["index"].shape), SCALE,
    )  # fmt: skip
    return _run(out, p, ENCODER_LEAVES, x)


def _reduce(pre, p, x, neighbors, dtype):
    hidden = F.gelu(F.linear(F.gelu(pre), p["w2"], p["b2"]))
    return (hidden.to(dtype) * x["mask"].view(-1, 1).to(dtype)).view(1, -1, neighbors, WIDTH).sum(-2) / SCALE


def _decoder_chain(x, neighbors, gold):
    p = _leaves(x, DECODER_LEAVES, torch.float64 if gold else None)
    index = x["index"].view(-1)
    groups = torch.arange(index.numel(), device="cuda") // neighbors
    dtype = torch.float64 if gold else torch.float32
    future, past = x["future"].view(-1, 1).to(dtype), x["past"].view(-1, 1).to(dtype)
    weight = p["weight"]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not gold):
        query = F.linear(p["x"][0], weight[:, :WIDTH], p["bias"])
        sequence = F.linear(p["s"][0], weight[:, 2 * WIDTH : 3 * WIDTH]) + F.linear(p["x"][0], weight[:, 3 * WIDTH :])
        encoder = F.linear(p["x_enc"][0], weight[:, 3 * WIDTH :])
        projected = F.linear(p["edge"].view(-1, WIDTH), weight[:, WIDTH : 2 * WIDTH])
        pre = query[groups] + (future + past) * projected + past * sequence[index] + future * encoder[index]
        out = _reduce(pre, p, x, neighbors, dtype)
    return _run(out, p, DECODER_LEAVES, x)


def _encoder_chain(x, neighbors, gold):
    p = _leaves(x, ENCODER_LEAVES, torch.float64 if gold else None)
    index = x["index"].view(-1)
    groups = torch.arange(index.numel(), device="cuda") // neighbors
    dtype = torch.float64 if gold else torch.float32
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not gold):
        pre = F.linear(p["edge"].view(-1, WIDTH), p["packed"][:, WIDTH : 2 * WIDTH]) + p["query"][0][groups] + p["table"][0][index]
        out = _reduce(pre, p, x, neighbors, dtype)
    return _run(out, p, ENCODER_LEAVES, x)


CASES = {"decoder": (_decoder_kernel, _decoder_chain), "encoder": (_encoder_kernel, _encoder_chain)}


def _force(monkeypatch, value):
    monkeypatch.setattr(message_bwd_fused, "enabled", lambda *a: value)


@pytest.mark.parametrize("layer", ["decoder", "encoder"])
@pytest.mark.parametrize("neighbors", [32, 48])
@pytest.mark.parametrize("nodes", [1, 7, 130, 1030])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_backward_vs_fp64(monkeypatch, layer, neighbors, nodes, dtype):
    kernel, chain = CASES[layer]
    x = _inputs(nodes, neighbors, nodes + neighbors, dtype)
    gold = chain(x, neighbors, gold=True)
    reference = chain(x, neighbors, gold=False)
    _force(monkeypatch, False)
    older = kernel(x)
    _force(monkeypatch, True)
    got = kernel(x)
    for name in got:
        if name == "out":
            continue  # the forward is not changed by the backward path
        assert got[name].shape == older[name].shape and got[name].dtype == older[name].dtype, name
        assert torch.isfinite(got[name]).all(), name
        rms, mx = _errors(got[name], gold[name])
        ref_rms, ref_mx = _errors(reference[name], gold[name])
        old_rms, old_mx = _errors(older[name], gold[name])
        assert rms <= max(1.1 * ref_rms, 1.05 * old_rms) + 1e-6, (name, rms, ref_rms, old_rms)
        assert mx <= max(1.5 * ref_mx, 1.05 * old_mx, FIXED_BF16), (name, mx, ref_mx, old_mx)


@pytest.mark.parametrize("layer", ["decoder", "encoder"])
def test_fused_backward_graph_replay_equals_eager(monkeypatch, layer):
    kernel = CASES[layer][0]
    x = _inputs(1500, 48, 3, torch.float32)
    _force(monkeypatch, True)
    eager = kernel(x)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(2):
            kernel(x)
    torch.cuda.synchronize()
    torch.autograd.graph.set_override_stale_capture_stream(True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel(x)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    torch.autograd.graph.set_override_stale_capture_stream(False)
    for name in eager:
        assert _errors(captured[name], eager[name])[0] <= 5e-4, name  # fp32 atomic sums: the order of the adds is not fixed


@pytest.mark.skipif(not (torch.cuda.is_available() and gpu_key() == "5090_sm120"), reason="the launch table of the RTX 5090")
def test_fused_backward_is_gated_by_the_launch_table():
    for neighbors in (32, 48):
        for nodes in (256, 1024, 15 * 640):
            assert message_bwd_fused.enabled(nodes, neighbors, True) and message_bwd_fused.enabled(nodes, neighbors, False)
        assert not message_bwd_fused.enabled(200, neighbors, True)  # the shortest decoder inputs keep the older kernels
    assert message_bwd_fused.enabled(40000, 48, True)  # above the last measured rung: clamped to it
    assert not message_bwd_fused.enabled(4096, 64, False)  # another neighbour count has no entry


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("consumed", [True, False])
def test_edge_handle_returns_the_next_consumers_gradient(monkeypatch, fused, consumed):
    """``pass_edge_states``: a second use of the edge states through the returned handle gives the same edge gradient as a second use of
    the tensor itself (added inside the one-kernel backward where it is enabled)."""
    x = _inputs(700, 48, 9, torch.float32)
    _force(monkeypatch, fused)
    other = torch.randn_like(x["edge"].float()).to(torch.bfloat16)
    results = []
    for through_handle in (False, True):
        p = _leaves(x, ENCODER_LEAVES)
        out, handle = triton_node_message_reduce_compute(
            p["edge"], p["query"], p["table"], x["index"], p["packed"][:, WIDTH : 2 * WIDTH], p["w2"], p["b2"],
            x["mask"].view(x["index"].shape), SCALE, pass_edge_states=True,
        )  # fmt: skip
        total = (out * x["cotangent"]).sum()
        if consumed:
            total = total + ((handle if through_handle else p["edge"]) * other).float().sum() * 1e-2
        results.append(torch.autograd.grad(total, p["edge"])[0])
    assert _errors(results[1], results[0])[0] <= 5e-3


@pytest.mark.parametrize("fused", [True, False])
def test_decoder_edge_handle_returns_the_next_consumers_gradient(monkeypatch, fused):
    x = _inputs(700, 48, 11, torch.float32)
    _force(monkeypatch, fused)
    other = torch.randn_like(x["edge"].float()).to(torch.bfloat16)
    results = []
    for through_handle in (False, True):
        p = _leaves(x, DECODER_LEAVES)
        out, _, handle = decoder_message(
            p["x"], p["edge"], p["s"], p["x_enc"], x["index"], p["weight"], p["bias"], x["future"], x["past"], p["w2"], p["b2"], x["mask"],
            SCALE, pass_edge_states=True,
        )  # fmt: skip
        total = (out * x["cotangent"]).sum() + ((handle if through_handle else p["edge"]) * other).float().sum() * 1e-2
        results.append(torch.autograd.grad(total, p["edge"])[0])
    assert _errors(results[1], results[0])[0] <= 5e-3


@pytest.mark.parametrize("checkpoint", [False, True])
def test_model_gradients_with_and_without_the_fused_backward(monkeypatch, checkpoint):
    """The layer composition with the edge handles (and under activation checkpointing): every parameter gradient as with the older path."""
    torch.manual_seed(0)
    model = ProteinMPNN(ProteinMPNNConfig(k_neighbors=48, neighbor_scale=30, coordinate_noise=0.0, dropout=0.0), backend="triton").cuda().train()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05)
    inputs = model.make_inputs(
        length=600, samples=2, depth=None, dtype=torch.float32, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)
    )
    grads = []
    for fused in (False, True):
        _force(monkeypatch, fused)
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**inputs, return_log_prob=True, checkpoint_layers=checkpoint and fused)
        out.float().gather(-1, inputs["sequence"][..., None]).sum().backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        assert _errors(grads[1][name], grads[0][name])[0] <= 6e-2, name
