"""H100: CUDA-graph REPLAY safety of the padded / row-padded training routes (a captured fwd + bwd step, replayed 50 times, next to a second
graph of another length, equals the eager step bit for bit and never faults).

Why it exists (2026-12-23, h4crash): a graph A/B harness saw a non-deterministic "illegal memory access" on replay of the square-padded D128 TriMul
route at L = 197 / 261. It was the harness: ``build()`` created ``x`` / ``cot`` as locals and returned only the ``CUDAGraph``, so the graph's
input tensors were freed when ``build`` returned. The caching allocator then reused their blocks (outputs drifted from the second replay on, and
``torch.cuda.graph.__enter__`` -- ``gc.collect()`` + ``empty_cache()`` -- of the NEXT capture ``cudaFree``d the segments the first graph still read:
the fault). The engine routes are replay-safe; this file pins that, and shows the contract in ``_Graph``: whatever a graph reads must be kept
alive by its owner for as long as the graph is replayed."""

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import TriangleAttention, TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


class _Graph:
    """One captured training step. ``self.inputs`` holds EVERYTHING the graph reads (x, cot, mask): a graph does not own its inputs."""

    def __init__(self, module, length, width, mask_kw, hold=True):
        dev = "cuda"
        g = torch.Generator(device=dev).manual_seed(length)
        x = (torch.randn(1, length, length, width, device=dev, dtype=torch.bfloat16, generator=g) * 0.5).requires_grad_(True)
        cot = torch.randn(1, length, length, width, device=dev, dtype=torch.bfloat16, generator=g) * 0.1
        keep = torch.ones(1, length, dtype=torch.bool, device=dev)
        self.out = {}
        self._record = [False]

        def step():
            y = module(x, keep) if mask_kw is None else module(x, **{mask_kw: keep})
            dx = torch.autograd.grad(y, x, cot)[0]
            if self._record[0]:
                self.out["y"], self.out["dx"] = y, dx
            else:
                self.out["ref"] = (y.detach().clone(), dx.clone())

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        self.ref = self.out.pop("ref")
        self._record[0] = True
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            step()
        torch.cuda.synchronize()
        self.inputs = (x, cot, keep) if hold else None

    def equals_eager(self):
        return torch.equal(self.out["y"], self.ref[0]) and torch.equal(self.out["dx"], self.ref[1])


def _module(kind):
    width = 256 if kind.startswith("d256") else 128
    m = TriangleMultiplication(d_pair=width, d_hidden=width, outgoing=True, p_drop=0.0, master_weights=False, backend="cuda").cuda()
    with torch.no_grad():
        randomize(m, torch.Generator(device="cuda").manual_seed(1))
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.mark.parametrize("kind", ["d128_square", "d128_rowpad", "d256_rowpad", "d256_square"])
@pytest.mark.parametrize("lengths", [(197, 261), (133, 157), (325, 197)])
def test_trimul_padded_training_graph_replays_equal_eager(kind, lengths):
    _needs_h100()
    old = (trimul_h100.ROWPAD_D128, trimul_h100.ROWPAD_TRAINING)
    trimul_h100.ROWPAD_D128 = kind == "d128_rowpad"
    trimul_h100.ROWPAD_TRAINING = kind == "d256_rowpad"
    try:
        module = _module(kind)
        width = 256 if kind.startswith("d256") else 128
        for n in lengths:   # the route under test is the one that runs
            probe = torch.empty(1, n, n, width, device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                row = {"d128_rowpad": trimul_h100.rowpad_d128_serves, "d256_rowpad": trimul_h100.rowpad_training_serves}.get(kind)
                if row is not None:
                    assert row(module, probe, bidirectional=False) is not None, (kind, n)
                else:
                    assert trimul_h100.training_pad_serves(module, probe, bidirectional=False) is not None, (kind, n)
        graphs = [_Graph(module, n, width, None) for n in lengths]
        graphs += [_Graph(module, lengths[0], width, None)]   # a second graph of the same length (the A/B harness shape)
        for r in range(50):
            for gr in graphs:
                gr.graph.replay()
            if r % 10 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        assert all(gr.equals_eager() for gr in graphs)
    finally:
        trimul_h100.ROWPAD_D128, trimul_h100.ROWPAD_TRAINING = old


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("lengths", [(192, 320), (320, 448)])
def test_triattn_up64_training_graph_replays_equal_eager(starting, lengths):
    """TriangleAttention training off the 128 granule (``h100_up64`` masked-tail kernels): same contract."""
    _needs_h100()
    torch.manual_seed(0)
    m = TriangleAttention(128, 4, starting=starting, master_weights=False, backend="cuda", p_drop=0.0).cuda().train()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
    for p in m.parameters():
        p.requires_grad_(False)
    graphs = [_Graph(m, n, 128, "mask") for n in lengths]
    for r in range(50):
        for gr in graphs:
            gr.graph.replay()
        if r % 10 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    assert all(gr.equals_eager() for gr in graphs)
