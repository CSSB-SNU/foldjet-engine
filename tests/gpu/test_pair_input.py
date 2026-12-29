"""TemplatePairInput: the padded template-conditioned pair input of Genie 3 (modules/pair_input.py, kernels/pair_input)."""

import pytest
import torch

from foldjet_engine.modules.pair_input import TemplatePairInput

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


def _inputs(b, n, seed=0, front=10):
    module = TemplatePairInput(128, n_bins=65, n_global=front)
    g = torch.Generator(device="cuda").manual_seed(seed)
    return module.make_inputs(length=n, samples=b, depth=None, dtype=torch.float32, device="cuda", generator=g)


@pytest.mark.parametrize(("b", "n"), [(1, 16), (2, 64), (16, 128), (3, 100)])
def test_matches_the_reference_statements(b, n):
    kw = _inputs(b, n)
    got = TemplatePairInput(128, n_bins=65, backend="cuda")(**kw)
    want = TemplatePairInput(128, n_bins=65, backend="pytorch")(**kw)
    assert got.shape == want.shape == (b, n + kw["front"] + kw["back"], n + kw["front"] + kw["back"], 128)
    assert (got - want).abs().max() < 1e-5  # fp32: the quaternion Linear's four products in another order
    pad = torch.ones_like(got, dtype=torch.bool)
    f = kw["front"]
    pad[:, f : f + n, f : f + n] = False
    assert torch.count_nonzero(got[pad]) == 0  # the global tokens and the tail are zero


def test_accuracy_against_float64():
    kw = _inputs(4, 64, seed=1)
    got = TemplatePairInput(128, n_bins=65, backend="cuda")(**kw)
    ref = TemplatePairInput(128, n_bins=65, backend="pytorch")(**{k: (v.double() if torch.is_tensor(v) and torch.is_floating_point(v) else v) for k, v in kw.items()})
    err = (got.double() - ref).abs()
    scale = ref.abs().max()
    assert err.max() < 2**-21 * scale and err.square().mean().sqrt() < 2**-24 * scale, (err.max().item(), scale.item())


def test_cuda_graph_capture_replays_the_eager_result():
    kw = _inputs(2, 64, seed=2)
    module = TemplatePairInput(128, n_bins=65, backend="cuda")
    module(**kw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = module(**kw)
    kw["base"].copy_(torch.randn_like(kw["base"]))
    graph.replay()
    assert torch.equal(out, TemplatePairInput(128, n_bins=65, backend="cuda")(**kw))
