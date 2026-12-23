"""InvariantPointAttention.inference_glue: the fused path with cached projection weights and a split-K output projection (kernels/ipa/cuda/fused.py)."""

import pytest
import torch

from foldjet_engine.kernels.ipa.cuda.fused import linear_splitk
from foldjet_engine.modules.ipa import InvariantPointAttention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


def _module(seed=0):
    torch.manual_seed(seed)
    m = InvariantPointAttention(384, 128, n_head=12, d_hidden=16, n_point_qk=4, n_point_v=8, variant="multimer", scalar_bias=True, backend="cuda").cuda()
    for p in m.parameters():
        p.data.normal_(0, 0.05)
    return m.eval()


def _inputs(b, n, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mk = lambda *s, sc=1.0: torch.randn(*s, device="cuda", generator=g) * sc  # noqa: E731
    rots, _ = torch.linalg.qr(mk(b, n, 3, 3))
    return mk(b, n, 384), mk(b, n, n, 128), torch.ones(b, n, device="cuda", dtype=torch.bool), rots.contiguous(), mk(b, n, 3, sc=5.0)


@pytest.mark.parametrize("parts", [1, 2, 3])
def test_matches_the_autograd_route(parts):
    m = _module()
    args = _inputs(3, 40)
    with torch.no_grad():
        want = m(*args)
        m.inference_glue = parts
        got = m(*args)
    assert (got - want).abs().max() < 1e-4 * want.abs().max()


def test_linear_splitk_matches_the_linear():
    x = torch.randn(70, 1536, device="cuda")
    w = torch.randn(384, 1536, device="cuda") * 1536**-0.5
    b = torch.randn(384, device="cuda")
    ref = torch.nn.functional.linear(x.double(), w.double(), b.double())
    assert (linear_splitk(x, w, b, 3).double() - ref).abs().max() < 1e-4
    assert (linear_splitk(x, w, b, 1).double() - ref).abs().max() < 1e-4
