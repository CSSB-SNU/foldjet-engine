"""H100 TriangleAttention row-blocked inference (the working set past ``INFERENCE_WORKSET_FRACTION``: d_pair 384 / 448 / 512 at L >= ~1700), both nodes, at
multiples of 64 and of 128, against the fp32 PyTorch module -- forced here by a small cap on a small shape.  The ending node's blocks are read and
written in place (``h100_rows.ln_rows`` / ``h100_rows.lt_mm_rows``)."""

import copy

import pytest
import torch

from foldjet_engine.measure.config import randomize

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L", [192, 256, 320, 384])
def test_row_blocked(monkeypatch, starting: bool, L: int) -> None:
    _needs_h100()
    from foldjet_engine.kernels.integrations import triattn_h100_sm90 as integ
    from foldjet_engine.kernels.triangle_attention.cuda import h100_rows
    from foldjet_engine.modules.triangle import TriangleAttention

    d, h = 384, 12
    torch.manual_seed(0)
    m = TriangleAttention(d, h, starting=starting, master_weights=True, backend="cuda").cuda().eval()
    with torch.no_grad():
        randomize(m, torch.Generator(device="cuda").manual_seed(1))
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(1, L, L, d, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[:, L - 40 :] = False
    mask[:, 5] = False
    ref_m = copy.deepcopy(m).float().set_backend("pytorch")
    calls = []
    real = h100_rows.ext
    monkeypatch.setattr(h100_rows, "ext", lambda: calls.append(1) or real())
    with torch.no_grad():
        assert m._cuda_route(x, mask)[0] == "sm90"
        one = m(x, mask)
        assert not calls
        total = integ._total_memory(0)
        per = integ._bytes_per_token(integ.GENERIC, d, h, False)[0] * L * L
        monkeypatch.setattr(integ, "INFERENCE_WORKSET_FRACTION", per / 1.5 / total)
        blocked = m(x, mask)
        assert bool(calls) == (not starting)  # the in-place kernels: the ending node's blocks only
        ref = ref_m(x.float(), mask)
    ref_upd = ref - x.float()
    for out in (one, blocked):
        assert torch.isfinite(out).all()
        assert ((out.float() - x.float()) - ref_upd).norm() / ref_upd.norm() < 1.5e-2
