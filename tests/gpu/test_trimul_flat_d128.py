"""H100: the flat tight-extent form of the one-direction D128 TriMul training call (``trimul_h100.update_flat_d128``).

A tight extent L % 16 == 0 (not a multiple of 64) runs on its own L x L tokens: B1 / B7 tile the L^2 token-flat plane in 64-token tiles that
straddle pair rows, K1 / save-K3 take the partial last key tile through their tensor maps, the contractions run square. Judged against the
float64 reference (rms / max) and against the row-padded plane of the same call (``FJE_TRIMUL_FLAT_D128=0``): y, dx, every parameter
gradient, the frozen-weights form (dx alone), a partly masked pair, and a captured pair of blocks.
"""

import pytest
import torch

from foldjet_engine import _switches as sw
from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _stats(a, ref):
    d = a.double() - ref.double()
    return float(d.pow(2).mean().sqrt()), float(d.abs().max())


def _run(module, pair, cot, keep, flat):
    x = pair.clone().requires_grad_(True)
    with trimul_h100.rowpad_d128_scope(), sw.override(FJE_TRIMUL_FLAT_D128="1" if flat else "0"):
        y = module(x, keep)
        y.backward(cot)
    grads = {n: p.grad.detach().clone() for n, p in module.named_parameters() if p.grad is not None}
    for p in module.parameters():
        p.grad = None
    return y.detach().clone(), x.grad.detach().clone(), grads


@pytest.mark.parametrize("length", [144, 176, 208, 240, 272, 304])
@pytest.mark.parametrize("partial_mask", [False, True])
@pytest.mark.parametrize("frozen", [False, True])
def test_flat_d128_matches_float64_and_the_row_padded_plane(length, partial_mask, frozen):
    _needs_h100()
    torch.manual_seed(0)
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    if partial_mask:
        keep[:, length - 7 :] = False
        keep[:, 3] = False
    for outgoing in (True, False):
        module = TriangleMultiplication(d_pair=128, d_hidden=128, outgoing=outgoing, p_drop=0.0, master_weights=not frozen, backend="cuda").cuda()
        with torch.no_grad():
            randomize(module, torch.Generator(device="cuda").manual_seed(1))
        if frozen:
            for p in module.parameters():
                p.requires_grad_(False)
        pair = torch.randn(1, length, length, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        cot = torch.randn_like(pair) * 0.1
        y1, dx1, g1 = _run(module, pair, cot, keep, True)
        y0, dx0, g0 = _run(module, pair, cot, keep, False)
        ref = TriangleMultiplication(128, d_hidden=128, outgoing=outgoing, p_drop=0.0, backend="pytorch").cuda().double()
        with torch.no_grad():
            for n, p in ref.named_parameters():
                p.copy_(module.get_parameter(n).double())
        x64 = pair.double().requires_grad_(True)
        y64 = ref(x64, keep)
        y64.backward(cot.double())
        sy, sdx = float(y64.detach().pow(2).mean().sqrt()), float(x64.grad.pow(2).mean().sqrt())
        e1, e0 = _stats(y1, y64.detach()), _stats(y0, y64.detach())
        d1, d0 = _stats(dx1, x64.grad), _stats(dx0, x64.grad)
        print(f"L{length} out={outgoing} frozen={frozen} mask={partial_mask}: y rms {e1[0]:.3e} max {e1[1]:.3e} (rowpad {e0[0]:.3e}/{e0[1]:.3e}); dx rms {d1[0]:.3e} max {d1[1]:.3e} (rowpad {d0[0]:.3e}/{d0[1]:.3e}); scale {sy:.3e}/{sdx:.3e}")
        assert y1.is_contiguous() and y1.shape == pair.shape and bool(torch.isfinite(y1).all()) and bool(torch.isfinite(dx1).all())
        # rms within 1.1x of the row-padded plane's; the largest single element within 1.4x, which is the margin the two routes' LayerNorm
        # passes need: both run the conflict-free passes (``ln_cf.cuh``), whose per-token fp32 sums are formed in another order, and the
        # flat route's 64-token tiles straddle pair rows where the plane's do not -- one element of a tile can land on the other side of a
        # bf16 rounding step (the distributions agree: the rms terms are equal to three digits).
        assert e1[0] <= 1.1 * e0[0] + 1e-3 * sy and e1[1] <= 1.4 * e0[1] + 1e-3 * float(y64.detach().abs().max())
        assert d1[0] <= 1.1 * d0[0] + 1e-3 * sdx and d1[1] <= 1.4 * d0[1] + 1e-3 * float(x64.grad.abs().max())
        assert g0.keys() == g1.keys()
        for k, p in ref.named_parameters():
            if p.grad is None or frozen:
                continue
            a1, a0 = _stats(g1[k], p.grad), _stats(g0[k], p.grad)
            scale = float(p.grad.pow(2).mean().sqrt())
            print(f"   grad {k}: flat rms {a1[0]:.3e} max {a1[1]:.3e}; rowpad {a0[0]:.3e} / {a0[1]:.3e}; scale {scale:.3e}")
            assert a1[0] <= 1.1 * a0[0] + 1e-3 * scale, k
            assert a1[1] <= 1.4 * a0[1] + 1e-3 * float(p.grad.abs().max()), k


@pytest.mark.parametrize("length", [208, 240])
def test_flat_d128_captured_pair_of_blocks_replays_to_the_eager_result(length):
    _needs_h100()
    torch.manual_seed(0)
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    keep[:, length - 9 :] = False
    module = TriangleMultiplication(d_pair=128, d_hidden=128, outgoing=True, p_drop=0.0, master_weights=False, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    for p in module.parameters():
        p.requires_grad_(False)
    pair = torch.randn(1, length, length, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    with trimul_h100.rowpad_d128_scope(), torch.no_grad():
        eager = module(module(pair, keep), keep)
        module(pair, keep)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = module(module(pair, keep), keep)
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(out, eager)
