"""Any-L (ROWPAD) inference K3 through the software-pipelined k3pipe (``FJE_TRIMUL_ANYL_K3``): same products in the same order as k3.cu, so y must equal
the unpipelined route bit for bit, plain / tail-packed / wave-balanced."""

import pytest
import torch

from foldjet_engine import _switches
from foldjet_engine.modules import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul paths")


def _module(d, hidden, outgoing, seed=1):
    from foldjet_engine.measure import config as C

    g = torch.Generator(device="cuda").manual_seed(seed)
    ref = TriangleMultiplication(d, d_hidden=hidden, outgoing=outgoing, p_drop=0.0).cuda().float()
    C.randomize(ref, g)
    ref.set_master_weights()
    return ref, g


@needs_h100
@pytest.mark.parametrize("length,outgoing", [(208, True), (272, False), (336, True), (160, False), (144, True), (200, True), (65, False)])
def test_pipelined_rowpad_k3_is_bit_identical(length, outgoing):
    ref, g = _module(384, 256, outgoing)
    kern = ref.set_backend("cuda").eval()
    pair = torch.randn(1, length, length, 384, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 11 :] = False
    out = {}
    for tag, pipe, tp in (("plain", 0, 0), ("pipe", 1, 0), ("pipe_tp", 1, 1), ("pipe_bal", 1, 2), ("tp_bal", 0, 2)):
        with _switches.override(FJE_TRIMUL_ANYL_K3=pipe, FJE_TRIMUL_TAILPACK=tp), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            assert kern.unsupported(pair, mask) is None
            out[tag] = kern(pair, mask).clone()
    for tag in ("pipe", "pipe_tp", "pipe_bal", "tp_bal"):
        assert torch.equal(out["plain"], out[tag]), (tag, float((out["plain"].float() - out[tag].float()).abs().max()))
