"""TriMul inference at the odd 64-multiples, the last cliffs: D256 L192 on the port with the wave-balanced ring K1, D128 incoming L832 with the
transposed-read K1 (planes in the NT form), and the folded K3 weights made once per parameter version."""

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100 as integration
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style
from foldjet_engine.modules import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]
H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not H100, reason="the H100 (sm_90a) TriMul paths")


def _module(d, outgoing, seed=1):
    from foldjet_engine.measure import config as C

    g = torch.Generator(device="cuda").manual_seed(seed)
    ref = TriangleMultiplication(d, outgoing=outgoing, p_drop=0.0).cuda().float()
    C.randomize(ref, g)
    ref.set_master_weights()
    return ref, g


def _run(kern, pair, mask):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert kern.unsupported(pair, mask) is None
        return kern(pair, mask).clone()


@needs_h100
@pytest.mark.parametrize("length", [192, 320])
def test_ring_balanced_k1_is_bit_identical(length, monkeypatch):
    ref, g = _module(256, False)
    kern = ref.set_backend("cuda").eval()
    pair = torch.randn(1, length, length, 256, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 9 :] = False
    out = {}
    for tag, lengths in (("plain", ()), ("balanced", (length,))):
        monkeypatch.setattr(h100_b200style, "ODD64_BAL_N", {256: lengths})
        out[tag] = _run(kern, pair, mask)
    assert torch.equal(out["plain"], out["balanced"])


@needs_h100
@pytest.mark.parametrize("outgoing", [False, True])
def test_d256_l192_port_accuracy(outgoing, monkeypatch):
    ref, g = _module(256, outgoing)
    kern = ref.set_backend("cuda").eval()
    L = 192
    pair = torch.randn(1, L, L, 256, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[:, L - 5 :] = False
    err = {}
    exact = ref.double().eval()
    with torch.no_grad():
        truth = exact._forward_pytorch(pair.double(), mask).double()
    ref.float()
    for tag, port in (("packaged", False), ("port", True)):
        monkeypatch.setattr(integration, "D256_ODD64_PORT", port)
        y = _run(kern, pair, mask).double()
        err[tag] = (y - truth).pow(2).mean().sqrt().item()
    # the port's error stays at the packaged route's (both are bf16 roundings of the same arithmetic)
    assert err["port"] <= 1.1 * err["packaged"]


@needs_h100
def test_d128_incoming_transposed_k1_is_bit_identical(monkeypatch):
    ref, g = _module(128, False)
    kern = ref.set_backend("cuda").eval()
    L = 832
    pair = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[:, L - 11 :] = False
    out = {}
    for tag, on in (("tn", {}), ("nt", {128: (L,)})):
        monkeypatch.setattr(h100_b200style, "INCOMING_TRANSPOSED_ON", on)
        out[tag] = _run(kern, pair, mask)
    assert torch.equal(out["tn"], out["nt"])


@needs_h100
def test_folded_weights_follow_the_parameters():
    ref, g = _module(256, False)
    kern = ref.set_backend("cuda").eval()
    L = 320
    pair = torch.randn(1, L, L, 256, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    first = _run(kern, pair, mask)
    assert torch.equal(first, _run(kern, pair, mask))
    with torch.no_grad():
        ref.ln_out.weight.mul_(1.5)  # in place: the version counter moves, the fold is made again
        ref.set_master_weights()
    second = _run(kern, pair, mask)
    assert not torch.equal(first, second)
    fresh, _ = _module(256, False)
    fresh.load_state_dict(ref.state_dict())
    fresh.set_master_weights()
    assert torch.equal(second, _run(fresh.set_backend("cuda").eval(), pair, mask))


def test_d512_any_length_is_refused_not_launched():
    """D512's K3 (k3reorder.cu) has no row-pad form: an L that is no multiple of 64 used to launch the row-pad K3 on it (illegal instruction)."""
    x = torch.empty((1, 200, 200, 512), dtype=torch.bfloat16, device="meta")
    assert not h100_b200style.rowpad_serves(x, 0)
    assert h100_b200style.rowpad_serves(torch.empty((1, 200, 200, 256), dtype=torch.bfloat16, device="meta"), 0)


@pytest.mark.parametrize("length,batch,expected", [(64, 1, True), (128, 1, False), (256, 1, True), (384, 1, True), (512, 1, True), (640, 1, True), (704, 1, True),
                                                   (192, 3, True), (128, 3, True), (768, 1, True)])
def test_d128_row_pad_route_table(length, batch, expected):
    """The measured D128 one-direction table (same-process ladder): the row-pad form where it is faster than the token-flat one."""
    m = TriangleMultiplication(128, outgoing=True, p_drop=0.0).cuda().float()
    pair = torch.empty((batch, length, length, 128), dtype=torch.bfloat16, device="cuda")
    assert integration._rowpad_small(m, pair, None, False) is expected
