"""H100 TriMul inference (bf16), D128, one direction: the self-paced K1 / K3 (``h100_b200style_self``) against the kernels they replace.

* y is BIT-IDENTICAL to the direct K1 + static K3's (any L, key masks, B > 1, both directions), PDL launches on or off;
* the error against an fp64 reference is the reference rounding's order (rms below 1 % of y's own rms);
* a CUDA graph replay equals the eager call, also after the K1 weights change in place (they are read before the kernel's PDL wait).
"""

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as BS
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style_self as SELF
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

D = 128


def _case(length: int, outgoing: bool, batch: int = 1):
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    torch.manual_seed(0)
    m = TriangleMultiplication(D, outgoing=outgoing, master_weights=True, backend="cuda").cuda().eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1:
                p.normal_(0, D**-0.5)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(batch, length, length, D, device="cuda", generator=g).bfloat16()
    mask = torch.rand(batch, length, device="cuda", generator=g) > 0.1
    return m, x, mask


@pytest.fixture
def launches(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The self-paced launches of the test: an output equal to the old kernels' proves nothing if the route never ran the new ones."""
    seen: list[str] = []
    for name in ("front", "output"):
        fn = getattr(SELF, name)
        monkeypatch.setattr(SELF, name, lambda *a, _fn=fn, _name=name, **k: (seen.append(_name), _fn(*a, **k))[1])
    return seen


@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize(("batch", "length"), [(1, 64), (1, 192), (1, 256), (1, 512), (1, 776), (1, 1000), (2, 144), (5, 192)])
def test_bit_identical_to_the_direct_k1_and_static_k3(
    batch: int, length: int, outgoing: bool, launches: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    m, x, mask = _case(length, outgoing, batch)
    with torch.no_grad():
        new = m(x, None), m(x, mask)
        assert launches == ["front", "output"] * 2
        monkeypatch.setattr(SELF, "PDL", not SELF.PDL)
        other = m(x, None), m(x, mask)
        monkeypatch.setattr(BS, "SELF_K1", False)
        monkeypatch.setattr(BS, "SELF_K3", False)
        old = m(x, None), m(x, mask)
    assert len(launches) == 8
    for a, b, c in zip(new, other, old, strict=True):
        assert torch.equal(a, c) and torch.equal(b, c)


@pytest.mark.parametrize(("batch", "length", "outgoing"), [(5, 256, True), (1, 832, False)])
def test_cells_without_a_gain_keep_the_old_kernels(batch: int, length: int, outgoing: bool, launches: list[str]) -> None:
    m, x, mask = _case(length, outgoing, batch)
    with torch.no_grad():
        m(x, mask)
    assert not launches


@pytest.mark.parametrize("outgoing", [True, False])
def test_fp64_error(outgoing: bool, launches: list[str]) -> None:
    m, x, mask = _case(192, outgoing)
    ref = TriangleMultiplication(D, outgoing=outgoing, master_weights=True, backend="pytorch").cuda().eval()
    ref.load_state_dict(m.state_dict())
    ref = ref.double()
    with torch.no_grad():
        for p, q in zip(m.parameters(), ref.parameters(), strict=True):
            q.copy_(p.bfloat16() if p.dim() > 1 else p)  # the weights the kernels multiply with
        want, got = ref(x.double(), mask), m(x, mask).double()
    assert launches == ["front", "output"] and want.dtype == torch.float64
    assert (got - want).square().mean().sqrt() < 0.01 * want.square().mean().sqrt()


@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("length", [192, 512])
def test_graph_replay_and_live_weights(length: int, outgoing: bool, launches: list[str]) -> None:
    m, x, mask = _case(length, outgoing)
    with torch.no_grad():
        graph = (
            torch.cuda.CUDAGraph()
        )  # captured before any eager call: a capture after one is served its cast weights (capture_reads_eager)
        with torch.cuda.graph(graph):
            y = m(x, mask)
        eager = m(x, mask)
        for _ in range(3):
            y.zero_()
            graph.replay()
            assert torch.equal(y, eager)
        for p in m.parameters():  # no synchronisation between the writes and the kernels
            p.mul_(1.25)
        graph.replay()
        replayed, changed = y.clone(), m(x, mask)
        BS.SELF_K1 = BS.SELF_K3 = False
        try:
            old = m(x, mask)
        finally:
            BS.SELF_K1 = BS.SELF_K3 = True
    assert not torch.equal(old, eager)
    assert torch.equal(changed, old) and torch.equal(replayed, old)


@pytest.fixture
def transposed(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """The ``transposed`` argument of every self-paced K1 launch of the test."""
    seen: list[bool] = []
    fn = SELF.front
    monkeypatch.setattr(SELF, "front", lambda *a, **k: (seen.append(k["transposed"]), fn(*a, **k))[1])
    return seen


@pytest.mark.parametrize("length", [320, 776, 1000, 1152, 1216, 1408, 1472])
def test_transposed_incoming_is_bit_identical(length: int, transposed: list[bool], monkeypatch: pytest.MonkeyPatch) -> None:
    """Incoming through planes in the outgoing layout: y equals the incoming layout's; 776 and 1000 are forced (padded planes)."""
    m, x, mask = _case(length, False)
    if length in (776, 1000):
        monkeypatch.setattr(BS, "INCOMING_TRANSPOSED_SELF", {128: (length,)})
    with torch.no_grad():
        new = m(x, None), m(x, mask)
        monkeypatch.setattr(BS, "INCOMING_TRANSPOSED_SELF", {})
        old = m(x, None), m(x, mask)
    assert transposed == [True, True, False, False]
    for a, b in zip(new, old, strict=True):
        assert torch.equal(a, b)


def test_transposed_form_serves_the_incoming_direction_only(transposed: list[bool]) -> None:
    for outgoing in (True, False):
        m, x, mask = _case(320, outgoing)
        with torch.no_grad():
            m(x, mask)
    assert transposed == [False, True]


def test_transposed_incoming_fp64_error(transposed: list[bool]) -> None:
    m, x, mask = _case(320, False)
    ref = TriangleMultiplication(D, outgoing=False, master_weights=True, backend="pytorch").cuda().eval().double()
    with torch.no_grad():
        for p, q in zip(m.parameters(), ref.parameters(), strict=True):
            q.copy_(p.bfloat16() if p.dim() > 1 else p)
        want, got = ref(x.double(), mask), m(x, mask).double()
    assert transposed == [True]
    rms = want.square().mean().sqrt()
    assert (got - want).square().mean().sqrt() < 0.01 * rms and (got - want).abs().max() < 0.2 * rms


def test_transposed_incoming_graph_replay_after_an_input_change(transposed: list[bool]) -> None:
    m, x, mask = _case(320, False)
    with torch.no_grad():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = m(x, mask)
        for scale in (1.0, -0.5):
            x.mul_(scale)
            graph.replay()
            replayed = y.clone()
            assert torch.equal(replayed, m(x, mask))
    assert all(transposed)
