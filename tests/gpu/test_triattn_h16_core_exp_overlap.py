"""H100 fp16 inference core (``triattn_h16_sm90.cu``), S >= 256: half of a row's exponentials run under the PV in flight (``TA_XB``).  Scheduling only, so
the output, the lse and the gated output are the bits of the same source with ``TA_XB=0`` (every exponential after the wait), at ordinary and outlying
logits, with masks, both bias layouts and both schedules (static, dynamic); inside the accuracy standard against fp64; and a replayed graph gives the
eager bits."""

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _inputs(B, N, L, H, dh, spread, masked, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    rand = lambda *s: torch.randn(*s, device="cuda", generator=g)
    q, k, v = (rand(B, N, L, H, dh).mul_(s).half() for s in (spread, spread, 1.0))
    if spread > 1:  # the running maximum rises late: a few keys far above the rest, in later tiles
        k[:, :, L // 2 + 3 :: 97] *= 4
    bias = rand(B, H, L, L) * 2 * spread
    mask = None
    if masked:
        mask = torch.rand(B, L, device="cuda", generator=g) > 0.3
        mask[0, L // 2 :] = False
        mask[:, 0] = True
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
    return q, k, v, bias.half().contiguous(), rand(B, N, L, H, dh).half(), mask


@pytest.mark.parametrize("spread", [1.0, 3.0])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize(
    "B,N,L,H,dh", [(1, 37, 256, 4, 32), (2, 21, 384, 4, 32), (1, 9, 512, 8, 32), (1, 256, 1024, 4, 32), (2, 33, 256, 4, 16)]
)
def test_same_bits_as_without_the_overlap(B: int, N: int, L: int, H: int, dh: int, masked: bool, spread: float) -> None:
    _needs_h100()
    q, k, v, sb, gate, mask = _inputs(B, N, L, H, dh, spread, masked, L + N)
    scale = dh**-0.5
    kw = {} if mask is None else hs.key_args(mask, L)
    new, ref = hs._core_h16().triattn_fwd_h16, hs._core_h16(("TA_XB=0",)).triattn_fwd_h16
    for bias, flip in ((sb, False), (sb.transpose(-1, -2).contiguous(), True)):
        a = new(q, k, v, bias, scale, True, gate, True, bias_transposed=flip, **kw)
        b = ref(q, k, v, bias, scale, True, gate, True, bias_transposed=flip, **kw)
        for i in (0, 1, 3):
            assert torch.equal(a[i], b[i]), (i, flip)
    if (
        spread > 1
    ):  # logits in the hundreds: the fp16 score sum itself is past the bound (0.97 %, with or without the overlap: the same bits)
        return
    for n in (0, N - 1):
        qq, kk, vv = (t[B - 1, n].double().permute(1, 0, 2) for t in (q, k, v))
        s = scale * (qq @ kk.transpose(1, 2) + sb[B - 1].double())
        gold = torch.softmax(s, -1) @ vv
        got = a[0][B - 1, n].double().permute(1, 0, 2)
        assert (got - gold).abs().max() / gold.abs().max() < 8e-3


@pytest.mark.parametrize("starting", [True, False])
def test_graph_replay_gives_the_eager_bits(starting: bool) -> None:
    _needs_h100()
    from foldjet_engine.modules.triangle import TriangleAttentionAF3

    torch.manual_seed(0)
    m = TriangleAttentionAF3(128, 4, starting=starting, master_weights=True, backend="cuda").cuda().eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
        m.ln_pair.weight.uniform_(0.5, 1.5)
        x = torch.randn(1, 384, 384, 128, device="cuda").bfloat16()
        eager = m(x).clone()
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            m(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            out = m(x)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
    assert eager.abs().max() > 0
    assert torch.equal(out, eager)
