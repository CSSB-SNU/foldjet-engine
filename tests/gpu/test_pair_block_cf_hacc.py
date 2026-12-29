"""The OPT-IN fp16-accumulated arms of colabfold-cuda's goutTrans3F16K in the PairformerBlock D boundary (``pair_block.cuda.HACC``, environment
``FOLDJET_ENGINE_CF_HACC``; ``kernels/pair_block/cuda/tail_transition_sm90_cf_hacc.cu``), H100, bf16, d_pair 128.

Claims tested: (1) HACC 0 is the default and launches main's fp32 kernel; (2) HACC 1 / 2 / 3 stay within the engine's fixed bf16 standard
(8e-3 of max|gold|) against fp64 on random inputs, a pair with outlier channels of 3000 and a mean, and an attention output with an outlier
channel; (3) HACC 2 / 3 set the non-finite flag where the out-projection's update leaves fp16's range (and main's fp32 form does not), and
leave it clear otherwise; (4) graph replay == eager; (5) HACC 1 below its length gate is main's kernel; (6) the B / C arms (``HACC_TG``,
``HACC_GG``, ``*_cf_hacc.cu``) are off by default, keep PairformerBlock eval within the standard (or 1.25x main's own error) against fp64 and
replay == eager."""

import pytest
import torch

from foldjet_engine.kernels.integrations import pair_block_h100_sm90 as pb
from foldjet_engine.kernels.integrations import triattn_h100_sm90 as ta
from foldjet_engine.kernels.pair_block import cuda as pbc
from foldjet_engine.measure import config as C
from foldjet_engine.modules.pairformer import PairformerBlock, PairformerConfig

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


@pytest.fixture(scope="module")
def weights():
    torch.manual_seed(0)
    m = PairformerBlock(PairformerConfig(model="af3", p_drop=0.25)).cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(0))
    m = C.cast(m, "master").eval()
    e, t = ta._params(m.tri_atten_ending), pb._transition_args(m.transition_pair)
    return {"lnw": e[0], "lnb": e[1], "wg": e[5], "wo": e[7], "g2": t[0], "b2": t[1], "wa": t[2], "wb": t[3], "ws": t[4]}


def _folds(P):
    return pbc.tail_transition_folds([P["wo"], P["wg"], P["lnw"], P["lnb"]], [P["g2"], P["b2"], P["wa"], P["wb"], P["ws"]])


def _gold(x, o, P):
    def ln(v, g, b):
        u = v.mean(-1, keepdim=True)
        return (v - u) / ((v - u).pow(2).mean(-1, keepdim=True) + 1e-5).sqrt() * g.double() + b.double()

    def lin(z, w):
        return z @ w.double().T

    B, L = x.shape[:2]
    xt = x.double().transpose(1, 2)
    y = xt + lin(torch.sigmoid(lin(ln(xt, P["lnw"], P["lnb"]), P["wg"])) * o.view(B, L, L, 128).double(), P["wo"])
    z = ln(y, P["g2"], P["b2"])
    a = lin(z, P["wa"])
    return (y + lin(a * torch.sigmoid(a) * lin(z, P["wb"]), P["ws"])).transpose(1, 2)


def _call(monkeypatch, hw, x, o, folds, gate=0):
    monkeypatch.setattr(pbc, "HACC", hw)
    monkeypatch.setattr(pbc, "HACC_MIN_LENGTH", gate)  # 0: HACC 1 at every length (its default gate is L >= 384)
    flag = pbc.hacc_overflow_flag(x.device)
    flag.zero_()
    with torch.no_grad():
        y = pbc.tail_transition_cf(x, o, folds, x.shape[1])
    return y, int(flag.item())


def _inputs(kind, b, length, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(b, length, length, 128, device="cuda", generator=g)
    o = torch.randn(b * length * length, 128, device="cuda", generator=g)
    if kind == "pair_outlier":
        x[..., 7] += 3000
        x[..., 3] -= 1500
        x += 2
    if kind == "o_outlier":
        o[:, 7] += 3000
    return x.bfloat16(), o.bfloat16()


def test_default_is_off():
    assert pbc.HACC == 0 or __import__("os").environ.get("FOLDJET_ENGINE_CF_HACC")


@pytest.mark.parametrize("kind", ["random", "pair_outlier", "o_outlier"])
@pytest.mark.parametrize("b,length", [(1, 128), (2, 192), (1, 256)])
def test_within_the_standard(monkeypatch, weights, kind, b, length):
    folds = _folds(weights)
    for seed in range(3):
        x, o = _inputs(kind, b, length, seed)
        gold = _gold(x, o, weights)
        y0, _ = _call(monkeypatch, 0, x, o, folds)
        assert torch.equal(y0, pbc.ext_tail_transition_cf().tail_transition(x, o, *folds, length, pbc.PDL))
        for hw in (1, 2, 3):
            y, flag = _call(monkeypatch, hw, x, o, folds)
            err = ((y.double() - gold).abs().max() / gold.abs().max()).item()
            assert err <= 8e-3 and flag == 0, (hw, seed, err, flag)


def test_overflow_flag(monkeypatch, weights):
    x, o = _inputs("random", 1, 128, 0)
    big = dict(weights, wo=weights["wo"] * 32768)  # the out-projection's update ~1e5: beyond fp16, inside bf16
    folds = _folds(big)
    y0, _ = _call(monkeypatch, 0, x, o, folds)
    assert torch.isfinite(y0).all()
    for hw in (2, 3):
        y, flag = _call(monkeypatch, hw, x, o, folds)
        assert flag == 1 and not torch.isfinite(y).all(), hw


@pytest.mark.parametrize("hw", [1, 3])
def test_graph_replay(monkeypatch, weights, hw):
    folds = _folds(weights)
    x, o = _inputs("random", 1, 192, 3)
    monkeypatch.setattr(pbc, "HACC", hw)
    monkeypatch.setattr(pbc, "HACC_MIN_LENGTH", 0)
    with torch.no_grad():
        eager = pbc.tail_transition_cf(x, o, folds, 192)
        for _ in range(2):
            pbc.tail_transition_cf(x, o, folds, 192)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = pbc.tail_transition_cf(x, o, folds, 192)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
        x2, o2 = _inputs("pair_outlier", 1, 192, 4)
        x.copy_(x2)
        o.copy_(o2)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, pbc.tail_transition_cf(x, o, folds, 192))


def test_hacc1_length_gate(monkeypatch, weights):
    """HACC 1 below its gate (default L >= 384, where it is slower) launches main's fp32 kernel."""
    folds = _folds(weights)
    x, o = _inputs("random", 1, 256, 5)
    y, _ = _call(monkeypatch, 1, x, o, folds, gate=384)
    assert torch.equal(y, pbc.ext_tail_transition_cf().tail_transition(x, o, *folds, 256, pbc.PDL))


# B / C boundaries (pbc.HACC_TG: toutGin90K, pbc.HACC_GG: goutgGin90K), PairformerBlock eval against fp64


@pytest.fixture(scope="module")
def block():
    torch.manual_seed(0)
    m = PairformerBlock(PairformerConfig(model="af3", p_drop=0.25)).cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(0))
    m = C.cast(m, "master").set_backend("cuda").eval()
    ref = PairformerBlock(m.config).cuda().double()
    ref.load_state_dict({k: v.double() for k, v in m.state_dict().items()})
    return m, ref.set_backend("pytorch").eval()


def test_tg_gg_default_off():
    env = __import__("os").environ
    assert (pbc.HACC_TG == 0 or env.get("FOLDJET_ENGINE_CF_HACC_TG")) and (pbc.HACC_GG == 0 or env.get("FOLDJET_ENGINE_CF_HACC_GG"))


@pytest.mark.parametrize("kind", ["random", "pair_outlier", "masked"])
@pytest.mark.parametrize("tg,gg", [(1, 0), (0, 1), (1, 1)])
def test_tg_gg_within_the_standard(monkeypatch, block, kind, tg, gg):
    from foldjet_engine.modules.primitives import key_mask

    m, ref = block
    length = 256  # B runs only where the multiplication takes its any-L route (L 256 here, not L 128)
    for seed in range(3):
        x, _ = _inputs("pair_outlier" if kind == "pair_outlier" else "random", 1, length, 10 + seed)
        k = None
        if kind == "masked":
            k = key_mask(1, length, device="cuda").clone()
            k[:, length - length // 7 :] = False
        with torch.no_grad():
            gold = ref(x.double(), k)
            monkeypatch.setattr(pbc, "HACC_TG", 0)
            monkeypatch.setattr(pbc, "HACC_GG", 0)
            y0 = m(x, k)
            monkeypatch.setattr(pbc, "HACC_TG", tg)
            monkeypatch.setattr(pbc, "HACC_GG", gg)
            y = m(x, k)
        e0 = ((y0.double() - gold).abs().max() / gold.abs().max()).item()
        e = ((y.double() - gold).abs().max() / gold.abs().max()).item()
        assert torch.isfinite(y).all() and e <= max(8e-3, 1.25 * e0), (seed, e, e0)


def test_tg_gg_graph_replay(monkeypatch, block):
    m, _ = block
    monkeypatch.setattr(pbc, "HACC_TG", 1)
    monkeypatch.setattr(pbc, "HACC_GG", 1)
    x, _ = _inputs("random", 1, 256, 20)
    with torch.no_grad():
        eager = m(x, None)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                m(x, None)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = m(x, None)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, eager)
