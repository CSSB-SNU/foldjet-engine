"""The OPT-IN fp16-accumulated arms of colabfold-cuda's goutTrans3F16K in the PairformerBlock D boundary (``pair_block.cuda.HACC``, environment
``FOLDJET_ENGINE_CF_HACC``; ``kernels/pair_block/cuda/tail_transition_sm90_cf_hacc.cu``), H100, bf16, d_pair 128.

Claims tested: (1) HACC 0 is the default and launches main's fp32 kernel; (2) HACC 1 / 2 / 3 stay within the engine's fixed bf16 standard
(8e-3 of max|gold|) against fp64 on random inputs, a pair with outlier channels of 3000 and a mean, and an attention output with an outlier
channel; (3) HACC 2 / 3 set the non-finite flag where the out-projection's update leaves fp16's range (and main's fp32 form does not), and
leave it clear otherwise; (4) graph replay == eager."""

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


def _call(monkeypatch, hw, x, o, folds):
    monkeypatch.setattr(pbc, "HACC", hw)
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
