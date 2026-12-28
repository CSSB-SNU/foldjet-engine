"""H100 bf16: the pair passes of ``AttentionPairBias`` and of the token DiT on a side stream (``attention_pair_bias_b200._PairSide``).

The forward pair pass (its loads marked L2 evict_first, ``_once90``) and the pair backward (on a reduced persistent grid, ``_bwd_grid90`` /
``token_dit_train._pair_grid``) run beside the single track. Against the program order (every ``*_FORK`` switch 0), the same operands: every
output and gradient is bitwise equal, except the pair LayerNorm's and the bias projection's weight gradients, whose partial sums are
grouped by block: those are held to the float64 math of the pass. A CUDA-graph replay equals the eager call, also on new input values.
"""

from __future__ import annotations

import contextlib
import typing

import pytest
import torch

from foldjet_engine.kernels.conditioned_transition import cuda as token
from foldjet_engine.kernels.integrations import attention_pair_bias_b200 as native
from foldjet_engine.kernels.integrations import token_dit_train as train
from foldjet_engine.measure import config as C
from foldjet_engine.modules.attention import AttentionPairBias
from foldjet_engine.modules.token_dit import TokenDiTProtenix

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.h100,
    pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 (sm_90)"),
]

SWITCHES = [(native, "FORK_EVAL"), (native, "FORK_FWD"), (native, "FORK_BWD"), (native, "ONCE"), (train, "PAIR_FORK"), (token, "PAIR_FORK")]


@contextlib.contextmanager
def _program_order(on: bool):
    """Every stage on the caller's stream, plain loads, the pair backward on every SM."""
    old = [getattr(m, k) for m, k in SWITCHES]
    try:
        if on:
            for m, k in SWITCHES:
                setattr(m, k, 0)
        yield
    finally:
        for (m, k), v in zip(SWITCHES, old, strict=True):
            setattr(m, k, v)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _built(module: torch.nn.Module, training: bool) -> typing.Any:
    C.randomize(module, _gen(0))
    m: typing.Any = C.cast(module, "master")
    return m.train(training).set_backend("cuda")


def _inputs(m, samples: int, length: int, stream: str | None = None) -> dict:
    inp = m.make_inputs(length=length, samples=samples, depth=None, dtype=torch.bfloat16, device="cuda", generator=_gen(1), stream=stream)
    if stream is None:  # AttentionPairBias: another key mask per row
        inp["mask"] = torch.arange(length, device="cuda")[None] < (length - 3 - 5 * torch.arange(samples, device="cuda"))[:, None]
    return inp


def _step(m, inp: dict, w: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """The output, and with ``w`` the gradient of sum(y w) for every floating input and parameter."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if w is None:
            with torch.no_grad():
                return {"y": m(**inp)}
        leaves = {k: v.detach().requires_grad_() if v.is_floating_point() else v for k, v in inp.items()}
        y = m(**leaves)
    names = [k for k, v in leaves.items() if v.is_floating_point()] + [n for n, _ in m.named_parameters()]
    wrt = [v for v in leaves.values() if v.is_floating_point()] + list(m.parameters())
    grads = torch.autograd.grad((y.float() * w).sum(), wrt, allow_unused=True)
    return {"y": y.detach()} | {n: g for n, g in zip(names, grads, strict=True) if g is not None}


def _replayed(m, inp: dict, w: torch.Tensor | None, fresh: dict) -> dict[str, torch.Tensor]:
    """The step captured on ``inp``, replayed after its floating inputs were overwritten with ``fresh``."""
    inp = {k: v.contiguous().clone() for k, v in inp.items()}
    _step(m, inp, w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _step(m, inp, w)
    for k, v in inp.items():
        v.copy_(fresh[k])
    graph.replay()
    torch.cuda.synchronize()
    return {k: v.clone() for k, v in out.items()}


REGROUPED = ("ln_pair.weight", "to_bias.weight")


def _same(a: dict, b: dict, regrouped: bool = False) -> None:
    assert a.keys() == b.keys()
    for name in a:
        if regrouped and name.endswith(REGROUPED):  # fp32 partial sums in another grouping
            assert float((a[name].float() - b[name].float()).abs().max()) <= 2e-6 * float(b[name].abs().max()), name
        else:
            assert torch.equal(a[name], b[name]), name


@pytest.mark.parametrize(("samples", "length"), [(1, 128), (1, 200), (1, 512), (3, 256)])
@pytest.mark.parametrize(("d_pair", "heads"), [(128, 16), (128, 12), (256, 16), (384, 8), (448, 16)])
def test_inference(d_pair: int, heads: int, samples: int, length: int) -> None:
    m = _built(AttentionPairBias(d_single=384, d_pair=d_pair, n_head=heads).cuda().float(), False)
    inp = _inputs(m, samples, length)
    other = {k: v.flip(1) if v.is_floating_point() else v for k, v in inp.items()}
    with _program_order(True):
        want, want_other = _step(m, inp, None), _step(m, other, None)
    _same(_step(m, inp, None), want)
    _same(_replayed(m, inp, None, other), want_other)


@pytest.mark.parametrize("length", [128, 384, 768])
@pytest.mark.parametrize(("d_pair", "heads"), [(128, 16), (256, 16), (384, 16), (448, 16)])
def test_training(d_pair: int, heads: int, length: int) -> None:
    m = _built(AttentionPairBias(d_single=384, d_pair=d_pair, n_head=heads).cuda().float(), True)
    inp = _inputs(m, 1, length)
    other = {k: v.flip(1) if v.is_floating_point() else v for k, v in inp.items()}
    w = torch.randn(inp["single"].shape, device="cuda", generator=_gen(3))
    with _program_order(True):
        want = _step(m, inp, w)
    _same(_step(m, inp, w), want, regrouped=True)
    eager = _step(m, other, w)
    _same(_replayed(m, inp, w, other), eager)


@pytest.mark.parametrize("length", [128, 512])
@pytest.mark.parametrize("d_pair", [128, 256])
def test_token_dit(d_pair: int, length: int) -> None:
    """One-sample training, and inference in a capture that does not hoist the bias."""
    block = TokenDiTProtenix(d_single=768, d_cond=384, d_pair=d_pair, n_head=16, n=2).cuda().float()
    m = _built(block, True)
    inp = _inputs(m, 1, length, "token_single")
    other = {k: v.flip(-2) if v.is_floating_point() else v for k, v in inp.items()}
    w = torch.randn(inp["single"].shape, device="cuda", generator=_gen(3))
    with _program_order(True):
        want = _step(m, inp, w)
    _same(_step(m, inp, w), want, regrouped=True)
    eager = _step(m, other, w)
    _same(_replayed(m, inp, w, other), eager)
    m.eval()
    inp = _inputs(m, 5, length, "token_single")
    other = {k: v.flip(-2) if v.is_floating_point() else v for k, v in inp.items()}
    with _program_order(True):
        want = _step(m, other, None)
    _same(_replayed(m, inp, None, other), want)


@pytest.mark.parametrize("length", [128, 512])
@pytest.mark.parametrize("d_pair", [128, 256, 512])
def test_pair_backward_grid_fp64(d_pair: int, length: int) -> None:
    """The pair backward on a reduced grid: dpair bitwise that of the full grid, dWf no further from the float64 sum than the full
    grid's (both: the bf16 LN(pair) operand of the tensor cores)."""
    from foldjet_engine.kernels.augmented_attention.cuda import apb

    heads, eps = 16, 1e-5
    z = (torch.randn(length * length, d_pair, device="cuda", generator=_gen(4)) * 1.3 + 0.7).to(torch.bfloat16)
    wf = (torch.randn(heads, d_pair, device="cuda", generator=_gen(5)) * 0.1).to(torch.bfloat16)
    db = torch.randn(heads, length, length, device="cuda", generator=_gen(6)) * 1e-2
    saved = None
    if d_pair != apb.DP:
        _, st, bu = typing.cast(tuple, apb.pair_bias(z, wf, None, length, eps, -1e30, saved=True))
        saved = (st, bu)
    o = 2 * 384 + apb.width(heads, 384)
    blocks = apb.ext().pair_bwd_blocks(z, heads, length)

    def run(grid: int):
        acc = torch.zeros(min(blocks, grid) if grid else blocks, apb.acc_n(heads, 384, d_pair), device="cuda")
        dz = apb.pair_bias_bwd(z, db, wf, length, eps, acc=acc, d=384, saved=saved, grid=grid)[0]
        return dz, acc[:, o : o + heads * d_pair].sum(0).view(heads, d_pair)

    x = z.double()
    x = (x - x.mean(-1, keepdim=True)) * (x.var(-1, unbiased=False, keepdim=True) + eps).rsqrt()
    gold = db.double().view(heads, -1) @ x
    dz, dwf = run(0)
    err = float((dwf.double() - gold).abs().max() / gold.abs().max())
    for grid in (66, 108, 116):
        dz_g, dwf_g = run(grid)
        err_g = float((dwf_g.double() - gold).abs().max() / gold.abs().max())
        print(f"d_pair {d_pair} L {length} grid {grid}: dWf error vs fp64 {err_g:.2e} (full grid {err:.2e})")
        assert torch.equal(dz_g, dz)
        assert err_g <= max(1.25 * err, 2e-6)
