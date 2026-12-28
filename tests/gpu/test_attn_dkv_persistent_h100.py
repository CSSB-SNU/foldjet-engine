"""The token DiT dK / dV pass (``attn_dkv.cu``, H100) on persistent CTAs with overlapped products.

One CTA per SM walks the (sample, key tile, head) jobs, the producer's ring runs on across them, a block's dV / dK products run under the next
block's seeding, and dK / dV leave through a staging tile and TMA. The math and the order of every accumulation are those of one CTA a job:
the outputs are bit-identical to the ``PERSIST=0`` build (grid = jobs), whatever the job count is against the SM count, and repeat bit for
bit eagerly and in a CUDA graph.

Every build the package ships is checked against the same statements in fp64 (P and dS are rounded to bf16 before their products: relative
rms about 1.7e-3). That is not a formality: the overlapped loop is close to the register limit, and with 64-wide heads ptxas placed P / dS on
the live K / V registers without a warning; those builds read K and V from shared memory (``KVSS``).
"""

from __future__ import annotations

import math

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90a) only"),
]

LOG2E = 1.4426950408889634
LAYOUTS = [(16, 48), (16, 64), (12, 64), (24, 32)]
EMPTY = "TOKEN_EMPTY_UNIFORM=1"


def _case(A: int, L: int, masked: bool, heads: int = 16, d: int = 48, scale: float | None = None):
    """Operands of the pass and its fp64 result (dK, dV, dbias of every sample transposed to [A, H, key, query]).

    ``scale`` None: log2 units (q carries log2(e) / sqrt(d), the bias log2(e)); else natural units, scores = scale q k + bias."""
    g = torch.Generator(device="cuda").manual_seed(11)
    w = heads * d

    def r(*s, sc=1.0):
        return (torch.randn(*s, device="cuda", generator=g) * sc).to(torch.bfloat16)

    qs = r(A * L, w, sc=LOG2E / d**0.5 if scale is None else 1.0)
    k, v, dob, bias = r(A * L, w), r(A * L, w), r(A * L, w, sc=0.1), r(heads, L, L, sc=0.5)
    km = None
    if masked:
        km = torch.zeros(A, L, device="cuda")
        km[:, -L // 4 :] = -1e30

    def split(t):
        return t.double().view(A, L, heads, d).transpose(1, 2)

    q6, k6, v6, do6 = map(split, (qs, k, v, dob))
    unit = 1.0 / LOG2E if scale is None else 1.0  # natural units per score unit
    qk = unit if scale is None else scale  # d(natural score) / d(q k)
    s = qk * (q6 @ k6.transpose(-1, -2)) + unit * bias.double()
    if masked:
        s = s + km.double()[:, None, None]
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - lse[..., None])
    dd = (do6 * (p @ v6)).sum(-1)
    ds = p * (do6 @ v6.transpose(-1, -2) - dd[..., None])

    def join(t):
        return t.transpose(1, 2).reshape(A * L, w)

    gold = (join(qk * (ds.transpose(-1, -2) @ q6)), join(p.transpose(-1, -2) @ do6), ds.transpose(-1, -2))
    return (qs, k, v, dob, bias, km, (lse / math.log(2.0)).float(), dd.float()), gold


def _launch(defs: tuple[str, ...], ops, A: int, L: int):
    from foldjet_engine.kernels.augmented_attention.cuda import _ext

    qs, heads = ops[0], ops[4].shape[0]
    per_sample = "DB_PER_SAMPLE=1" in defs
    dk, dv = (torch.full(qs.shape, float("nan"), device="cuda") for _ in range(2))
    db = torch.zeros((A, heads, L, L) if per_sample else (heads, L, L), device="cuda")
    ext = _ext("attn_dkv", defs)

    def run():
        ext.attn_dkv(*ops, dk, dv, db)

    return run, ((dk, dv, db) if per_sample else (dk, dv))


def _check_gold(out, gold):
    for name, a, g in zip(("dK", "dV", "dbias"), out, gold, strict=False):
        rel = float(((a.double() - g) ** 2).mean().sqrt() / (g**2).mean().sqrt())
        assert rel < 2.5e-3, (name, rel)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("empty", [(), (EMPTY,)])
@pytest.mark.parametrize("dbias", ["DBIAS=0", "DB_PER_SAMPLE=1"])
@pytest.mark.parametrize("heads,d", LAYOUTS)
def test_every_token_dit_build_against_fp64(heads: int, d: int, dbias: str, empty: tuple[str, ...], masked: bool):
    from foldjet_engine.kernels.augmented_attention.cuda import fwd_defs

    for L, A in ((128, 1), (256, 5), (512, 5)):  # fewer jobs than SMs, more, and the length-gated grid of the dbias builds
        ops, gold = _case(A, L, masked, heads, d)
        run, out = _launch((dbias, *fwd_defs(heads, d), *empty), ops, A, L)
        run()
        _check_gold(out, gold)


@pytest.mark.parametrize("heads,d", [(8, 384), (12, 384), (16, 384), (24, 384), (16, 512)])
def test_every_attention_pair_bias_build_against_fp64(heads: int, d: int):
    from foldjet_engine.kernels.augmented_attention.cuda import _apb_training_defs
    from foldjet_engine.kernels.augmented_attention.cuda.apb import GEOMETRY

    real, padded = GEOMETRY[(heads, d)]
    for L in (64, 192, 768):  # odd multiples of 64, and more jobs than SMs
        ops, gold = _case(1, L, False, heads, padded, scale=real**-0.5)
        run, out = _launch((*_apb_training_defs(heads, d), "DBIAS=0", "APB_KS=1"), ops, 1, L)
        run()
        _check_gold(out, gold)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("L,A", [(128, 1), (128, 6), (384, 3), (512, 5)])  # 16 (fewer than the SMs), 96, 144 and 320 jobs
def test_bits_of_one_cta_a_job(L: int, A: int, masked: bool):
    ops, _ = _case(A, L, masked)
    outs = []
    for extra in ((), ("PERSIST=0",)):
        run, out = _launch(("DBIAS=0", *extra), ops, A, L)
        run()
        outs.append(out)
    for a, b in zip(*outs, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("heads,d", [(16, 48), (16, 64)])
def test_repeats_and_graph_replay(heads: int, d: int):
    from foldjet_engine.kernels.augmented_attention.cuda import fwd_defs

    A, L = 12, 512
    ops, _ = _case(A, L, True, heads, d)
    run, out = _launch(("DBIAS=0", *fwd_defs(heads, d)), ops, A, L)
    run()
    ref = [t.clone() for t in out]
    for _ in range(50):  # the ring hands a stage back per warp, without a barrier across the warpgroups
        run()
        assert all(torch.equal(a, b) for a, b in zip(ref, out, strict=True))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(20):
        for t in out:
            t.fill_(float("nan"))
        graph.replay()
        assert all(torch.equal(a, b) for a, b in zip(ref, out, strict=True))
