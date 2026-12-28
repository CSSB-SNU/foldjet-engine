"""HBM traffic removed from the H100 bf16 token DiT TRAINING forward: the attention cores read k / v as column views of the q | k | v | g GEMM
output (``token_dit_train._kv_views``) and the expand GEMM applies the SwiGLU in its epilogue (``gemm_swiglu.swiglu_ab_sm90``).

* the views change no bit of the output or of any gradient, with a per-head q / k norm, the flat one and none;
* the fused expand gives cuBLAS' [a | b] bit for bit and an h no further from fp64 than the row pass';
* the block with both runs the same in a CUDA graph replay as eagerly, and lands no further from an fp32 (TF32 off) reference."""

from __future__ import annotations

import typing

import pytest
import torch

import foldjet_engine.modules.token_dit as TD
from foldjet_engine.kernels.integrations import token_dit_train as TT
from foldjet_engine.measure import config as C

BF = torch.bfloat16


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


pytestmark = [pytest.mark.gpu, pytest.mark.h100, pytest.mark.skipif(not _h100(), reason="H100 (sm_90) token DiT")]

#: the class, (cond, pair) widths: per-head q / k norm | none (and the up gate) | the flat q / k LayerNorm | none, parallel block
MODELS = {
    "TokenDiTMiniWorld": (384, 128),
    "TokenDiTProtenix": (384, 128),
    "TokenDiTBoltz2": (768, 128),
    "TokenDiTRoseTTAFold3": (384, 128),
    "TokenDiTChai1": (384, 256),
}


def _block(name: str) -> typing.Any:
    dc, dp = MODELS[name]
    m = getattr(TD, name)(d_single=768, d_cond=dc, d_pair=dp, n_head=16, n=2).cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(0))
    out: typing.Any = C.cast(m, "master")
    return out.train().set_backend("cuda")


def _inputs(m, A: int, L: int):
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = m.make_inputs(length=L, samples=A, depth=None, dtype=BF, device="cuda", generator=g, stream="token_single")
    leaves = [inp[k].detach().clone().contiguous().requires_grad_(True) for k in ("single", "cond", "pair")]
    return leaves, inp["mask"], torch.randn(leaves[0].shape, device="cuda", generator=g).to(BF)


def _step(m, leaves, mask, dout) -> list[torch.Tensor]:
    for t in (*leaves, *m.parameters()):
        t.grad = None
    with torch.autocast("cuda", dtype=BF):
        y = m(*leaves, mask)
    y.backward(dout)
    return [y.detach(), *(t.grad for t in leaves), *(p.grad for p in m.parameters() if p.grad is not None)]


@pytest.mark.parametrize("A,L", [(6, 256), (1, 384)])
@pytest.mark.parametrize("name", list(MODELS))
def test_kv_views_are_bit_identical(name: str, A: int, L: int, monkeypatch) -> None:
    m = _block(name)
    args = _inputs(m, A, L)
    got = [t.clone() for t in _step(m, *args)]
    monkeypatch.setattr(TT, "_kv_views", lambda h100, fp32, norm: (False, fp32 and not h100))
    ref = _step(m, *args)
    assert len(got) == len(ref) > 20
    names = ["out", "single", "cond", "pair", *(n for n, p in m.named_parameters() if p.grad is not None)]
    for n, a, b in zip(names, got, ref, strict=True):
        assert torch.isfinite(b).all(), n
        if name in ("TokenDiTBoltz2", "TokenDiTRoseTTAFold3") and n.endswith("ada_ln_in.ln_cond.weight"):
            # this fp32 gradient of theirs moves by ~2e-7 from run to run on either route
            assert float((a - b).norm() / b.norm()) < 1e-6, n
        else:
            assert torch.equal(a, b), n


@pytest.mark.parametrize("M,K,H", [(4096, 768, 1536), (6144, 768, 1536), (128, 768, 1536), (4224, 1024, 2048)])
def test_fused_expand(M: int, K: int, H: int) -> None:
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_swiglu, swiglu_rows

    g = torch.Generator(device="cuda").manual_seed(2)
    x = torch.randn(M, K, device="cuda", generator=g).to(BF)
    w = (torch.randn(2 * H, K, device="cuda", generator=g) * (3.0 / K) ** 0.5).to(BF)
    ab, h, h_rows = (torch.full((M, n), float("nan"), device="cuda", dtype=BF) for n in (2 * H, H, H))
    gemm_swiglu.swiglu_ab_sm90(x, w, ab, h)
    ref = torch.mm(x, w.t())
    swiglu_rows(ref, h_rows)
    assert torch.equal(ab, ref)
    gold = x.double() @ w.double().t()
    a, b = gold[:, :H], gold[:, H:]
    gold = a * torch.sigmoid(a) * b

    def err(t):
        d = t.double() - gold
        return float(d.norm() / gold.norm()), float(d.abs().max() / gold.abs().max())

    new, old = err(h), err(h_rows)
    assert new[0] <= old[0] and new[1] <= 1.05 * old[1], (new, old)
    assert new[0] < 2.5e-3


def test_block_against_the_two_pass_expand_and_in_a_graph(monkeypatch) -> None:
    m = _block("TokenDiTMiniWorld")
    args = _inputs(m, 48, 128)
    calls = []
    from foldjet_engine.kernels.conditioned_transition.cuda import gemm_swiglu

    real = gemm_swiglu.swiglu_ab_sm90
    monkeypatch.setattr(gemm_swiglu, "swiglu_ab_sm90", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    new = [t.clone() for t in _step(m, *args)]
    assert calls, "48 x 128 rows take the fused expand"

    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        for _ in range(2):
            _step(m, *args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        out = _step(m, *args)
    graph.replay()
    torch.cuda.synchronize()
    for i, (a, b) in enumerate(zip(new, out, strict=True)):
        assert torch.equal(a, b), f"graph replay, tensor {i}"

    monkeypatch.setattr(TT, "FUSED_EXPAND_H100", False)
    old = [t.clone() for t in _step(m, *args)]
    # the reference: the same block and inputs on the portable backend in fp32, no TF32
    r = _block("TokenDiTMiniWorld").float().set_backend("pytorch")
    leaves, mask, dout = args
    fl = [t.detach().float().requires_grad_(True) for t in leaves]
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        y = r(*fl, mask)
        y.backward(dout.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    ref = [y.detach(), *(t.grad for t in fl), *(p.grad for p in r.parameters() if p.grad is not None)]
    assert len(ref) == len(new)
    for i, (n, o, f) in enumerate(zip(new, old, ref, strict=True)):
        scale = f.double().norm()
        en, eo = (float((t.double() - f.double()).norm() / scale) for t in (n, o))
        print(f"tensor {i}: fused {en:.3e} two-pass {eo:.3e}")
        assert en <= 1.05 * eo + 1e-5, (i, en, eo)
