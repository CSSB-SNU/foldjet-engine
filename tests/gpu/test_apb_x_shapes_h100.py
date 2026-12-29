"""H100 / A100 AttentionPairBias at the layouts of ``apb.X_CASES`` (H100: ``apb_rows_x_sm90.cu``; A100: its composed path): Mol-1's
d_single 384) and OpenDDE-v2's structural refiner (8 heads x 64 at d_single 512, d_pair 512, extra_pair_bias), plus OpenDDE-v2's
16 x 32 at d_single 512 with d_pair 512 (served by the shared kernels).

Against the float64 PyTorch gold (``module.double()``, inputs cast up): the ``cuda`` output is within the accuracy measurer's GREEN bound
``max(err_pytorch, fixed)`` for master and within the family's float32 level (not RED, <= 3e-4) for float32 (``fixed`` 8e-3 master,
1e-5 float32; TF32 products allowed in float32, as the measurer runs), at L a multiple of 128 and ragged (200; 224 = 7 x 32 also takes
the fp32 ragged-pair path), B = 1, 2, 3; a batched call equals its one-row calls bitwise; training: every
gradient against the float64 gold (not RED).
"""

from __future__ import annotations

import copy
import typing

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules.attention import EXTRA_BIAS_STREAM, AttentionPairBias

pytestmark = [pytest.mark.gpu]

FIXED = {"master": 8e-3, "float32": 1e-5}
# (d_single, d_pair, heads, extra_pair_bias)
LAYOUTS = [(384, 448, 16, False), (384, 320, 16, False), (512, 512, 8, True), (512, 512, 16, False)]


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() in ((9, 0), (8, 0))  # H100; A100 (its composed path)


def _built(d_single: int, d_pair: int, heads: int, dtype: str) -> typing.Any:
    m = AttentionPairBias(d_single=d_single, d_pair=d_pair, n_head=heads).cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(0))
    built: typing.Any = C.cast(m, dtype)
    return built.eval()


def _inputs(m, samples: int, length: int, dtype: str, extra: bool):
    act = torch.float32 if dtype == "float32" else torch.bfloat16
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = m.make_inputs(
        length=length, samples=samples, depth=None, dtype=act, device="cuda", generator=g, stream=EXTRA_BIAS_STREAM if extra else None
    )
    inp["mask"] = torch.arange(length, device="cuda")[None] < (length - 3 - 5 * torch.arange(samples, device="cuda"))[:, None]
    return inp


def _autocast(dtype: str):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == "master")


@pytest.fixture(autouse=True)
def _tf32():
    """TF32 products allowed in float32, as the accuracy measurer runs every backend (the gold is float64)."""
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def _err(x: torch.Tensor, gold: torch.Tensor) -> float:
    return float((x.double() - gold).abs().max() / gold.abs().max())


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) or A100 (sm_80)")
@pytest.mark.parametrize("dtype", ["master", "float32"])
@pytest.mark.parametrize(("samples", "length"), [(1, 256), (3, 128), (1, 200), (2, 224)])
@pytest.mark.parametrize(("d_single", "d_pair", "heads", "extra"), LAYOUTS)
def test_x_inference_vs_fp64(d_single: int, d_pair: int, heads: int, extra: bool, samples: int, length: int, dtype: str) -> None:
    m = _built(d_single, d_pair, heads, dtype)
    inp = _inputs(m, samples, length, dtype, extra)
    with torch.no_grad():
        gold_m = copy.deepcopy(m).double().set_backend("pytorch")
        gold = gold_m(**{k: (v.double() if v.is_floating_point() else v) for k, v in inp.items()})
        with _autocast(dtype):
            ref = copy.deepcopy(m).set_backend("pytorch")(**inp)
            kern = copy.deepcopy(m).set_backend("cuda")
            assert kern.unsupported(**inp) is None
            y = kern(**inp)
    err_pt, err = _err(ref, gold), _err(y, gold)
    tol = max(err_pt, FIXED[dtype])
    # master: GREEN. float32: the TF32 core rounds q, k, v and P to TF32 where the reference keeps the attention in fp32 SDPA, so the
    # family's fp32 cases sit at 1.2-2.5x the reference (YELLOW in every H100 float32 token of the shared shapes, e.g. 16 x 24 at d_pair
    # 128 / 256 / 384): here not RED (<= 5 tol) and no worse than those neighbours (<= 3e-4)
    bound = tol if dtype == "master" else min(5 * tol, 3e-4)
    assert err <= bound, f"cuda {err:.3e} > bound {bound:.3e} (pytorch {err_pt:.3e})"


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) or A100 (sm_80)")
@pytest.mark.parametrize("dtype", ["master", "float32"])
@pytest.mark.parametrize(("d_single", "d_pair", "heads", "extra"), LAYOUTS)
def test_x_batched_equals_rows(d_single: int, d_pair: int, heads: int, extra: bool, dtype: str) -> None:
    m = _built(d_single, d_pair, heads, dtype).set_backend("cuda")
    inp = _inputs(m, 3, 128, dtype, extra)
    with torch.no_grad(), _autocast(dtype):
        y = m(**inp)
        rows = [m(**{k: v[b : b + 1] for k, v in inp.items()}) for b in range(3)]
    torch.testing.assert_close(y, torch.cat(rows), rtol=0, atol=0)


def _train_grads(m, inp, dtype: str, w: torch.Tensor, double: bool = False):
    """(y, {name: grad}) of sum(y * w) with every floating input and every parameter a leaf (as the accuracy measurer runs train)."""
    m.zero_grad(set_to_none=True)
    cast = lambda v: v.double() if double and v.is_floating_point() else v
    leaves = {k: cast(v).detach().clone().requires_grad_(v.is_floating_point()) for k, v in inp.items()}
    with _autocast("float32" if double else dtype):
        y = m(**leaves)
        (y.double() * w.double()).sum().backward()
    grads = {f"d_{k}": v.grad for k, v in leaves.items() if v.is_floating_point()}
    grads.update({n: p.grad for n, p in m.named_parameters()})
    return y.detach(), grads


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) or A100 (sm_80)")
@pytest.mark.parametrize("dtype", ["master", "float32"])
@pytest.mark.parametrize(("samples", "length"), [(1, 128), (2, 256)])
@pytest.mark.parametrize(("d_single", "d_pair", "heads", "extra"), LAYOUTS)
def test_x_training_vs_fp64(d_single: int, d_pair: int, heads: int, extra: bool, samples: int, length: int, dtype: str) -> None:
    """Training (forward + backward) at the X layouts: the output and every gradient (single, pair, extra_pair_bias for the refiner, the
    ten parameters) against the float64 gold, at the measurer's light rule: not RED (<= 5 max(err_pytorch, fixed)) -- the family's
    existing training tokens sit GREEN / YELLOW in the same way."""
    base = _built(d_single, d_pair, heads, dtype).train()
    inp = _inputs(base, samples, length, dtype, extra)
    if extra:
        inp["extra_pair_bias"] = inp["extra_pair_bias"].contiguous()  # the measurer copies inputs densely (a leaf of its own)
    w = torch.randn(inp["single"].shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3))
    kern = copy.deepcopy(base).set_backend("cuda")
    with _autocast(dtype):
        assert kern.unsupported(**inp) is None
    y, gk = _train_grads(kern, inp, dtype, w)
    yr, gr = _train_grads(copy.deepcopy(base).set_backend("pytorch"), inp, dtype, w)
    yg, gg = _train_grads(copy.deepcopy(base).double().set_backend("pytorch"), inp, dtype, w, double=True)
    worst = []
    for name, gold in [("out", yg), *gg.items()]:
        k, r = (y, yr) if name == "out" else (gk[name], gr[name])
        e_k, e_r = _err(k, gold), _err(r, gold)
        tol = max(e_r, FIXED[dtype])
        worst.append((e_k / tol, name, e_k, e_r))
    worst.sort(reverse=True)
    assert worst[0][0] <= 5, f"RED: {worst[:3]}"


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 only")
@pytest.mark.parametrize(("heads", "dp"), [(16, 448), (16, 320), (8, 512)])
@pytest.mark.parametrize(("length", "lo"), [(256, 0), (224, 256), (1024, 0)])
def test_x32_inference_pair_pass_equals_shared_kernel(heads: int, dp: int, length: int, lo: int) -> None:
    """The inference-only fp32 pair pass (``ext_x32i``: apb_pair32x_inf_sm90.cu) writes ``ext_x``'s ``pair_bias32_fwd_x`` result (the same
    kernel body without the optional ST / TP outputs the inference path never passes): the same masked keys, values within fp32 rounding of
    each other (the compiler contracts the layer-norm products differently in the two kernels: <= 1e-6 absolute on O(1) biases, six orders
    below the TF32 core's own error)."""
    from foldjet_engine.kernels.augmented_attention.cuda import apb

    g = torch.Generator(device="cuda").manual_seed(3)
    z = torch.randn(length * length, dp, generator=g, device="cuda")
    wf = torch.randn(heads, dp, generator=g, device="cuda") * 0.05
    mask = torch.arange(length, device="cuda") < length - 7
    lq = lo or length
    outs = []
    for ext in (apb.ext_x(), apb.ext_x32i()):
        out = torch.full((heads, lq, lq), 3.0, device="cuda")
        ext.pair_bias32_fwd_x(z, wf, mask, out, length, lo, 1e-5, float("-inf"))
        outs.append(out)
    assert torch.equal(torch.isinf(outs[0]), torch.isinf(outs[1]))
    fin = torch.isfinite(outs[0])
    assert (outs[0][fin] - outs[1][fin]).abs().max().item() <= 2e-6
