"""H100 AttentionPairBias inference at the layouts of ``apb.X_CASES`` (``apb_rows_x_sm90.cu``): Mol-1's d_pair 448 / 320 (16 heads x 24 at
d_single 384) and OpenDDE-v2's structural refiner (8 heads x 64 at d_single 512, d_pair 512, extra_pair_bias), plus OpenDDE-v2's
16 x 32 at d_single 512 with d_pair 512 (served by the shared kernels).

Against the float64 PyTorch gold (``module.double()``, inputs cast up): the ``cuda`` output is within the accuracy measurer's GREEN bound
``max(err_pytorch, fixed)`` for master and within the family's float32 level (not RED, <= 3e-4) for float32 (``fixed`` 8e-3 master,
1e-5 float32; TF32 products allowed in float32, as the measurer runs), at L a multiple of 128 and ragged (200; 224 = 7 x 32 also takes
the fp32 ragged-pair path), B = 1, 2, 3; a batched call equals its one-row calls bitwise; a call with a gradient refuses the
``X_CASES`` layouts.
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
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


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


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90)")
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


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90)")
@pytest.mark.parametrize("dtype", ["master", "float32"])
@pytest.mark.parametrize(("d_single", "d_pair", "heads", "extra"), LAYOUTS)
def test_x_batched_equals_rows(d_single: int, d_pair: int, heads: int, extra: bool, dtype: str) -> None:
    m = _built(d_single, d_pair, heads, dtype).set_backend("cuda")
    inp = _inputs(m, 3, 128, dtype, extra)
    with torch.no_grad(), _autocast(dtype):
        y = m(**inp)
        rows = [m(**{k: v[b : b + 1] for k, v in inp.items()}) for b in range(3)]
    torch.testing.assert_close(y, torch.cat(rows), rtol=0, atol=0)


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90)")
@pytest.mark.parametrize(("d_single", "d_pair", "heads", "extra"), LAYOUTS[:3])
def test_x_training_refused(d_single: int, d_pair: int, heads: int, extra: bool) -> None:
    m = _built(d_single, d_pair, heads, "master").set_backend("cuda").train()
    inp = _inputs(m, 1, 128, "master", False)
    with _autocast("master"):
        why = m.unsupported(**inp)
    assert why is not None and "H100 inference only" in why
