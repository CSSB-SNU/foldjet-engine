"""The Triton LayerNorms' tiled one-pass statistics are SHIFTED by the first tile's mean.

var = E[x^2] - E[x]^2 in fp32 cancels on rows with a large mean and a small spread: the difference went below -eps (rsqrt / sqrt
returned NaN, the case colabfold-cuda da15199c clamps) or came out positive but wrong (err ~ 1 - 2 against fp64).  The sums are now
of x - shift (shift = the row's first-tile mean), mean = shift + E[x - shift], var = max(E[(x - shift)^2] - E[x - shift]^2, 0).
Judged as measure/accuracy.py does: err = max|y - gold| / max|gold| with gold in fp64, GREEN = err <= max(err_pytorch, 8e-3).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

M, EPS = 512, 1e-5
SEEDS = (0, 1, 2)
NS = (128, 384)  # both above the kernels' default BLOCK_K (64): the tiled branch
KINDS = ("random", "mean1e3_s1e-2", "mean1e2_s1e-3", "mean3e4_s1", "outlier", "outlier_first")


def _rows(kind: str, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = torch.randn(M, n, device="cuda", generator=g)
    if kind == "random":
        return r
    if kind == "outlier":  # one channel x 1000 - 3000, a nonzero mean
        x = 0.5 + r
        x[:, 5] = 1000.0 + 2000.0 * torch.rand(M, device="cuda", generator=g)
        return x
    if kind == "outlier_first":  # the outlier in the first tile, at column 0
        x = 0.5 + r
        x[:, 0] = 3000.0
        return x
    mean, spread = {"mean1e3_s1e-2": (1e3, 1e-2), "mean1e2_s1e-3": (1e2, 1e-3), "mean3e4_s1": (3e4, 1.0)}[kind]
    return (mean + spread * r).float()


def _ln64(x):
    x = x.double()
    return (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, unbiased=False, keepdim=True) + EPS)


def _rstd64(x):
    return torch.rsqrt(x.double().var(-1, unbiased=False) + EPS)


def _err(y, gold) -> float:
    return ((y.double() - gold).abs().max() / gold.abs().max()).item()


def _check(y, gold, pt):
    assert torch.isfinite(y).all()
    e, tol = _err(y, gold), max(_err(pt, gold), 8e-3)
    assert e <= tol, f"err {e:.3e} > tol {tol:.3e}"


CASES = [(k, n, s) for k in KINDS for n in NS for s in SEEDS]


@pytest.mark.parametrize("kind,n,seed", CASES)
def test_stats_triton(kind, n, seed):
    from foldjet_engine.kernels.layernorm_linear.triton.stats import stats_triton

    x = _rows(kind, n, seed)
    rstd, c1 = stats_triton(x, EPS)
    assert torch.isfinite(c1).all()
    _check(rstd, _rstd64(x), torch.rsqrt(x.var(-1, unbiased=False) + EPS))
    _check(c1, (x.double().mean(-1) * _rstd64(x)), x.mean(-1) * torch.rsqrt(x.var(-1, unbiased=False) + EPS))


@pytest.mark.parametrize("kind,n,seed", CASES)
def test_ln_materialize(kind, n, seed):
    from foldjet_engine.kernels.layernorm_linear.triton.te_style import _ln_materialize

    x = _rows(kind, n, seed)
    w, b = torch.ones(n, device="cuda"), torch.zeros(n, device="cuda")
    xn, _mean, rstd = _ln_materialize(x, w, b, EPS)
    _check(xn, _ln64(x), F.layer_norm(x, (n,), w, b, EPS))
    _check(rstd, _rstd64(x), torch.rsqrt(x.var(-1, unbiased=False) + EPS))


@pytest.mark.parametrize("kind,n,seed", CASES)
def test_ln_transpose_dbn(kind, n, seed):
    from foldjet_engine.kernels.layernorm.triton.transpose import layer_norm_transpose

    x = _rows(kind, n, seed)
    w, b = torch.ones(n, device="cuda"), torch.zeros(n, device="cuda")
    y = layer_norm_transpose(x.t().contiguous().view(n, 1, M), w, b, eps=EPS, layout="dbn->bnd").view(M, n)
    _check(y, _ln64(x), F.layer_norm(x, (n,), w, b, EPS))


def _sb_zero(x):  # scale 0 -> sigmoid 1/2, bias 0
    return torch.zeros(x.shape[0], 2 * x.shape[1], device="cuda", dtype=x.dtype)


@pytest.mark.parametrize("kind,n,seed", CASES)
def test_adaln_epilogue_train(kind, n, seed):
    from foldjet_engine.kernels._shape_key import atom_key
    from foldjet_engine.kernels.adaln.triton.training import _epilogue_train

    x = _rows(kind, n, seed)
    y, mean, rstd, _gate = _epilogue_train(x, _sb_zero(x), EPS, shape_key=atom_key(M))
    _check(y, 0.5 * _ln64(x), 0.5 * F.layer_norm(x, (n,), eps=EPS))
    _check(rstd, _rstd64(x), torch.rsqrt(x.var(-1, unbiased=False) + EPS))
    _check(mean, x.double().mean(-1), x.mean(-1))


@pytest.mark.parametrize("kind,n,seed", CASES)
def test_adaln_epilogue_inference(kind, n, seed):
    from foldjet_engine.kernels._shape_key import atom_key
    from foldjet_engine.kernels.adaln.triton.inference import _adaln_epilogue

    x = _rows(kind, n, seed)
    y = _adaln_epilogue(x, _sb_zero(x), EPS, shape_key=atom_key(M))
    _check(y, 0.5 * _ln64(x), 0.5 * F.layer_norm(x, (n,), eps=EPS))


@pytest.mark.parametrize("kind,n,seed", CASES)
def test_adaln_cond_affine_and_stats(kind, n, seed):
    """ln_strided's _ln_kernel: the conditioning LN (cond_aff) and the second, x-statistics LN (rstd2 / c1)."""
    from foldjet_engine.kernels._shape_key import atom_key
    from foldjet_engine.kernels.adaln.triton.inference import _cond_affine, _cond_affine_stats

    cond, x = _rows(kind, n, seed), _rows(kind, n, seed + 100)
    lnw = torch.ones(n, device="cuda")
    aff = _cond_affine(cond, lnw, EPS, shape_key=atom_key(M))
    _check(aff, _ln64(cond), F.layer_norm(cond, (n,), eps=EPS))
    _, rstd, _c1 = _cond_affine_stats(cond, lnw, EPS, x, EPS, shape_key=atom_key(M))
    _check(rstd, _rstd64(x), torch.rsqrt(x.var(-1, unbiased=False) + EPS))


@pytest.mark.parametrize("block_k,block_m1", [(512, 1), (512, 4), (1024, 1)])
@pytest.mark.parametrize("kind,n,seed", CASES)
def test_stats_triton_covering(kind, n, seed, block_k, block_m1):
    """The single-tile branch (BLOCK_K >= K: the whole row register-resident, exact two-pass), launched with the tile forced."""
    import triton

    from foldjet_engine.kernels.layernorm_linear.triton.stats import _stats_kernel

    x = _rows(kind, n, seed)
    rstd = torch.empty(M, device="cuda", dtype=torch.float32)
    c1 = torch.empty_like(rstd)
    _stats_kernel.fn[(triton.cdiv(M, block_m1),)](
        x, rstd, c1, M, n, EPS, x.stride(0), x.stride(1), BLOCK_M1=block_m1, BLOCK_K=block_k, shape_key=0, num_warps=4
    )
    _check(rstd, _rstd64(x), torch.rsqrt(x.var(-1, unbiased=False) + EPS))
    _check(c1, (x.double().mean(-1) * _rstd64(x)), x.mean(-1) * torch.rsqrt(x.var(-1, unbiased=False) + EPS))
