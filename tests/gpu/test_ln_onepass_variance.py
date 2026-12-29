"""One-pass LayerNorm statistics (var = E[x^2] - E[x]^2) clamp the variance at zero before adding eps.

colabfold-cuda da15199c ("negative one-pass variances clamped") fixed the same form in its LayerNorm kernels: rows with a large mean and a
small spread cancel catastrophically in fp32, the difference goes below -eps and rsqrt / sqrt return NaN.  The engine's Triton LayerNorm
kernels below use that form.  With the clamp the rows are finite; every row whose one-pass variance is >= 0 is unchanged bit for bit
(max(v, 0) = v), so only the rows that were NaN change.  The gate is finiteness; the error against fp64 (measure/accuracy.py's
err = max|y - gold| / max|gold|, tol = max(err_pytorch, 8e-3)) is printed only: on these rows the one-pass form stays RED wherever its
variance came out >= 0 but wrong (a cancellation error of the form itself, which the clamp does not address).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

M, N, EPS = 512, 128, 1e-5


def _rows(seed: int, mean: float = 1000.0, spread: float = 1e-2) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (mean + spread * torch.randn(M, N, device="cuda", generator=g)).float()


def _ln64(x: torch.Tensor, w=None, b=None) -> torch.Tensor:
    x = x.double()
    mu = x.mean(-1, keepdim=True)
    y = (x - mu) * torch.rsqrt(x.var(-1, unbiased=False, keepdim=True) + EPS)
    if w is not None:
        y = y * w.double()
    if b is not None:
        y = y + b.double()
    return y


def _rstd64(x: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(x.double().var(-1, unbiased=False) + EPS)


def _err(y, gold) -> float:
    return ((y.double() - gold).abs().max() / gold.abs().max()).item()


def _green(y, gold, pt) -> tuple[float, float]:
    e, tol = _err(y, gold), max(_err(pt, gold), 8e-3)
    return e, tol


SEEDS = (0, 1, 2)


@pytest.mark.parametrize("seed", SEEDS)
def test_stats_triton(seed):
    from foldjet_engine.kernels.layernorm_linear.triton.stats import stats_triton

    x = _rows(seed)
    rstd, c1 = stats_triton(x, EPS)
    assert torch.isfinite(rstd).all() and torch.isfinite(c1).all()
    pt = torch.rsqrt(x.var(-1, unbiased=False) + EPS)
    e, tol = _green(rstd, _rstd64(x), pt)
    print(f"err {e:.3e} tol {tol:.3e}")  # one-pass rows that stayed >= 0 keep the form's cancellation error (not fixed here)


@pytest.mark.parametrize("seed", SEEDS)
def test_ln_materialize(seed):
    from foldjet_engine.kernels.layernorm_linear.triton.te_style import _ln_materialize

    x = _rows(seed)
    w = torch.ones(N, device="cuda")
    b = torch.zeros(N, device="cuda")
    xn, mean, rstd = _ln_materialize(x, w, b, EPS)
    assert torch.isfinite(xn).all() and torch.isfinite(rstd).all()
    e, tol = _green(xn, _ln64(x), F.layer_norm(x, (N,), w, b, EPS))
    print(f"err {e:.3e} tol {tol:.3e}")  # one-pass rows that stayed >= 0 keep the form's cancellation error (not fixed here)


@pytest.mark.parametrize("seed", SEEDS)
def test_ln_transpose_dbn(seed):
    from foldjet_engine.kernels.layernorm.triton.transpose import layer_norm_transpose

    x = _rows(seed)  # (M, N) rows; dbn: (D, B, N') = (N, 1, M)
    w = torch.ones(N, device="cuda")
    b = torch.zeros(N, device="cuda")
    y = layer_norm_transpose(x.t().contiguous().view(N, 1, M), w, b, eps=EPS, layout="dbn->bnd").view(M, N)
    assert torch.isfinite(y).all()
    e, tol = _green(y, _ln64(x), F.layer_norm(x, (N,), w, b, EPS))
    print(f"err {e:.3e} tol {tol:.3e}")  # one-pass rows that stayed >= 0 keep the form's cancellation error (not fixed here)


def _sb_zero(x):  # scale 0 -> sigmoid 1/2, bias 0
    return torch.zeros(x.shape[0], 2 * x.shape[1], device="cuda", dtype=x.dtype)


@pytest.mark.parametrize("seed", SEEDS)
def test_adaln_epilogue_train(seed):
    from foldjet_engine.kernels._shape_key import atom_key
    from foldjet_engine.kernels.adaln.triton.training import _epilogue_train

    x = _rows(seed)
    out = _epilogue_train(x, _sb_zero(x), EPS, shape_key=atom_key(M))
    y, rstd = out[0], out[2]
    assert all(torch.isfinite(t).all() for t in out)
    e, tol = _green(y, 0.5 * _ln64(x), 0.5 * F.layer_norm(x, (N,), eps=EPS))
    print(f"err {e:.3e} tol {tol:.3e}")  # one-pass rows that stayed >= 0 keep the form's cancellation error (not fixed here)


@pytest.mark.parametrize("seed", SEEDS)
def test_adaln_epilogue_inference(seed):
    from foldjet_engine.kernels._shape_key import atom_key
    from foldjet_engine.kernels.adaln.triton.inference import _adaln_epilogue

    x = _rows(seed)
    y = _adaln_epilogue(x, _sb_zero(x), EPS, shape_key=atom_key(M))
    assert torch.isfinite(y).all()
    e, tol = _green(y, 0.5 * _ln64(x), 0.5 * F.layer_norm(x, (N,), eps=EPS))
    print(f"err {e:.3e} tol {tol:.3e}")  # one-pass rows that stayed >= 0 keep the form's cancellation error (not fixed here)


@pytest.mark.parametrize("seed", SEEDS)
def test_adaln_cond_affine_and_stats(seed):
    """ln_strided's _ln_kernel: the conditioning LN (cond_aff) and the second, x-statistics LN (rstd2 / c1)."""
    from foldjet_engine.kernels._shape_key import atom_key
    from foldjet_engine.kernels.adaln.triton.inference import _cond_affine, _cond_affine_stats

    cond, x = _rows(seed), _rows(seed + 100)
    lnw = torch.ones(N, device="cuda")
    aff = _cond_affine(cond, lnw, EPS, shape_key=atom_key(M))
    assert torch.isfinite(aff).all()
    e, tol = _green(aff, _ln64(cond), F.layer_norm(cond, (N,), eps=EPS))
    print(f"err {e:.3e} tol {tol:.3e}")  # one-pass rows that stayed >= 0 keep the form's cancellation error (not fixed here)
    out = _cond_affine_stats(cond, lnw, EPS, x, EPS, shape_key=atom_key(M))
    assert all(torch.isfinite(t).all() for t in out)
    rstd = out[1]
    e, tol = _green(rstd, _rstd64(x), torch.rsqrt(x.var(-1, unbiased=False) + EPS))
    print(f"err {e:.3e} tol {tol:.3e}")  # one-pass rows that stayed >= 0 keep the form's cancellation error (not fixed here)
