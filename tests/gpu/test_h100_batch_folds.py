"""H100 ``"cuda"`` calls of B > 1 that the kernels take one sample at a time: each sample / fold of the batched call must give
exactly (bitwise) the output of its own B == 1 call.

- the bias-only token DiT block (``TokenDiTMiniWorldBiasOnly``), inference: B > 1 folds, each with its own pair (or hoisted bias)
  and key mask, run fold by fold (``bias_only_dit.serves_folds``); the P cache keeps every fold's P across repeated calls;
- OuterProductMean (training; the Chai-1 grouped OPM, inference too) and MSAPairWeightedAveraging (inference and training):
  the H100 kernels take one MSA stack per call.
"""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.modules.msa import MSAPairWeightedAveraging, OuterProductMean
from foldjet_engine.modules.token_dit import TokenDiTMiniWorldBiasOnly, pair_bias_all

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


@pytest.fixture(autouse=True)
def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _randomize(m: torch.nn.Module, seed: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.copy_(torch.randn(p.shape, device="cuda", generator=g) * p.shape[1] ** -0.5)
            else:
                p.copy_(1 + 0.1 * torch.randn(p.shape, device="cuda", generator=g))


# ------------------------------------------------------------------------------------------------------------ bias-only token DiT
@pytest.mark.parametrize("L", [256, 384])
@pytest.mark.parametrize("hoisted", [False, True])
def test_bias_only_folds(L: int, hoisted: bool) -> None:
    A, B = 2, 3
    m = TokenDiTMiniWorldBiasOnly(backend="cuda").cuda()
    _randomize(m, 1)
    m = m.to(torch.bfloat16).eval()
    g = torch.Generator(device="cuda").manual_seed(2)
    single = torch.randn(A, B, L, 768, device="cuda", generator=g).bfloat16()
    cond = torch.randn(A, B, L, 384, device="cuda", generator=g).bfloat16()
    pair = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[1, L - 40 :] = False  # the folds' masks differ
    with torch.no_grad():
        bias = pair_bias_all([m], pair)[0] if hoisted else None
        assert m.unsupported(single, cond, pair, mask, bias=bias) is None
        y = m(single, cond, pair, mask, bias=bias)
        y2 = m(single, cond, pair, mask, bias=bias)  # P cache hits for every fold
        for b in range(B):
            kb = None if bias is None else bias[b : b + 1]
            alone = m(single[:, b : b + 1].contiguous(), cond[:, b : b + 1].contiguous(), pair[b : b + 1], mask[b : b + 1], bias=kb)
            assert torch.equal(y[:, b : b + 1], alone), f"fold {b}"
    assert torch.equal(y, y2)
    assert torch.isfinite(y).all()


def test_bias_only_folds_shared_cond() -> None:
    """Conditioning shared by the folds (fold axis 1) and one key mask [1, L]."""
    A, B, L = 1, 2, 256
    m = TokenDiTMiniWorldBiasOnly(backend="cuda").cuda()
    _randomize(m, 3)
    m = m.to(torch.bfloat16).eval()
    g = torch.Generator(device="cuda").manual_seed(4)
    single = torch.randn(A, B, L, 768, device="cuda", generator=g).bfloat16()
    cond = torch.randn(A, 1, L, 384, device="cuda", generator=g).bfloat16()
    pair = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    with torch.no_grad():
        y = m(single, cond, pair, mask)
        for b in range(B):
            assert torch.equal(y[:, b : b + 1], m(single[:, b : b + 1].contiguous(), cond, pair[b : b + 1], mask)), f"fold {b}"


# ------------------------------------------------------------------------------------------------------------------- MSA modules
def _msa(B: int, S: int, L: int, d: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    msa = torch.randn(B, S, L, d, device="cuda", generator=g).bfloat16()
    mask = torch.rand(B, S, L, device="cuda", generator=g) > 0.1
    return msa, mask


def _check_per_sample(m, args: tuple, batched_args: list[int], train: bool) -> None:
    """``m(*args)`` against each sample's own call (args at ``batched_args`` sliced); in training also the input gradients."""
    B = args[0].shape[0]
    x = args[0].detach().requires_grad_(train)
    full = (x, *args[1:])
    with torch.set_grad_enabled(train):
        assert m.unsupported(*full) is None, m.unsupported(*full)
        y = m(*full)
        if train:
            (gx,) = torch.autograd.grad(y.float().square().sum(), x)
        for b in range(B):
            xb = x.detach()[b : b + 1].requires_grad_(train)
            one = tuple(xb if i == 0 else (a[b : b + 1] if i in batched_args else a) for i, a in enumerate(full))
            yb = m(*one)
            assert torch.equal(y[b : b + 1].detach(), yb.detach()), f"sample {b}"
            if train:
                (gb,) = torch.autograd.grad(yb.float().square().sum(), xb)
                assert torch.equal(gx[b : b + 1], gb), f"sample {b} gradient"


@pytest.mark.parametrize("train", [False, True])
def test_pwa_batch(train: bool) -> None:
    B, S, L = 2, 64, 128
    m = MSAPairWeightedAveraging(64, 128, 8, 32, backend="cuda").cuda()
    _randomize(m, 5)
    m = m.to(torch.bfloat16)
    msa, _ = _msa(B, S, L, 64, 6)
    g = torch.Generator(device="cuda").manual_seed(7)
    pair = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[1, L - 16 :] = False
    _check_per_sample(m, (msa, pair, mask), [1, 2], train)


def test_opm_training_batch() -> None:
    B, S, L = 2, 128, 128
    m = OuterProductMean(64, 128, 32, backend="cuda").cuda()
    _randomize(m, 8)
    m = m.to(torch.bfloat16)
    msa, mask = _msa(B, S, L, 64, 9)
    _check_per_sample(m, (msa, mask), [1], True)


@pytest.mark.parametrize("train", [False, True])
def test_chai_opm_batch(train: bool) -> None:
    B, S, L = 2, 128, 128
    m = OuterProductMean(64, 256, 64, groups=8, normalize_before_proj=False, backend="cuda").cuda()
    _randomize(m, 10)
    m = m.to(torch.bfloat16)
    msa, mask = _msa(B, S, L, 64, 11)
    _check_per_sample(m, (msa, mask), [1], train)
