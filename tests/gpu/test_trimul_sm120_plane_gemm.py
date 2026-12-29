"""The RTX 5090 plane GEMM of the wide TriMul (``contract_sm80``) at lengths its tiles do not divide: error at the bf16
rounding of the exact product, nothing written outside the output."""

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import contract_sm80

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="RTX 5090 kernel"
)


@pytest.mark.parametrize("length", [160, 224, 288, 352])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("channels", [64, 128, 256, 384, 512])
def test_listed_tile_matches_the_exact_product(channels: int, mode: int, length: int) -> None:
    guard = 4096
    torch.manual_seed(length + mode)
    a = torch.randn(channels, length, length, device="cuda").bfloat16()
    b = torch.randn_like(a)
    flat = torch.full((channels * length * length + 2 * guard,), 7.0, dtype=torch.bfloat16, device="cuda")
    out = flat[guard:-guard].view(channels, length, length)
    out.fill_(float("nan"))
    assert (mode, channels, length) in contract_sm80.SM120_TILES
    contract_sm80.planes(mode, a, b, out)
    left = a.float().transpose(1, 2) if mode == 1 else a.float()
    right = b.float().transpose(1, 2) if mode == 0 else b.float()
    exact = torch.bmm(left, right)
    rounding = (exact.bfloat16().float() - exact).norm()
    assert (out.float() - exact).norm() < 1.2 * rounding
    assert bool((flat[:guard] == 7.0).all()) and bool((flat[-guard:] == 7.0).all())


@pytest.mark.parametrize("length", [192, 320, 448, 576, 704, 832, 960])
@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("channels", [64, 128, 256, 384, 512])
def test_odd_multiple_of_64_takes_the_dividing_tile(channels: int, mode: int, length: int) -> None:
    assert contract_sm80.SM120_TILES[(mode, channels, length)] == 4  # 64 x 64: no partial tile
    test_listed_tile_matches_the_exact_product(channels, mode, length)


@pytest.mark.parametrize("length", [192, 320, 448])
@pytest.mark.parametrize("channels", [64, 128, 256, 384, 512])
def test_listed_backward_tile_matches_the_exact_product(channels: int, length: int) -> None:
    test_listed_tile_matches_the_exact_product(channels, 2, length)
