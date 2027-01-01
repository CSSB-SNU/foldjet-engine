"""Own-CUDA plane GEMM (``sm80/contract_tuned.cu``): ``out[c] = op(a[c]) op(b[c])`` over square bf16 planes, fp32 accumulation, bf16 out.

On the A100 it is a candidate only (the callers keep cuBLAS there). On the GeForce RTX 5090 (the same source built for sm_120a) it is the
contraction of the wide TriMul path (``sm80_wide``, forward and backward): cuBLAS picks 32 x 32 WMMA kernels for many of these batched
plane shapes on sm_120 (2-3x off the tensor-core rate); the tile per (mode, channels, length) comes from ``SM120_TILES``."""
# history: docs/version_history/kernels.trimul_inproj.cuda.contract_sm80.md

import functools
from pathlib import Path

from ..._nvcc import ensure_cuda_home, host_flags, load_extension


@functools.lru_cache(maxsize=1)
def _ext():
    ensure_cuda_home()
    directory = Path(__file__).parent / "sm80"
    return load_extension(
        name="trimul_contract_sm80",
        sources=[str(directory / "contract_tuned.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-std=c++17",
            "-O3",
            "-gencode=arch=compute_80,code=sm_80",
            f"-I{directory}",
        ],
        extra_cflags=["-std=c++17", "-O3"],
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def _ext120():
    """The same source for the GeForce RTX 5090 (sm_120a)."""
    from . import sm80

    return sm80._build("trimul_contract_sm80", "contract_tuned.cu", 120)


def run(a, b, out, h, *, mode=-1, config=0, grid=0):
    """Write square BF16 planes: mode -1 mixed NT/TN, 0 NT, 1 TN, 2 NN, 3 TT."""
    from . import sm80

    (_ext120() if sm80.on_sm120() else _ext()).run(a, b, out, h, mode, config, grid)


#: RTX 5090 (sm_120a): the measured tile (``contract_tuned.cu`` config) per (mode, channels, length); a shape that is not listed keeps
#: cuBLAS
#: (``bench_contract``: own tile vs cuBLAS bmm, L2 flushed, median). Modes: 0 NT (out = a b^T), 1 TN (a^T b), 2 NN (a b).
SM120_TILES: dict[tuple[int, int, int], int] = {  # every listed shape 1.0-3.0x faster than cuBLAS bmm (all 90 measured shapes)
    (0, 64, 128): 2, (1, 64, 128): 4, (2, 64, 128): 4, (0, 64, 256): 1, (1, 64, 256): 2, (2, 64, 256): 1,
    (0, 64, 384): 13, (1, 64, 384): 2, (2, 64, 384): 2, (0, 64, 512): 2, (1, 64, 512): 2, (2, 64, 512): 2,
    (0, 64, 640): 1, (1, 64, 640): 3, (2, 64, 640): 14, (0, 64, 768): 14, (1, 64, 768): 1, (2, 64, 768): 2,
    (0, 128, 128): 4, (1, 128, 128): 4, (2, 128, 128): 0, (0, 128, 256): 4, (1, 128, 256): 4, (2, 128, 256): 1,
    (0, 128, 384): 1, (1, 128, 384): 2, (2, 128, 384): 2, (0, 128, 512): 2, (1, 128, 512): 2, (2, 128, 512): 14,
    (0, 128, 640): 1, (1, 128, 640): 1, (2, 128, 640): 1, (0, 128, 768): 1, (1, 128, 768): 3, (2, 128, 768): 2,
    (0, 256, 128): 1, (1, 256, 128): 1, (2, 256, 128): 1, (0, 256, 256): 0, (1, 256, 256): 2, (2, 256, 256): 0,
    (0, 256, 384): 1, (1, 256, 384): 1, (2, 256, 384): 1, (0, 256, 512): 1, (1, 256, 512): 2, (2, 256, 512): 2,
    (0, 256, 640): 1, (1, 256, 640): 1, (2, 256, 640): 1, (0, 256, 768): 1, (1, 256, 768): 1, (2, 256, 768): 1,
    (0, 384, 128): 1, (1, 384, 128): 0, (2, 384, 128): 2, (0, 384, 256): 0, (1, 384, 256): 2, (2, 384, 256): 2,
    (0, 384, 384): 1, (1, 384, 384): 2, (2, 384, 384): 1, (0, 384, 512): 1, (1, 384, 512): 2, (2, 384, 512): 1,
    (0, 384, 640): 14, (1, 384, 640): 1, (2, 384, 640): 1, (0, 384, 768): 1, (1, 384, 768): 1, (2, 384, 768): 1,
    (0, 512, 128): 1, (1, 512, 128): 0, (2, 512, 128): 1, (0, 512, 256): 1, (1, 512, 256): 3, (2, 512, 256): 2,
    (0, 512, 384): 1, (1, 512, 384): 2, (2, 512, 384): 1, (0, 512, 512): 1, (1, 512, 512): 1, (2, 512, 512): 1,
    (0, 512, 640): 1, (1, 512, 640): 1, (2, 512, 640): 1, (0, 512, 768): 1, (1, 512, 768): 1, (2, 512, 768): 1,
    # hidden 128 (the D64 / D128 inference at L 128 / 256): the 64 x 64 tile of the modes 0 / 1 (faster in the module; the 128 x 128
    # tile is 512 tiles on 170 SMs, 3.01 per SM); every config was swept at L 128 .. 512, L 384 / 512 keep theirs
    # the inference lengths 1024 / 1536 / 2048 (modes 0 / 1): 1.09-1.19x faster than cuBLAS bmm (220-229 TF against 190-200)
    (0, 64, 1024): 14, (1, 64, 1024): 3, (0, 64, 1536): 1, (1, 64, 1536): 1, (0, 64, 2048): 0, (1, 64, 2048): 1,
    (0, 128, 1024): 1, (1, 128, 1024): 1, (0, 128, 1536): 15, (1, 128, 1536): 11, (0, 128, 2048): 15, (1, 128, 2048): 1,
    (0, 256, 1024): 1, (1, 256, 1024): 1, (0, 256, 1536): 15, (1, 256, 1536): 1, (0, 256, 2048): 15, (1, 256, 2048): 0,
    (0, 384, 1024): 1, (1, 384, 1024): 1, (0, 384, 1536): 15, (1, 384, 1536): 1, (0, 384, 2048): 15, (1, 384, 2048): 0,
    # the 32-step lengths between the ones above (a tile whose edge does not divide the length ends in partial tiles)
    (0, 64, 160): 4, (1, 64, 160): 2, (2, 64, 160): 2, (2, 64, 192): 2,
    (0, 64, 224): 1, (1, 64, 224): 1, (2, 64, 224): 1, (0, 64, 288): 2, (1, 64, 288): 14, (2, 64, 288): 2,
    (2, 64, 320): 2, (0, 64, 352): 13, (1, 64, 352): 1, (2, 64, 352): 1,
    (2, 64, 448): 4,
    (0, 128, 160): 2, (1, 128, 160): 4, (2, 128, 160): 2, (2, 128, 192): 2,
    (0, 128, 224): 2, (1, 128, 224): 2, (2, 128, 224): 2, (0, 128, 288): 13, (1, 128, 288): 2, (2, 128, 288): 3,
    (2, 128, 320): 2, (0, 128, 352): 13, (1, 128, 352): 1, (2, 128, 352): 1,
    (2, 128, 448): 2,
    (0, 384, 160): 2, (1, 384, 160): 2, (2, 384, 160): 2, (2, 384, 192): 4,
    (0, 384, 224): 13, (1, 384, 224): 1, (2, 384, 224): 2, (0, 384, 288): 2, (1, 384, 288): 2, (2, 384, 288): 2,
    (2, 384, 320): 2, (0, 384, 352): 1, (1, 384, 352): 1, (2, 384, 352): 1,
    (2, 384, 448): 4,
    (0, 512, 160): 2, (1, 512, 160): 4, (2, 512, 160): 2, (2, 512, 192): 2,
    (0, 512, 224): 1, (1, 512, 224): 1, (2, 512, 224): 1, (0, 512, 288): 2, (1, 512, 288): 2, (2, 512, 288): 2,
    (2, 512, 320): 2, (0, 512, 352): 1, (1, 512, 352): 1, (2, 512, 352): 1,
    (2, 512, 448): 4,
    (0, 256, 160): 4, (1, 256, 160): 4, (2, 256, 160): 4, (2, 256, 192): 4,
    (0, 256, 224): 2, (1, 256, 224): 2, (2, 256, 224): 2, (0, 256, 288): 2, (1, 256, 288): 2, (2, 256, 288): 2,
    (2, 256, 320): 2, (0, 256, 352): 1, (1, 256, 352): 1, (2, 256, 352): 1,
    (2, 256, 448): 4,
    # the inference lengths at odd multiples of 64 (modes 0 / 1): the 64 x 64 tile, which divides them (no partial tile); cuBLAS takes
    # 32 x 32 WMMA kernels at L 576 (68-103 TF against 160-195)
    **{(m, c, n): 4 for m in (0, 1) for c in (64, 128, 256, 384, 512) for n in (192, 320, 448, 576, 704, 832, 960)},
}


#: RTX A5000 (sm_86, 64 SMs) and RTX A6000 (sm_86, 84 SMs): measured tile configs per (mode, channels, length); -1 selects cuBLAS.
#: Shapes not listed fall back to ``SM120_TILES``.
SM86_A5000_TILES: dict[tuple[int, int, int], int] = {
    (0, 64, 128): 2, (1, 64, 128): 3, (2, 64, 128): 2, (0, 64, 256): 2, (1, 64, 256): 14, (2, 64, 256): 3,
    (0, 64, 384): 2, (1, 64, 384): -1, (2, 64, 384): 3, (0, 64, 512): 1, (1, 64, 512): 1, (2, 64, 512): 1,
    (0, 64, 640): 1, (1, 64, 640): 1, (2, 64, 640): 1, (0, 64, 768): 1, (1, 64, 768): 1, (2, 64, 768): 10,
    (0, 64, 1024): 10, (1, 64, 1024): 10, (2, 64, 1024): 10,
    (0, 128, 128): 4, (1, 128, 128): 4, (2, 128, 128): 3, (0, 128, 256): 2, (1, 128, 256): 14, (2, 128, 256): 3,
    (0, 128, 384): 1, (1, 128, 384): -1, (2, 128, 384): 1, (0, 128, 512): 1, (1, 128, 512): 1, (2, 128, 512): 1,
    (0, 128, 640): 1, (1, 128, 640): 1, (2, 128, 640): 1, (0, 128, 768): 10, (1, 128, 768): 10, (2, 128, 768): 10,
    (0, 128, 1024): 10, (1, 128, 1024): 1, (2, 128, 1024): 1,
    (0, 256, 128): 4, (1, 256, 128): 4, (2, 256, 128): 4, (0, 256, 256): 3, (1, 256, 256): 14, (2, 256, 256): 14,
    (0, 256, 384): 1, (1, 256, 384): -1, (2, 256, 384): 1, (0, 256, 512): 1, (1, 256, 512): 1, (2, 256, 512): 10,
    (0, 256, 640): 10, (1, 256, 640): 1, (2, 256, 640): 10, (0, 256, 768): 1, (1, 256, 768): 1, (2, 256, 768): 1,
    (0, 256, 1024): 1, (1, 256, 1024): 1, (2, 256, 1024): 1,
}

SM86_A6000_TILES: dict[tuple[int, int, int], int] = {
    (0, 64, 128): 2, (1, 64, 128): 2, (2, 64, 128): 0, (0, 64, 256): 2, (1, 64, 256): 4, (2, 64, 256): 3,
    (0, 64, 384): 3, (1, 64, 384): 3, (2, 64, 384): 3, (0, 64, 512): 2, (1, 64, 512): 10, (2, 64, 512): 10,
    (0, 64, 640): 1, (1, 64, 640): 1, (2, 64, 640): 10, (0, 64, 768): 1, (1, 64, 768): 10, (2, 64, 768): 10,
    (0, 64, 1024): 10, (1, 64, 1024): 1, (2, 64, 1024): 10,
    (0, 128, 128): 4, (1, 128, 128): 4, (2, 128, 128): 3, (0, 128, 256): 4, (1, 128, 256): 2, (2, 128, 256): 3,
    (0, 128, 384): 3, (1, 128, 384): 3, (2, 128, 384): 14, (0, 128, 512): 1, (1, 128, 512): 10, (2, 128, 512): 10,
    (0, 128, 640): 1, (1, 128, 640): 10, (2, 128, 640): 10, (0, 128, 768): 1, (1, 128, 768): 10, (2, 128, 768): 10,
    (0, 128, 1024): 1, (1, 128, 1024): 10, (2, 128, 1024): 10,
    (0, 256, 128): 7, (1, 256, 128): 4, (2, 256, 128): 4, (0, 256, 256): 4, (1, 256, 256): 4, (2, 256, 256): 3,
    (0, 256, 384): 2, (1, 256, 384): 2, (2, 256, 384): 14, (0, 256, 512): 1, (1, 256, 512): 10, (2, 256, 512): 10,
    (0, 256, 640): 10, (1, 256, 640): 10, (2, 256, 640): 10, (0, 256, 768): 1, (1, 256, 768): 10, (2, 256, 768): 10,
    (0, 256, 1024): 1, (1, 256, 1024): 1, (2, 256, 1024): 1,
}


@functools.lru_cache(maxsize=8)
def _sm86_table(index: int) -> dict[tuple[int, int, int], int] | None:
    import torch

    if torch.cuda.get_device_capability(index) != (8, 6):
        return None
    sms = torch.cuda.get_device_properties(index).multi_processor_count
    return SM86_A6000_TILES if sms >= 80 else SM86_A5000_TILES


def _cublas(mode: int, a, b, out) -> None:
    import torch

    if mode == 0:
        torch.bmm(a, b.transpose(1, 2), out=out)
    elif mode == 1:
        torch.bmm(a.transpose(1, 2), b, out=out)
    elif mode == 2:
        torch.bmm(a, b, out=out)
    else:
        torch.bmm(a.transpose(1, 2), b.transpose(1, 2), out=out)


def planes(mode: int, a, b, out) -> None:
    """``out[c] = op(a[c]) op(b[c])`` over [C, n, n] planes (mode 0 NT, 1 TN, 2 NN, 3 TT): the own kernel where ``SM86_*_TILES`` / ``SM120_TILES``
    names a tile for this shape on an sm_86 / RTX 5090 card (bf16, contiguous), cuBLAS otherwise (every other card: the A100 / H100 paths are unchanged)."""
    import torch

    from . import sm80

    if a.dtype is torch.bfloat16 and a.is_cuda and sm80.on_sm120():
        key = (mode, a.shape[0], a.shape[1])
        idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
        tbl = _sm86_table(idx)
        cfg = tbl.get(key) if tbl is not None and key in tbl else SM120_TILES.get(key)
        if cfg is not None and cfg >= 0 and a.is_contiguous() and b.is_contiguous() and out.is_contiguous():
            _ext120().run(a, b, out, 0, mode, cfg, 0)
            return
    _cublas(mode, a, b, out)
