"""The TriMul contraction and its gradients on row-padded planes ``[P, R, Lp]`` (R pair rows, Lp the padded row length, R <= Lp).

The B200-style port's training kernels walk token-flat tiles of 128 and a tile may not cross a pair row, so ``Lp`` is a multiple of 128;
the rows do not have to be: a plane ``[R, Lp]`` costs ``R x Lp`` where the square padding costs ``Lp x Lp``.  The contraction runs on
the real ``R x R`` block of each plane (a strided view, leading dimension ``Lp``) and writes into the ``[R, :R]`` block of a
``[P, R, Lp]`` result whose pad strip is zeroed -- the zeros the padded tokens' masked planes would have contracted to.
"""

import ctypes

import torch

from ._h100_bmm import _COMPUTE_32F, _CUDA_R_16BF, _GEMM_DEFAULT_TENSOR_OP, _cublas, _layout


def _gemm(a, b, out):
    """out[P, M, N] (a strided view, unit-stride rows) = a[P, M, K] @ b[P, K, N], bf16 with fp32 accumulation, no cuBLAS workspace."""
    lib = _cublas()
    batch, m, k = a.shape
    n = b.shape[2]
    a_t, lda = _layout(a)
    b_t, ldb = _layout(b)
    if out.stride(-1) != 1 or out.stride(-2) < n:
        raise ValueError("rect bmm: the output needs unit-stride rows")
    handle = torch.cuda.current_blas_handle()
    one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
    lib.cublasSetWorkspace_v2(handle, None, 0)
    status = lib.cublasGemmStridedBatchedEx(
        handle,
        1 if b_t else 0,
        1 if a_t else 0,
        n,
        m,
        k,
        ctypes.byref(one),
        b.data_ptr(),
        _CUDA_R_16BF,
        ldb,
        b.stride(0),
        a.data_ptr(),
        _CUDA_R_16BF,
        lda,
        a.stride(0),
        ctypes.byref(zero),
        out.data_ptr(),
        _CUDA_R_16BF,
        out.stride(-2),
        out.stride(0),
        batch,
        _COMPUTE_32F,
        _GEMM_DEFAULT_TENSOR_OP,
    )
    if status:
        raise RuntimeError("cublasGemmStridedBatchedEx failed: %d" % status)


def _block(planes, rows):
    """The real [P, R, R] block of [P, R, Lp] planes (a view)."""
    return planes[:, :, :rows]


def contract(planes, d, direction, zero_pad=True):
    """Outgoing t = a b^T, incoming t = a^T b on planes [2 d, R, Lp] (a = planes[:d], b = planes[d:]) -> t [d, R, Lp], pad strip zero."""
    rows, lp = planes.shape[1], planes.shape[2]
    t = planes.new_empty((d, rows, lp))
    if rows < lp and zero_pad:
        t[:, :, rows:].zero_()
    a, b = _block(planes[:d], rows), _block(planes[d:], rows)
    if direction == 1:
        _gemm(a, b.transpose(1, 2), _block(t, rows))
    else:
        _gemm(a.transpose(1, 2), b, _block(t, rows))
    return t


def contract_bwd(planes, dt, d, direction, zero_pad=True):
    """The plane gradient [2 d, R, Lp] (pad strip zero) of ``contract``: outgoing da = dt b, db = dt^T a; incoming da = b dt^T, db = a dt."""
    rows, lp = planes.shape[1], planes.shape[2]
    dpl = planes.new_empty((2 * d, rows, lp))
    if rows < lp and zero_pad:
        dpl[:, :, rows:].zero_()
    a, b, dtb = _block(planes[:d], rows), _block(planes[d:], rows), _block(dt, rows)
    if direction == 1:
        _gemm(dtb, b, _block(dpl[:d], rows))
        _gemm(dtb.transpose(1, 2), a, _block(dpl[d:], rows))
    else:
        _gemm(b, dtb.transpose(1, 2), _block(dpl[:d], rows))
        _gemm(a, dtb, _block(dpl[d:], rows))
    return dpl
