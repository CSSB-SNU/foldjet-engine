"""Fused gate backward for the one-direction (pair 384, hidden 256) Hopper TriMul under the masked-row skip contract (ln_out bias zero and
frozen; RFD4-Proteina's flow model).

The REGEN_PG training path keeps neither P nor G: the backward regenerated them with the K3 kernel (k3pipe.cu K3OV_NOY, P / G written,
~330 us at B4 L256) and the gate backward (``h100_b200style_bwd_rows.gate_bwd``, ~347 us) read them back. Here the same K3 build runs the
gate backward in its epilogue (k3pipe.cu K3OV_GATE): dy enters through the residual tile, dP = dy sigmoid(G) rs leaves by the y store,
dG = dy sigmoid(G) P (1 - sigmoid(G)) by paired stores into dcat's last D columns, s1 / s2 per token from quad shuffles; P / G never
touch memory. The gate backward's column sums are not formed in the kernel:
  r0 = sum_t dy s (the ln_out bias term of dWp) multiplies bo == 0 (the skip contract): zero;
  r1 = sum_t dy s rs mu = sum_t dP mu (dP the bf16 dpr): two more columns of the dwp GEMM, whose B operand is the contraction output t
       [h, M] -- the training forward allocates t with EXTRA_ROWS more rows and its K3 writes the LN_out mean as bf16 hi / lo into rows
       h, h + 1 (k3pipe.cu K3OV_MUB); dwp_ext = dP^T [t; mu_hi; mu_lo; ...]^T, r1 = dwp_ext[:, h] + dwp_ext[:, h + 1].
Differences from the unfused path: sigmoid in the tanh form (K3's), fp32 summation orders of s1 / s2 / r1, r1 from the bf16 dP (the same
dP the dwp GEMM reads): all inside the engine accuracy standard (bench/ab.py, agents/tm2/NOTES.md).
"""

import torch

from foldjet_engine.kernels._device import num_sms
from . import _h100_runtime as T
from . import h100_uni_wide_inference as I

#: rows appended to the contraction output (hi, lo of the LN_out mean + padding to a multiple of 8 GEMM columns)
EXTRA_ROWS = 8


def contract_out(ab, h, rows, n):
    """The contraction's output buffer with EXTRA_ROWS more rows: [h * samples, n, n] view (what ``_contract`` writes)."""
    samples = rows // n
    t = ab.new_empty(((h + EXTRA_ROWS) * samples, n, n))
    return t[: h * samples]


def has_rows(tri, h, m):
    """tri [h, ...] (a view at offset 0 of its storage, m tokens per row) carries the EXTRA_ROWS rows."""
    return tri.storage_offset() == 0 and tri.untyped_storage().nbytes() >= (h + EXTRA_ROWS) * m * tri.element_size()


def rows_view(tri, h, m):
    """[h + EXTRA_ROWS, m]: t and its extra rows (the storage ``contract_out`` allocated)."""
    return torch.as_strided(tri, (h + EXTRA_ROWS, m), (m, 1), 0)


def mub(tri, h, m):
    """The [2, m] bf16 rows (mu hi, mu lo) K3 writes."""
    return torch.as_strided(tri, (2, m), (m, 1), h * m)


def gate(x, tri, wpf, wgf, vec, xs, plan, n, dy2, dpr, dg, s1, s2):
    """dpr [M, D], dg (dcat[:, 4 h:], row stride ldg), s1 / s2 [M] from the forward's operands (x / z1, t, the folded weights, vec, xs,
    the skip plan) and dy [M, D]."""
    from . import h100_b200style_static as S

    d, h = wpf.shape
    m = x.numel() // d
    cfg = S.PIPELINED[(d, h)]
    kernel, smem = S.pipelined_kernel(d, h, cfg, False, (*(("-DK3OV_SKIP=1",) if plan is not None else ()), "-DK3OV_GATE=1"))
    bn, _ = cfg
    assert dg.stride(1) == 1 and dg.stride(0) % 8 == 0 and dg.shape == (m, d)
    fields = [
        I._map(tri, [64, 64], [m, h], [m * 2]),
        I._map(x, [64, 128], [d, m], [d * 2]),
        I._map(wpf, [64, bn], [h, d], [h * 2]),
        I._map(wgf, [64, bn], [d, d], [d * 2]),
        I._map(dy2, [64, 64], [d, m], [d * 2]),    # xm: dy through the residual tile
        I._map(dpr, [64, 64], [d, m], [d * 2]),    # ym: dP leaves by the y store
        vec, xs, m, m // 128, None, None, None, None, None, n,
        dg, dg.stride(0), s1, s2,
    ]
    if plan is not None:
        from .h100_b200style_mskip import k3_fields

        fields += k3_fields(plan, n, x, dpr)   # masked items: dP / dG / s1 / s2 zero
    kernel.launch((min(m // 128, num_sms(x.device.index)), 1, 1), (384, 1, 1), [T._launch_module().Struct(fields)], smem)


def dwp_ext(dpr, tri, h, m):
    """dP^T t^T [D, h + EXTRA_ROWS] fp32, as the GEMM leaves it: mwp in the first h columns, the two mean columns h, h + 1 after
    (``grads_out(mwp_ld=h + EXTRA_ROWS)`` reads r1 from them, r0 = 0): no zeroing, adding or compacting launch."""
    return torch.mm(dpr.t(), rows_view(tri, h, m).t(), out_dtype=torch.float32)


def dwp_r1(dpr, tri, h, m, acc, d):
    """mwp = dP^T t^T [D, h] fp32 (contiguous) and acc[:d] = r0 = 0, acc[d : 2 d] = r1 from the two mean columns of the same GEMM."""
    ext = torch.mm(dpr.t(), rows_view(tri, h, m).t(), out_dtype=torch.float32)
    acc[:d].zero_()
    torch.add(ext[:, h], ext[:, h + 1], out=acc[d : 2 * d])
    return ext[:, :h].contiguous()
