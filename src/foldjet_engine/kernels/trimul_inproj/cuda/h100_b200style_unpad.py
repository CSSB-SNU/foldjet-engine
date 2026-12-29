"""Row-padded TriMul training on the UNPADDED pair (D256, one direction, one sample): the masked-tail kernels.

``trimul_h100.update_rowpadded`` used to copy the pair ``[1, L, L, D]`` into ``[1, R, Lp, D]`` (R the rows rounded up to even, Lp the
next multiple of 128), run the training kernels on the padded plane and cut the result back: four full-plane copies per call (pad x and
cut y in the forward, pad dy and cut dx in the backward). The kernels here read and write the pair at its real extent instead; the
internal tensors (planes, statistics, P / G, dcat) keep the padded token-flat layout, so every GEMM and the contraction are unchanged.

* K1 (forward and backward): the x tensor map has the real extents [D, L, L] (``direct.front`` / ``_front_rs`` ``pad_geom``); TMA
  zero-fills the pad columns and the pad row, the values the pad copy wrote.
* K3 (save form): ``k3scalar_tmasave.cu`` with its x / y loads and the y store on 3-D maps [D][L j][L i] (coordinates
  (c, tok0 % Lp, tok0 / Lp): a 128-token tile never crosses a pair row because Lp is a multiple of 128); the store drops the pad tokens.
* gate backward / LN_in backward: ``wide_bwd.cu``'s ``gate_bwd_kernel`` / ``lnin_bwd_kernel`` with the dy / x loads and the dx store
  remapped from the padded flat row to the unpadded address (a pad token loads zeros, as the padded copy held, and its dx is dropped).

Every kernel source is the existing one with a text patch applied here, so no existing .cu file changes. The arithmetic is the padded
path's, element for element (the same grid, the same partial-sum order): outputs are bit-identical to the pad / cut copies.
"""
# history: docs/version_history/kernels.trimul_inproj.cuda.h100_b200style_unpad.md

import torch

from . import _h100_runtime as T
from . import h100_b200style_aux as A
from . import h100_wide_inference as BI

R = T.SOURCES / "b200style"


def _sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


# ------------------------------------------------------------------------------------------------------------------------ K3 (save)
def k3_source():
    src = (R / "k3scalar_tmasave.cu").read_text()
    src = _sub(src, "mw_b200style_k3_scalar_tmasave", "mw_unpad_k3_save")
    src = _sub(
        src,
        "tma_load_2d(a, &p.xa, full + s, kc * 64, tok0);",
        "tma_load_3d(a, &p.xa, full + s, kc * 64, tok0 % p.L, tok0 / p.L);",
    )
    src = _sub(
        src,
        "tma_load_2d(xbuf + w * XBYTES + j * 8192, &p.xm, xfull + w, cb * BN + 64 * j, tok0);",
        "tma_load_3d(xbuf + w * XBYTES + j * 8192, &p.xm, xfull + w, cb * BN + 64 * j, tok0 % p.L, tok0 / p.L);",
    )
    src = _sub(
        src,
        "tma_store_2d(&p.ym, xbuf + w * XBYTES + j * 8192, cb * BN + 64 * j, tok0);",
        "tma_store_3d(&p.ym, xbuf + w * XBYTES + j * 8192, cb * BN + 64 * j, tok0 % p.L, tok0 / p.L);",
    )
    return "__device__ void mw_unpad_k3_save_unit() {}\n" + src


@T.device_cache
def k3_save_kernel(d, h, cfg):
    bn, stages = cfg
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        f"-I{_headers()}",
        f"-I{T.SOURCES / 'wide_forward'}",
        f"-DWIDTH={d}",
        f"-DHIDDEN={h}",
        f"-DBLOCKN={bn}",
        f"-DSTAGES={stages}",
        "-DGFOLD=1",
        "-DTMN_SIGMOID_TANH=1",
        "-DMW_MINB=1",
        "-DMW_K1_STREAM=1",
    ]
    kernel = T.load_unit(str(T.compile_text(k3_source(), flags)), "unpad_k3").kernel("mw_unpad_k3_save")
    smem = BI._k3_smem(d, bn, stages)
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def _headers():
    from . import h100_b200style as K

    return K._headers()


# ------------------------------------------------------------------------------------------------------- gate / LN_in backward rows
_HELPER = r"""
__device__ __forceinline__ uint4 mw_ldu(const __nv_bfloat16* p, int row, int Lp, int Lr, int G8, int q) {
  const int ri = row / Lp, rj = row - ri * Lp;
  if (ri < Lr && rj < Lr) return reinterpret_cast<const uint4*>(p)[((size_t)ri * Lr + rj) * G8 + q];
  return make_uint4(0u, 0u, 0u, 0u);
}
constexpr int GB_BLOCKS = 148 * 15;"""

_STRUCTS = r"""
using bf = __nv_bfloat16;
struct GateU { const bf *dy,*pv,*gv,*ds; const float *vec,*mu,*rs;
  bf *dpr,*dg; float *s1,*s2,*part; int ldg,M,L,Lr; };
struct InU { const bf *dxn,*x,*dy; const float *mu,*rs,*gi;
  bf *dx; float *part; int M,L,Lr,pad; };
struct SumU { const float *part; float *out; int R,C; };
extern "C" __global__ void mw_unpad_colsum(const SumU p) {
  wbwd::colsum_kernel(p.part,p.out,p.R,p.C);
}
extern "C" __global__ void mw_unpad_gate_256(const GateU p) {
  wbwd::gate_bwd_kernel<256, true>(p.dy,p.pv,p.gv,p.ds,p.vec,p.mu,p.rs,p.dpr,p.dg,p.ldg,p.s1,p.s2,p.part,p.M,p.L,p.Lr);
}
extern "C" __global__ void mw_unpad_lnin_256(const InU p) {
  wbwd::lnin_bwd_kernel<256>(p.dxn,p.x,p.dy,p.mu,p.rs,p.gi,p.dx,p.part,p.M,p.L,p.Lr);
}
"""


def rows_source():
    aux = A._device_source("wide_aux.cu", "wide")
    bwd = A._device_source("wide_bwd.cu", "wbwd")
    bwd = _sub(bwd, "constexpr int GB_BLOCKS = 148 * 15;", _HELPER)
    # gate backward: dy read through the unpadded map
    bwd = _sub(bwd, "float* __restrict__ part, int M, int L) {", "float* __restrict__ part, int M, int L, int Lr) {")
    bwd = _sub(
        bwd,
        "unpack8(reinterpret_cast<const uint4*>(dy)[e], fy);",
        "unpack8(mw_ldu(dy, row, L, Lr, G8, (int)(e % G8)), fy);",
    )
    # LN_in backward: x / dy read and dx written through the unpadded map
    bwd = _sub(bwd, "__nv_bfloat16* __restrict__ dx, float* __restrict__ part, int M) {", "__nv_bfloat16* __restrict__ dx, float* __restrict__ part, int M, int Lp, int Lr) {")
    bwd = _sub(bwd, "vx[r][it] = reinterpret_cast<const uint4*>(x)[e];", "vx[r][it] = mw_ldu(x, row, Lp, Lr, G8, q);")
    bwd = _sub(bwd, "vy[r][it] = reinterpret_cast<const uint4*>(dy)[e];", "vy[r][it] = mw_ldu(dy, row, Lp, Lr, G8, q);")
    bwd = _sub(
        bwd,
        "reinterpret_cast<uint4*>(dx)[(size_t)row * G8 + q] = pack8(o);",
        "{ const int ri = row / Lp, rj = row - ri * Lp; if (ri < Lr && rj < Lr) reinterpret_cast<uint4*>(dx)[((size_t)ri * Lr + rj) * G8 + q] = pack8(o); }",
    )
    body = "#include <stdint.h>\n" + aux + "\n" + bwd + _STRUCTS
    return body.replace("__global__ void", "__global__ void __launch_bounds__(256)")


@T.device_cache
def _unit():
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo"]
    return T.load_unit(str(T.compile_text("__device__ void mw_unpad_rows_unit() {}\n" + rows_source(), flags)), "unpad_rows")


def _launch(name, grid, fields):
    _unit().kernel(name).launch(grid, (256, 1, 1), [T._launch_module().Struct(fields)])


def gate_bwd(dy, pv, gv, ds, vec, mu, rs, dpr, dg, s1, s2, dgb, n, length, wgrad=True):
    """``DriverAux.gate_bwd`` with dy the UNPADDED [L L, D] gradient: dpr / dg / s1 / s2 stay on the padded token rows [m, .] (m = R n)."""
    m, d = dpr.shape
    s1.zero_()
    s2.zero_()
    blocks = A.GATE_BLOCKS_SMALL if m < 384 * 384 else A.GATE_BLOCKS
    part = torch.empty((blocks * 2 * d,), device=dy.device, dtype=torch.float32)
    _launch("mw_unpad_gate_256", (blocks, 1, 1), [dy, pv, gv, ds, vec, mu, rs, dpr, dg, s1, s2, part, dg.stride(0), m, n, length])
    if wgrad:   # the per-channel sums are the LN_out affine / bias gradients only (no parameter requires grad: not made)
        _launch("mw_unpad_colsum", ((2 * d + 31) // 32, 1, 1), [part, dgb, blocks, 2 * d])


def lnin_bwd(dxn, x, dy, mu, rs, gi, dx, dgb, n, length, wgrad=True):
    """``DriverAux.lnin_bwd`` with x / dy / dx the UNPADDED [L L, D] tensors; dxn / mu / rs stay on the padded token rows [m, .]."""
    m, d = dxn.shape
    nb = min((m + 63) // 64, 148 * 4)
    part = torch.empty((nb * 2 * d,), device=x.device, dtype=torch.float32)
    _launch("mw_unpad_lnin_256", (nb, 1, 1), [dxn, x, dy, mu, rs, gi, dx, part, m, n, length, 0])
    if wgrad:
        _launch("mw_unpad_colsum", ((2 * d + 31) // 32, 1, 1), [part, dgb, nb, 2 * d])


# ---------------------------------------------------------------------------------------------- dead-pad-token rows (frozen, no wgrad)
# The same kernels with the pad tokens that no live path reads skipped: key >= R (R = the pair rows of the planes, ``h100_b200style.unpad_rows``),
# i.e. outside the contraction's real [R, R] block. Their dpr / dg / dt / dx are never read (every kernel but the contraction is token-wise and the
# contraction reads the block), so they are not loaded, computed or stored; the per-channel sums (weight gradients) are not made. A SEPARATE unit
# (``_unit_skip``): the unit above, and every kernel in it, is unchanged.
_STRUCTS_SKIP = r"""
using bf = __nv_bfloat16;
struct GateS { const bf *dy,*pv,*gv,*ds; const float *vec,*mu,*rs;
  bf *dpr,*dg; float *s1,*s2,*part; int ldg,M,L,Lr,Rr; };
struct InS { const bf *dxn,*x,*dy; const float *mu,*rs,*gi;
  bf *dx; float *part; int M,L,Lr,Rr; };
struct OutS { const bf *dor,*tri; const float *mu,*rs,*s1,*s2,*go; bf *dt; float *part; int M,H,Lp,Rr; };
extern "C" __global__ void mw_unpad_lnout_skip(const OutS p) {
  wbwd::lnout_bwd_kernel(p.dor,p.tri,p.mu,p.rs,p.s1,p.s2,p.go,p.dt,p.part,p.M,p.H,p.Lp,p.Rr);
}
extern "C" __global__ void mw_unpad_gate_256_skip(const GateS p) {
  wbwd::gate_bwd_kernel<256, true>(p.dy,p.pv,p.gv,p.ds,p.vec,p.mu,p.rs,p.dpr,p.dg,p.ldg,p.s1,p.s2,p.part,p.M,p.L,p.Lr,p.Rr);
}
extern "C" __global__ void mw_unpad_lnin_256_skip(const InS p) {
  wbwd::lnin_bwd_kernel<256>(p.dxn,p.x,p.dy,p.mu,p.rs,p.gi,p.dx,p.part,p.M,p.L,p.Lr,p.Rr);
}
"""


def rows_source_skip():
    aux = A._device_source("wide_aux.cu", "wide")
    bwd = A._device_source("wide_bwd.cu", "wbwd")
    bwd = _sub(bwd, "constexpr int GB_BLOCKS = 148 * 15;", _HELPER)
    bwd = _sub(bwd, "float* __restrict__ part, int M, int L) {", "float* __restrict__ part, int M, int L, int Lr, int Rr) {")
    bwd = _sub(bwd, "    if (ok) {\n      float fy[8], fp[8], fg[8], fd[8];", "    if (ok && (row % L) < Rr) {\n      float fy[8], fp[8], fg[8], fd[8];")
    bwd = _sub(bwd, "unpack8(reinterpret_cast<const uint4*>(dy)[e], fy);", "unpack8(mw_ldu(dy, row, L, Lr, G8, (int)(e % G8)), fy);")
    bwd = _sub(bwd, "__nv_bfloat16* __restrict__ dx, float* __restrict__ part, int M) {", "__nv_bfloat16* __restrict__ dx, float* __restrict__ part, int M, int Lp, int Lr, int Rr) {")
    bwd = _sub(bwd, "vx[r][it] = reinterpret_cast<const uint4*>(x)[e];", "vx[r][it] = mw_ldu(x, row, Lp, Lr, G8, q);")
    bwd = _sub(bwd, "vy[r][it] = reinterpret_cast<const uint4*>(dy)[e];", "vy[r][it] = mw_ldu(dy, row, Lp, Lr, G8, q);")
    bwd = _sub(bwd, "vd[r][it] = reinterpret_cast<const uint4*>(dxn)[e];", "vd[r][it] = (row % Lp) >= Rr ? make_uint4(0u, 0u, 0u, 0u) : reinterpret_cast<const uint4*>(dxn)[e];")
    bwd = _sub(bwd, "float* __restrict__ dgb, int M, int H) {", "float* __restrict__ dgb, int M, int H, int Lp, int Rr) {")
    bwd = _sub(bwd, "    const size_t off = (size_t)c * M + tok;\n    float dv[8], tv[8], o[8];", "    if ((tok % Lp) >= Rr) continue;\n    const size_t off = (size_t)c * M + tok;\n    float dv[8], tv[8], o[8];")
    bwd = _sub(
        bwd,
        "reinterpret_cast<uint4*>(dx)[(size_t)row * G8 + q] = pack8(o);",
        "{ const int ri = row / Lp, rj = row - ri * Lp; if (ri < Lr && rj < Lr) reinterpret_cast<uint4*>(dx)[((size_t)ri * Lr + rj) * G8 + q] = pack8(o); }",
    )
    body = "#include <stdint.h>\n" + aux + "\n" + bwd + _STRUCTS_SKIP
    return body.replace("__global__ void", "__global__ void __launch_bounds__(256)")


@T.device_cache
def _unit_skip():
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo"]
    return T.load_unit(str(T.compile_text("__device__ void mw_unpad_rows_skip_unit() {}\n" + rows_source_skip(), flags)), "unpad_rows_skip")


def _launch_skip(name, grid, fields):
    _unit_skip().kernel(name).launch(grid, (256, 1, 1), [T._launch_module().Struct(fields)])


def _rows(length):
    from .h100_b200style import unpad_rows

    return unpad_rows(length)


def gate_bwd_skip(dy, pv, gv, ds, vec, mu, rs, dpr, dg, s1, s2, n, length, zeroed=False):
    """``gate_bwd`` without the weight-gradient sums, dead pad tokens (key >= R) skipped. ``zeroed``: s1 / s2 already zero (one memset by the caller)."""
    m, d = dpr.shape
    if not zeroed:
        s1.zero_()
        s2.zero_()
    blocks = A.GATE_BLOCKS_SMALL if m < 384 * 384 else A.GATE_BLOCKS
    part = torch.empty((blocks * 2 * d,), device=dy.device, dtype=torch.float32)
    _launch_skip("mw_unpad_gate_256_skip", (blocks, 1, 1), [dy, pv, gv, ds, vec, mu, rs, dpr, dg, s1, s2, part, dg.stride(0), m, n, length, _rows(length)])


def lnin_bwd_skip(dxn, x, dy, mu, rs, gi, dx, n, length):
    """``lnin_bwd`` without the weight-gradient sums, the dxn of dead pad tokens not loaded."""
    m, d = dxn.shape
    nb = min((m + 63) // 64, 148 * 4)
    part = torch.empty((nb * 2 * d,), device=x.device, dtype=torch.float32)
    _launch_skip("mw_unpad_lnin_256_skip", (nb, 1, 1), [dxn, x, dy, mu, rs, gi, dx, part, m, n, length, _rows(length)])


def lnout_bwd_skip(dor, tri, mu, rs, s1, s2, go, dt, n, length):
    """``DriverAux.lnout_bwd`` without the channel sums (no colsum launch), dead pad tokens (key >= R) skipped."""
    h, m = tri.shape[0], tri.numel() // tri.shape[0]
    gx = m // 256
    part = torch.empty((gx * 2 * h,), device=tri.device, dtype=torch.float32)
    _launch_skip("mw_unpad_lnout_skip", (gx, h // 64, 1), [dor, tri, mu, rs, s1, s2, go, dt, part, m, h, n, _rows(length)])
