# SPDX-License-Identifier: Apache-2.0
# Carries modified fragments of tmn_kernels.cuh (Anthropic, uplifting-biomolecular-modeling) that it patches into the build source;
# see licenses/THIRD_PARTY_NOTICES.md.
"""The outgoing hidden != pair TriMul (RFD4-Proteina's release: pair 384, hidden 256) with PairReprUpdate's hadamard single-to-pair write
folded in (H100, sm_90a)::

    z1 = (z + pi[:, None, :, :] * pj[:, :, None, :]) * m_i m_j          pi, pj = pp[..., :384], pp[..., 384:]   (pp [B, N, 768] bf16)
    y  = z1 + TriMulOutgoing(z1)

Forward (eval and training): the unified-ring K1 (``h100_b200style_k1_uring``) reads z instead of z1. Its ring carries one more item per
tile, the [64 j][384] pi tile of the tile's columns (TMA); each consumer warp combines its z fragments with the pi fragments (ldmatrix
from the pi slot) and pj of its pair row (L2) into z1 = bf16(fma(pi, pj, z)) (the product of two bf16 values is exact in fp32: the
statement inductor compiles, one rounding), zero on a masked token, before the LayerNorm. The z1 fragments are written back into the z
slot (stmatrix: the inverse of the fragment load) and leave by one TMA store per warpgroup row: K3 and the backward read z1 as the plain
path does. Replaces the separate write kernel (read z, write z1) + K1's read of z1 by K1's read of z + write of z1.

Backward: the plain path's backward (``h100_b200style.backward``, rows form) with the LN_in backward replaced by a tile-owned variant
(CTA = 32 pair rows i x 32 columns j of one sample) that writes dz = dz1 m_i m_j instead of dz1 and reduces dpi[j] = sum_i dz pj[i],
dpj[i] = sum_j dz pi[j] (dz = the bf16-rounded dz1, masked) into fixed-order partials, which one small kernel sums into dpp [B, N, 768].
The LN_in arithmetic is ``mw_b200style_lnin_rows_384``'s, statement for statement (dz1 bitwise as the plain path's dx).
"""

import hashlib
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from foldjet_engine.kernels._compile import opaque
from foldjet_engine.kernels._grad_into import grad_slots
from foldjet_engine.kernels._device import num_sms
from . import _h100_runtime as T
from . import h100_b200style as K
from . import h100_b200style_k1_uring as U
from . import h100_uni_wide_inference as I
from ._h100_pack import cast_training_weights, owned_bf16_mask

D, H = 384, 256
#: backward: the dt GEMM + LN_out backward as one kernel (h100_b200style_dtl, the plain path's BWD_DTL) instead of cuBLAS dt + lnout_rows
PW_DTL = True
_NAMES = ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh")


def _sub(src, old, new, count=1):
    assert src.count(old) == count, (old, src.count(old))
    return src.replace(old, new)


_PW_HELPERS = r"""
}  // namespace sm90
#ifndef TMN_PW_WARPSTORE
#define TMN_PW_WARPSTORE 0   // 1: per-warp z1 stores (box [64][16][1], measured slower); 0: one per warpgroup row after a named barrier
#endif
#ifndef TMN_PW_PJPRE
#define TMN_PW_PJPRE 1       // pj loaded at the tile start, before the ring waits
#endif
#ifndef TMN_PW_DIAG
#define TMN_PW_DIAG 0   // measurement only: 1 no z1 store, 2 no pi / pj loads
#endif
struct K1ParamsPW : K1ParamsQ {
  CUtensorMap tm_pi;          // 3D pi = pp[..., :C_Z]: dims [C_Z][N (j)][B], strides [ps, N ps] bytes, box [64][64][1], SW128
  CUtensorMap tm_z1;          // 3D z1 store target, as tm_z
  const __nv_bfloat16* pj;    // pp + C_Z: row r (global pair row b N + i) at pj + r pstride
  int pstride;
};
template <> struct k1_has_wq<K1ParamsPW> { static constexpr bool value = true; };
namespace sm90 {
TMN_DEVI void mbar_arrive_cnt(uint64_t* bar, uint32_t cnt) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(smem_u32(bar)), "r"(cnt) : "memory");
}
// z1 = bf16(pi pj + z) per bf16 pair (exact fp32 product, one rounding), 0 on a masked token
TMN_DEVI uint32_t pw_mix(uint32_t z, uint32_t a, uint32_t b, bool keep) {
  const float lo = __fmaf_rn(bf16lo(a), bf16lo(b), bf16lo(z)), hi = __fmaf_rn(bf16hi(a), bf16hi(b), bf16hi(z));
  return keep ? pack_bf16(lo, hi) : 0u;
}
"""

_PW_PI_LOAD = r"""        } else if (q == G::NCWG) {                     // pair write: the tile's pi rows [64 j][C_Z] (shared by both warpgroups)
          const int tile = (int)blockIdx.x + (int)(w_iter / per_tile) * (int)gridDim.x;
          const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
          const int bb = p.rows > 0 ? i0 / p.N : 0;
#pragma unroll
          for (int kc = 0; kc < CZ / 64; ++kc) tma_load_3d(sW + s * SLOT_BYTES + kc * 8192, &p.tm_pi, barW_full + s, kc * 64, j0, bb);
        } else {
          if (TMN_K1_WDIAG) { if (mc_rank == 0)"""

_PW_COMBINE = r"""      load_frag_bf16<KS, 8192>(fa, sW_u + (wa % NSLOT) * SLOT_BYTES, 16 * wiw, lane);
      {   // pair write: z1 = (z + pi_j pj_i) m in the fragments, written back into the z slot, TMA-stored per warpgroup row
        const uint32_t wpi = w_iter + (uint32_t)G::NCWG;
        const uint32_t zs_u = sW_u + (wa % NSLOT) * SLOT_BYTES, ps_u = sW_u + (wpi % NSLOT) * SLOT_BYTES;
        const int mat = lane >> 3, frow = 16 * wiw + (lane & 7) + ((mat & 1) ? 8 : 0);
        const bool keepA = mA != 0.f, keepB = mB != 0.f;
        mbar_wait(barW_full + (wpi % NSLOT), (wpi / NSLOT) & 1u);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const uint32_t off = (uint32_t)((ks >> 2) * 8192) + swz128((uint32_t)frow, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2));
          uint32_t fp[4] = {0u, 0u, 0u, 0u};
#if TMN_PW_PJPRE
          const uint32_t qlo = pjv[2 * ks], qhi = pjv[2 * ks + 1];
          if ((TMN_PW_DIAG & 2) == 0) ldsm_x4(fp, ps_u + off);
#else
          const uint32_t* pjr = reinterpret_cast<const uint32_t*>(p.pj + (size_t)(i0 + cw) * (size_t)p.pstride) + (lane & 3);
          uint32_t qlo = 0u, qhi = 0u;
          if ((TMN_PW_DIAG & 2) == 0) { ldsm_x4(fp, ps_u + off); qlo = __ldg(pjr + 8 * ks); qhi = __ldg(pjr + 8 * ks + 4); }
#endif
          fa[ks][0] = pw_mix(fa[ks][0], fp[0], qlo, keepA); fa[ks][1] = pw_mix(fa[ks][1], fp[1], qlo, keepB);
          fa[ks][2] = pw_mix(fa[ks][2], fp[2], qhi, keepA); fa[ks][3] = pw_mix(fa[ks][3], fp[3], qhi, keepB);
          if ((TMN_PW_DIAG & 1) == 0) stsm_x4(zs_u + off, fa[ks][0], fa[ks][1], fa[ks][2], fa[ks][3]);
        }
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(barW_empty + (wpi % NSLOT));        // this warp's pi reads are done
#if TMN_PW_WARPSTORE   // each warp stores its own 16 token rows (box [64][16][1]): no warpgroup barrier
        if ((TMN_PW_DIAG & 1) == 0 && lane == 0) {
#pragma unroll
          for (int kc = 0; kc < CZ / 64; ++kc)
            tma_store_3d(&p.tm_z1, sW + (wa % NSLOT) * SLOT_BYTES + kc * 8192 + 16 * wiw * 128, kc * 64, jw + 16 * wiw, iw);
          tma_store_commit();
        }
#else
        if ((TMN_PW_DIAG & 1) == 0) named_bar_sync(bar_id, 128);         // the warpgroup's z1 row complete in its slot
        if ((TMN_PW_DIAG & 1) == 0 && st_elect) {
#pragma unroll
          for (int kc = 0; kc < CZ / 64; ++kc) tma_store_3d(&p.tm_z1, sW + (wa % NSLOT) * SLOT_BYTES + kc * 8192, kc * 64, jw, iw);
          tma_store_commit();
        }
#endif
      }
"""

_PW_PJ_OLD = "    const uint32_t wa = w_iter + (uint32_t)cw;           // this warpgroup's z row: ring item w_iter + cw\n"
_PW_PJ_NEW = (
    "#if TMN_PW_PJPRE   // pj of this warpgroup's pair row (L2), issued before the ring waits\n"
    "    uint32_t pjv[2 * KS];\n"
    "    { const uint32_t* pjr = reinterpret_cast<const uint32_t*>(p.pj + (size_t)(i0 + cw) * (size_t)p.pstride) + (lane & 3);\n"
    "#pragma unroll\n"
    "      for (int ks = 0; ks < KS; ++ks) { pjv[2 * ks] = __ldg(pjr + 8 * ks); pjv[2 * ks + 1] = __ldg(pjr + 8 * ks + 4); } }\n"
    "#endif\n" + _PW_PJ_OLD)

_PW_RELEASE_OLD = (
    "    { const uint32_t wo = w_iter + (uint32_t)(1 - cw); mbar_wait(barW_full + (wo % NSLOT), (wo / NSLOT) & 1u);\n"
    "      if (lane == 0) { mbar_arrive(barW_empty + (w_iter % NSLOT)); mbar_arrive(barW_empty + ((w_iter + 1) % NSLOT));\n"
    "        k1_arrive_peers(barW_empty + (w_iter % NSLOT), mc_rank); k1_arrive_peers(barW_empty + ((w_iter + 1) % NSLOT), mc_rank); } }\n"
    "    w_iter += G::NCWG;\n")
_PW_RELEASE_NEW = (
    "    // the other warpgroup's z row: released by this warp once it has landed; this warpgroup's own row: once its z1 store has read it\n"
    "    const uint32_t zown = wa % NSLOT;\n"
    "    { const uint32_t wo = w_iter + (uint32_t)(1 - cw); mbar_wait(barW_full + (wo % NSLOT), (wo / NSLOT) & 1u);\n"
    "      if (lane == 0) mbar_arrive(barW_empty + (wo % NSLOT)); }\n"
    "    w_iter += G::NCWG + 1;\n")
_PW_AFTER_LN_OLD = "      else st = LnStats{0.f, 1.f, 0.f, 1.f};\n    }\n"
_PW_AFTER_LN_NEW = (_PW_AFTER_LN_OLD
                    + "#if TMN_PW_WARPSTORE\n"
                    "    if (lane == 0) { tma_store_wait_read<0>(); mbar_arrive(barW_empty + zown); }   // this warp's z1 store has read its rows\n"
                    "#else\n"
                    "    if (st_elect) { tma_store_wait_read<0>(); mbar_arrive_cnt(barW_empty + zown, 4u); }   // the z1 store has read the slot\n"
                    "#endif\n"
                    "    if (K1OFF > 0 && cw == 1 && t_local == 0) mbar_wait(barGo, 0);   // start offset (after this tile's ring items are released)\n")


def _patch(src):
    src = _sub(src, "template <class G, bool HAS_MASK, int LNM, bool SAVE", _PW_HELPERS + "template <class G, bool HAS_MASK, int LNM, bool SAVE")
    src = _sub(src, "const uint32_t per_tile = (uint32_t)(G::NCWG + NBLK);", "const uint32_t per_tile = (uint32_t)(G::NCWG + 1 + NBLK);")
    src = _sub(src, "        } else {\n          if (TMN_K1_WDIAG) { if (mc_rank == 0)", _PW_PI_LOAD)
    src = _sub(src, "k1_load_weight_slot_mc<G>(p, sW + s * SLOT_BYTES, barW_full + s, 0, q - G::NCWG, mc_rank);",
               "k1_load_weight_slot_mc<G>(p, sW + s * SLOT_BYTES, barW_full + s, 0, q - G::NCWG - 1, mc_rank);")
    src = _sub(src, "  if (K1OFF > 0 && cw == 1 && n_iter > 0) mbar_wait(barGo, 0);", "  // (pair write: the start-offset wait sits after the first tile's ring releases)")
    src = _sub(src, "      load_frag_bf16<KS, 8192>(fa, sW_u + (wa % NSLOT) * SLOT_BYTES, 16 * wiw, lane);\n", _PW_COMBINE)
    src = _sub(src, _PW_RELEASE_OLD, _PW_RELEASE_NEW)
    src = _sub(src, _PW_AFTER_LN_OLD, _PW_AFTER_LN_NEW)
    src = _sub(src, _PW_PJ_OLD, _PW_PJ_NEW)
    src = _sub(src, "  k1_cluster_sync();   // no CTA leaves while a peer may still arrive on its barriers",
               "  if (TMN_PW_WARPSTORE && lane == 0) tma_store_wait_all();   // every warp's z1 stores complete\n"
               "  k1_cluster_sync();   // no CTA leaves while a peer may still arrive on its barriers")
    return src


@lru_cache(None)
def headers():
    from .h100_b200style_mskip import patch_k1

    base = U.headers(False)
    texts = {name: T.read_header(base / name) for name in _NAMES}
    texts["tmn_kernels.cuh"] = patch_k1(_patch(texts["tmn_kernels.cuh"]))   # + masked-row skipping (TMN_K1_SKIP builds)
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1_pairwrite_" + digest)
    for name, text in texts.items():
        T.publish_header(dest / name, text)
    return dest


#: the K1 tile (BI, BJ, NSLOT, SKCH, MINB, schedule) and warpgroup start offset: ``h100_b200style_k1_uring.CONFIG[(384, 256)]``
CFG, START_OFFSET = (2, 64, 4, 6, 1, 0), 1
#: z1 leaves K1 by per-warp TMA stores (TMN_PW_WARPSTORE) instead of one per warpgroup row
WARPSTORE = False   # measured: per-warp stores 486 us vs 440 us (one store per warpgroup row after a named barrier)


@T.device_cache
def _k1_kernel(cfg=CFG, off=START_OFFSET, extra=(), warpstore=WARPSTORE):
    a, b, slots, sk, mb, schedule = cfg
    name = "mw_b200style_k1_pairwrite"
    body = (
        '#include "tmn_kernels.cuh"\n'
        f"using C=tmn::K1Cfg<{D},{H},false,{a},{b},{slots},{sk},{schedule}>;\n"
        f'extern "C" __global__ __launch_bounds__(C::NTHR,C::MINB) __cluster_dims__(1,1,1) '
        f"void {name}(__grid_constant__ const tmn::K1ParamsPW p){{"
        f"tmn::sm90::k1_body<C,true,1,true,false,1,tmn::K1ParamsPW>(p);}}\n"
    )
    flags = [
        "-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo", f"-I{headers()}",
        f"-DMW_MINB={mb}", "-DMW_K1_STREAM=1", "-DTMN_MASK_TEMPLATE=1", "-DTMN_SIGMOID_TANH=1", "-DTMN_WSKIP=1",
        "-DTMN_K1_BULK_STORE=1", "-DTMN_K1_MC=1", "-DTMN_K1_URING=1", f"-DTMN_K1_START_OFFSET={off}", f"-DTMN_PW_WARPSTORE={int(warpstore)}", *extra,
    ]
    smem = slots * sk * 8192 + a * b // 64 * 4096 * 2 + 8 * D + ((2 + 2 * slots) * 8 + 127) // 128 * 128
    kernel = T.load_unit(str(T.compile_text(body, flags)), name[3:]).kernel(name)
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


def front(z, pp, z1, weights, token_mask, gi, bi, ab, xs, extra=(), warpstore=WARPSTORE, plan=None):
    """K1 on z with the pair write: planes ``ab``, LN_in statistics ``xs`` [M, 2] and z1 (written), as
    ``h100_b200style_k1_uring.front`` on z1. plan: masked-row skipping (masked row-pair tiles: zero planes, statistics and z1)."""
    if plan is not None:
        extra = (*extra, "-DTMN_K1_SKIP=1")
    if U.FOLD:   # the one-FMA gate (h100_b200style_k1_uring.FOLD)
        extra = (*extra, "-DTMN_K1_FOLD64=1")
    bsz, n, d = z.shape[0], z.shape[1], z.shape[-1]
    rows, h = bsz * n, ab.shape[0] // 2
    a, b, _, _, mb, _ = CFG
    kernel, smem = _k1_kernel(extra=tuple(extra), warpstore=warpstore)
    tj = n // b
    tiles = (rows // a) * tj
    M = T._launch_module()
    fields = [
        I._map(z, [64, b, 1], [d, n, rows], [d * 2, n * d * 2]),
        M.TensorMap(b"\0" * 128),
        I._map(ab, [64, 1, 32], [n, rows, 2 * h], [n * 2, rows * n * 2]),
        token_mask, gi, bi, ab, xs, None,
        n, n, tj, tiles, int(n % 8 == 0), n, 1, 1e-5, n * d, d, 1, 1,
        0 if rows == n else rows,
        *([0, plan, z1, None, None, 0] if plan is not None else []),   # K1Params stats_t + skip fields (TMN_K1_SKIP builds)
        *(I._map(w, [64, 32], [d, h], [d * 2]) for w in weights),
        I._map(pp, [64, b, 1], [d, n, bsz], [pp.shape[-1] * 2, n * pp.shape[-1] * 2]),
        I._map(z1, [64, 16 if warpstore else b, 1], [d, n, rows], [d * 2, n * d * 2]),
        pp[..., d:], pp.shape[-1],
    ]
    kernel.launch((min(tiles, mb * num_sms(z.device.index)), 1, 1), (128 * (a * b // 64 + 1), 1, 1), [M.Struct(fields)], smem)


# ------------------------------------------------------------------------------------------------------------ backward: LN_in + pair write
_BWD_SOURCE = r"""
#include <stdint.h>
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
namespace pw {
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// a row's 12 channels of this lane: [8 lane, 8 lane + 8) and [256 + 4 lane, 256 + 4 lane + 4) (h100_b200style_bwd_rows' layout)
struct V12 { uint4 a; uint2 b; };
__device__ __forceinline__ V12 ld12s(const bf* __restrict__ r, int lane) {   // streaming
  V12 v;
  v.a = __ldcs(reinterpret_cast<const uint4*>(r) + lane);
  v.b = __ldcs(reinterpret_cast<const uint2*>(r + 256) + lane);
  return v;
}
__device__ __forceinline__ V12 ld12(const bf* __restrict__ r, int lane) {
  V12 v;
  v.a = __ldg(reinterpret_cast<const uint4*>(r) + lane);
  v.b = __ldg(reinterpret_cast<const uint2*>(r + 256) + lane);
  return v;
}
__device__ __forceinline__ void unpack12(const V12& v, float (&f)[12]) {
  const uint32_t w[6] = {v.a.x, v.a.y, v.a.z, v.a.w, v.b.x, v.b.y};
#pragma unroll
  for (int j = 0; j < 6; ++j) { f[2 * j] = bf_lo(w[j]); f[2 * j + 1] = bf_hi(w[j]); }
}
__device__ __forceinline__ int chan(int lane, int j) { return j < 8 ? 8 * lane + j : 256 + 4 * lane + (j - 8); }
}  // namespace pw

// CTA = 32 pair rows i x 32 columns j of sample b (tile = blockIdx.x: jb fastest, then ib, then b); warp w owns rows i0 + w + 8 k (k < 4)
// and walks the 32 columns; per column the 4 tokens (i_k, j) are loaded together.
//   dz1 = dy + rs (g dxn - a - xhat b)                                (mw_b200style_lnin_rows_384's statement, bf16-rounded)
//   dz = dz1 m_i m_j (written);  dpj[i_k] += dz pi[j] (registers);  dpi[j] += sum_k dz pj[i_k] (shared memory, 8 warps in order)
// Partials: dpi_part [B][N / 32 (ib)][N][384], dpj_part [B][N][N / 32 (jb)][384], LN_in (dgamma, dbeta) per CTA: part [grid][768].
struct PwIn { const bf *dxn, *x, *dy; const float *xs, *gi; bf* dz; float* part; const bf* pp; const unsigned char* tok;
              float *dpi, *dpj; int N;
              int skip; };   // skip: masked-row skipping -- a masked pair row i writes dz = 0 without reading dxn / x / dy and adds nothing
constexpr int TI = 32, TJ = 32, RK = 4, JS = 4;
extern "C" __global__ void __launch_bounds__(256, 1) mw_pw_lnin_384(const PwIn p) {
  using namespace pw;
  extern __shared__ __align__(16) float smf[];
  float (*red)[JS][8][384] = reinterpret_cast<float (*)[JS][8][384]>(smf);   // [2]: dpi of JS columns per warp, double-buffered
  float (*cs)[8][384] = reinterpret_cast<float (*)[8][384]>(smf);             // [2]: aliases red after the last phase
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nj = p.N / TJ, ni = p.N / TI;
  const int jb = blockIdx.x % nj, ib = (blockIdx.x / nj) % ni, b = blockIdx.x / (nj * ni);
  const int i0 = ib * TI, j0 = jb * TJ;
  float gg[12], c0[12], c1[12], dpj[RK][12];
#pragma unroll
  for (int c = 0; c < 12; ++c) { gg[c] = p.gi[chan(lane, c)]; c0[c] = 0.f; c1[c] = 0.f; }
  V12 vpj[RK];
  float mi[RK];
#pragma unroll
  for (int k = 0; k < RK; ++k) {
    const int i = i0 + warp + 8 * k;
    vpj[k] = ld12(p.pp + (size_t)(b * p.N + i) * 768 + 384, lane);
    mi[k] = (float)p.tok[b * p.N + i];
#pragma unroll
    for (int c = 0; c < 12; ++c) dpj[k][c] = 0.f;
  }
  for (int jj = 0; jj < TJ; ++jj) {
    const int j = j0 + jj;
    const float mj = (float)p.tok[b * p.N + j];
    V12 vd[RK], vx[RK], vy[RK];
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      const size_t row = ((size_t)(b * p.N + i0 + warp + 8 * k)) * p.N + j;
      if (p.skip && mi[k] == 0.f) continue;
      vd[k] = ld12s(p.dxn + row * 384, lane); vx[k] = ld12s(p.x + row * 384, lane); vy[k] = ld12s(p.dy + row * 384, lane);
    }
    float fpi[12];
    { const V12 v = ld12(p.pp + (size_t)(b * p.N + j) * 768, lane); unpack12(v, fpi); }
    float dpi[12];
#pragma unroll
    for (int c = 0; c < 12; ++c) dpi[c] = 0.f;
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      const size_t row = ((size_t)(b * p.N + i0 + warp + 8 * k)) * p.N + j;
      if (p.skip && mi[k] == 0.f) {   // dz = dz1 m = 0 (the live path: bf16(dz1) * 0); dpi / dpj / LN_in partials: + 0
        bf* r = p.dz + row * 384;
        *(reinterpret_cast<uint4*>(r) + lane) = make_uint4(0u, 0u, 0u, 0u);
        *(reinterpret_cast<uint2*>(r + 256) + lane) = make_uint2(0u, 0u);
        continue;
      }
      const float2 st = reinterpret_cast<const float2*>(p.xs)[row];
      const float mu = st.x, rs = st.y;
      float fd[12], fx[12], fy[12], a = 0.f, bb = 0.f;
      unpack12(vd[k], fd); unpack12(vx[k], fx);
#pragma unroll
      for (int c = 0; c < 12; ++c) {
        const float xh = (fx[c] - mu) * rs, gd = gg[c] * fd[c];
        a += gd; bb = fmaf(gd, xh, bb);
        c0[c] = fmaf(fd[c], xh, c0[c]);
        c1[c] += fd[c];
      }
      a = warp_sum(a) * (1.f / 384); bb = warp_sum(bb) * (1.f / 384);
      unpack12(vy[k], fy);
      const float m = mi[k] * mj;
      float fq[12];
      unpack12(vpj[k], fq);
      uint32_t o[6];
#pragma unroll
      for (int c = 0; c < 12; c += 2) {
        const float o0 = fy[c] + rs * (gg[c] * fd[c] - a - (fx[c] - mu) * rs * bb);
        const float o1 = fy[c + 1] + rs * (gg[c + 1] * fd[c + 1] - a - (fx[c + 1] - mu) * rs * bb);
        const uint32_t w = pack(o0, o1);
        const float d0 = bf_lo(w) * m, d1 = bf_hi(w) * m;      // dz (exact: m is 0 or 1)
        o[c / 2] = pack(d0, d1);
        dpj[k][c] = fmaf(d0, fpi[c], dpj[k][c]); dpj[k][c + 1] = fmaf(d1, fpi[c + 1], dpj[k][c + 1]);
        dpi[c] = fmaf(d0, fq[c], dpi[c]); dpi[c + 1] = fmaf(d1, fq[c + 1], dpi[c + 1]);
      }
      bf* r = p.dz + row * 384;
      *(reinterpret_cast<uint4*>(r) + lane) = make_uint4(o[0], o[1], o[2], o[3]);
      *(reinterpret_cast<uint2*>(r + 256) + lane) = make_uint2(o[4], o[5]);
    }
    const int buf = (jj / JS) & 1, js = jj % JS;
#pragma unroll
    for (int c = 0; c < 12; ++c) red[buf][js][warp][chan(lane, c)] = dpi[c];
    if (js == JS - 1) {
      __syncthreads();
      for (int e = threadIdx.x; e < JS * 384; e += 256) {
        const int q = e / 384, c = e % 384;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[buf][q][w][c];
        p.dpi[(((size_t)b * ni + ib) * p.N + (j0 + jj - (JS - 1) + q)) * 384 + c] = s;
      }
    }
  }
#pragma unroll
  for (int k = 0; k < RK; ++k) {
    float* r = p.dpj + (((size_t)(b * p.N + i0 + warp + 8 * k)) * nj + jb) * 384;
#pragma unroll
    for (int c = 0; c < 12; ++c) r[chan(lane, c)] = dpj[k][c];
  }
  // LN_in (dgamma, dbeta) partials of the CTA (h100_b200style_bwd_rows. block_partials); cs aliases red: the last phase reduced first
  __syncthreads();
#pragma unroll
  for (int c = 0; c < 12; ++c) { cs[0][warp][chan(lane, c)] = c0[c]; cs[1][warp][chan(lane, c)] = c1[c]; }
  __syncthreads();
  for (int c = threadIdx.x; c < 384; c += blockDim.x) {
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { s0 += cs[0][w][c]; s1 += cs[1][w][c]; }
    p.part[(size_t)blockIdx.x * 768 + c] = s0;
    p.part[(size_t)blockIdx.x * 768 + 384 + c] = s1;
  }
}

// mw_pw_lnin_384 with the loads one column ahead: per warp a two-stage shared ring (cp.async, each lane copies exactly the bytes it
// reads back, the xs pairs aside) holds the column's dxn / x / dy rows, its pi row and the rows' (mu, rs); the arithmetic and the
// partials' order are mw_pw_lnin_384's (bitwise the same outputs). The old loop waited for a column's loads before its math and
// issued nothing during it (long scoreboard; 1 CTA / SM at 255 registers).
namespace pw {
constexpr int ROWB = 768, STG = (RK * 3 + 1) * ROWB + 64;   // per warp and stage: 12 rows, the pi row, 4 (mu, rs) pairs
constexpr int JSP = 2;                                      // dpi columns per reduction (red [2][JSP][8][384] fp32)
__device__ __forceinline__ void cp16(void* s, const void* g, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void cp8(void* s, const void* g, uint64_t pol) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_row(char* s, const bf* g, int lane, uint64_t pol) {
  cp16(s + 16 * lane, g + 8 * lane, pol);
  cp8(s + 512 + 8 * lane, g + 256 + 4 * lane, pol);
}
__device__ __forceinline__ V12 lds12(const char* s, int lane) {
  V12 v;
  v.a = *reinterpret_cast<const uint4*>(s + 16 * lane);
  v.b = *reinterpret_cast<const uint2*>(s + 512 + 8 * lane);
  return v;
}
}  // namespace pw
extern "C" __global__ void __launch_bounds__(256, 1) mw_pw_lnin_384p(const PwIn p) {
  using namespace pw;
  extern __shared__ __align__(16) float smf[];
  float (*red)[JSP][8][384] = reinterpret_cast<float (*)[JSP][8][384]>(smf);
  float (*cs)[8][384] = reinterpret_cast<float (*)[8][384]>(smf);
  char* ring = reinterpret_cast<char*>(smf) + 2 * JSP * 8 * 384 * 4;   // [2 stages][8 warps][STG]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nj = p.N / TJ, ni = p.N / TI;
  const int jb = blockIdx.x % nj, ib = (blockIdx.x / nj) % ni, b = blockIdx.x / (nj * ni);
  const int i0 = ib * TI, j0 = jb * TJ;
  uint64_t first, last;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(first));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(last));
  float gg[12], c0[12], c1[12], dpj[RK][12];
#pragma unroll
  for (int c = 0; c < 12; ++c) { gg[c] = p.gi[chan(lane, c)]; c0[c] = 0.f; c1[c] = 0.f; }
  V12 vpj[RK];
  float mi[RK];
#pragma unroll
  for (int k = 0; k < RK; ++k) {
    const int i = i0 + warp + 8 * k;
    vpj[k] = ld12(p.pp + (size_t)(b * p.N + i) * 768 + 384, lane);
    mi[k] = (float)p.tok[b * p.N + i];
#pragma unroll
    for (int c = 0; c < 12; ++c) dpj[k][c] = 0.f;
  }
  auto issue = [&](int jj) {
    char* st = ring + ((jj & 1) * 8 + warp) * STG;
    const int j = j0 + jj;
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      if (p.skip && mi[k] == 0.f) continue;
      const size_t row = ((size_t)(b * p.N + i0 + warp + 8 * k)) * p.N + j;
      cp_row(st + (3 * k + 0) * ROWB, p.dxn + row * 384, lane, first);
      cp_row(st + (3 * k + 1) * ROWB, p.x + row * 384, lane, first);
      cp_row(st + (3 * k + 2) * ROWB, p.dy + row * 384, lane, first);
      if (lane == k) cp8(st + 13 * ROWB + 8 * k, p.xs + 2 * row, first);
    }
    cp_row(st + 12 * ROWB, p.pp + (size_t)(b * p.N + j) * 768, lane, last);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  issue(0);
  for (int jj = 0; jj < TJ; ++jj) {
    const int j = j0 + jj;
    const float mj = (float)p.tok[b * p.N + j];
    if (jj + 1 < TJ) {
      issue(jj + 1);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncwarp();
    const char* st = ring + ((jj & 1) * 8 + warp) * STG;
    float fpi[12];
    { const V12 v = lds12(st + 12 * ROWB, lane); unpack12(v, fpi); }
    float dpi[12];
#pragma unroll
    for (int c = 0; c < 12; ++c) dpi[c] = 0.f;
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      const size_t row = ((size_t)(b * p.N + i0 + warp + 8 * k)) * p.N + j;
      if (p.skip && mi[k] == 0.f) {   // dz = dz1 m = 0 (the live path: bf16(dz1) * 0); dpi / dpj / LN_in partials: + 0
        bf* r = p.dz + row * 384;
        *(reinterpret_cast<uint4*>(r) + lane) = make_uint4(0u, 0u, 0u, 0u);
        *(reinterpret_cast<uint2*>(r + 256) + lane) = make_uint2(0u, 0u);
        continue;
      }
      const float2 sv = *reinterpret_cast<const float2*>(st + 13 * ROWB + 8 * k);
      const float mu = sv.x, rs = sv.y;
      float fd[12], fx[12], fy[12], a = 0.f, bb = 0.f;
      unpack12(lds12(st + (3 * k + 0) * ROWB, lane), fd); unpack12(lds12(st + (3 * k + 1) * ROWB, lane), fx);
#pragma unroll
      for (int c = 0; c < 12; ++c) {
        const float xh = (fx[c] - mu) * rs, gd = gg[c] * fd[c];
        a += gd; bb = fmaf(gd, xh, bb);
        c0[c] = fmaf(fd[c], xh, c0[c]);
        c1[c] += fd[c];
      }
      a = warp_sum(a) * (1.f / 384); bb = warp_sum(bb) * (1.f / 384);
      unpack12(lds12(st + (3 * k + 2) * ROWB, lane), fy);
      const float m = mi[k] * mj;
      float fq[12];
      unpack12(vpj[k], fq);
      uint32_t o[6];
#pragma unroll
      for (int c = 0; c < 12; c += 2) {
        const float o0 = fy[c] + rs * (gg[c] * fd[c] - a - (fx[c] - mu) * rs * bb);
        const float o1 = fy[c + 1] + rs * (gg[c + 1] * fd[c + 1] - a - (fx[c + 1] - mu) * rs * bb);
        const uint32_t w = pack(o0, o1);
        const float d0 = bf_lo(w) * m, d1 = bf_hi(w) * m;      // dz (exact: m is 0 or 1)
        o[c / 2] = pack(d0, d1);
        dpj[k][c] = fmaf(d0, fpi[c], dpj[k][c]); dpj[k][c + 1] = fmaf(d1, fpi[c + 1], dpj[k][c + 1]);
        dpi[c] = fmaf(d0, fq[c], dpi[c]); dpi[c + 1] = fmaf(d1, fq[c + 1], dpi[c + 1]);
      }
      bf* r = p.dz + row * 384;
      *(reinterpret_cast<uint4*>(r) + lane) = make_uint4(o[0], o[1], o[2], o[3]);
      *(reinterpret_cast<uint2*>(r + 256) + lane) = make_uint2(o[4], o[5]);
    }
    __syncwarp();   // the stage is refilled by the next iteration's issue (the (mu, rs) pairs are read across lanes)
    const int buf = (jj / JSP) & 1, js = jj % JSP;
#pragma unroll
    for (int c = 0; c < 12; ++c) red[buf][js][warp][chan(lane, c)] = dpi[c];
    if (js == JSP - 1) {
      __syncthreads();
      for (int e = threadIdx.x; e < JSP * 384; e += 256) {
        const int q = e / 384, c = e % 384;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[buf][q][w][c];
        p.dpi[(((size_t)b * ni + ib) * p.N + (j0 + jj - (JSP - 1) + q)) * 384 + c] = s;
      }
    }
  }
#pragma unroll
  for (int k = 0; k < RK; ++k) {
    float* r = p.dpj + (((size_t)(b * p.N + i0 + warp + 8 * k)) * nj + jb) * 384;
#pragma unroll
    for (int c = 0; c < 12; ++c) r[chan(lane, c)] = dpj[k][c];
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < 12; ++c) { cs[0][warp][chan(lane, c)] = c0[c]; cs[1][warp][chan(lane, c)] = c1[c]; }
  __syncthreads();
  for (int c = threadIdx.x; c < 384; c += blockDim.x) {
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { s0 += cs[0][w][c]; s1 += cs[1][w][c]; }
    p.part[(size_t)blockIdx.x * 768 + c] = s0;
    p.part[(size_t)blockIdx.x * 768 + 384 + c] = s1;
  }
}

// dpp [B N][768] bf16: (sum_ib dpi_part ; sum_jb dpj_part), fixed order
extern "C" __global__ void mw_pw_dpp(const float* __restrict__ dpi, const float* __restrict__ dpj, bf* __restrict__ dpp, int N, int rows) {
  const int idx = blockIdx.x * 256 + threadIdx.x;        // one bf16 pair
  if (idx >= rows * 384) return;
  const int r = idx / 384, c2 = 2 * (idx % 384), b = r / N, t = r % N;
  const int nb = N / 32;
  float s0 = 0.f, s1 = 0.f;
  if (c2 < 384) {
    for (int q = 0; q < nb; ++q) {
      const float2 v = *reinterpret_cast<const float2*>(dpi + (((size_t)b * nb + q) * N + t) * 384 + c2);
      s0 += v.x; s1 += v.y;
    }
  } else {
    for (int q = 0; q < nb; ++q) {
      const float2 v = *reinterpret_cast<const float2*>(dpj + ((size_t)r * nb + q) * 384 + (c2 - 384));
      s0 += v.x; s1 += v.y;
    }
  }
  reinterpret_cast<uint32_t*>(dpp)[idx] = pw::pack(s0, s1);
}
"""


@T.device_cache
def _bwd_unit():
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo"]
    return T.load_unit(str(T.compile_text(_BWD_SOURCE, flags)), "b200style_pairwrite_bwd")


BWD_SMEM = 2 * 4 * 8 * 384 * 4   # red [2][JS 4][8 warps][384] fp32
#: LN_in backward with its loads one column ahead (mw_pw_lnin_384p; bitwise mw_pw_lnin_384's outputs)
LNIN_PIPE = True
BWD_SMEM_PIPE = 2 * 2 * 8 * 384 * 4 + 2 * 8 * (13 * 768 + 64)   # red [2][JSP 2][8][384] fp32 + the [2][8 warps] load ring


def lnin_bwd(aux, dxn, x, dy, xs, gi, dz, dgb, pp, token_mask, dpp, skip=False):
    """LN_in backward of the pair-write TriMul: dz (= dz1 m), dpp, and (dgamma ; dbeta) into dgb [2 D]."""
    bsz, n = pp.shape[0], pp.shape[1]
    m = x.shape[0]
    assert x.shape[1] == D and m == bsz * n * n and n % 32 == 0 and xs.is_contiguous()
    nb = n // 32
    grid = bsz * nb * nb
    part = x.new_empty((grid * 2 * D,), dtype=torch.float32)
    dpi = x.new_empty((bsz * nb * n * D,), dtype=torch.float32)
    dpj = x.new_empty((bsz * n * nb * D,), dtype=torch.float32)
    M = T._launch_module()
    unit = _bwd_unit()
    name, smem = ("mw_pw_lnin_384p", BWD_SMEM_PIPE) if LNIN_PIPE else ("mw_pw_lnin_384", BWD_SMEM)
    k = unit.kernel(name)
    k.set_max_dynamic_smem(smem)
    k.launch((grid, 1, 1), (256, 1, 1), [M.Struct([dxn, x, dy, xs, gi, dz, part, pp, token_mask, dpi, dpj, n, int(skip)])], smem)
    aux.colsum(part, dgb, grid, 2 * D)
    unit.kernel("mw_pw_dpp").launch(((bsz * n * D + 255) // 256, 1, 1), (256, 1, 1), [dpi, dpj, dpp, n, bsz * n])


# ------------------------------------------------------------------------------------------------------------ forward / backward ops
def _run_forward(leaves, pp, mask, save, skip=0):
    skip, regen = skip & 1, bool(skip & 2) and save   # skip bit 1: P / G regenerated in the backward (K.REGEN_PG)
    z, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo = leaves
    bsz, n, d = z.shape[0], z.shape[1], z.shape[-1]
    rows, h = bsz * n, wp.shape[1]
    m = rows * n
    from . import h100_b200style_static as S

    with T.native_context(z.device):
        z1 = torch.empty_like(z)
        ab = z.new_empty((2 * h, rows, n))
        xs = z.new_empty((m, 2), dtype=torch.float32)
        vec = z.new_empty((4, d), dtype=torch.float32)
        mu = z.new_empty((m,), dtype=torch.float32) if save else None
        rs = torch.empty_like(mu) if save else None
        pv, gv = (z.new_empty((m, d)), z.new_empty((m, d))) if save and not regen else (None, None)   # regen: K3 skips the P / G stores
        plan = None
        if skip:   # masked-row skipping (h100_b200style_mskip)
            from .h100_b200style_mskip import plan as skip_plan

            plan = skip_plan(mask)
        front(z, pp, z1, (wl, wlg, wr, wrg), mask, gi, bi, ab, xs, plan=plan)
        gatef = regen and skip and K.GATE_FUSED   # the fused gate backward (h100_b200style_k3gate): t with the mean rows, K3OV_MUB
        if gatef:
            from .h100_b200style_k3gate import contract_out, mub
        tri = K._contract(ab, K._per_direction(h, 1), 1, out=contract_out(ab, h, rows, n) if gatef else None)
        wpf, wgf = torch.empty_like(wp), torch.empty_like(wg)
        K._aux().fold(wp, go, bo, wg, gi, bi, wpf, wgf, vec)
        y = T.take_output(z)
        cfg = S.PIPELINED[(d, h)]
        kernel, smem = S.pipelined_kernel(d, h, cfg, save, (("-DK3OV_SKIP=1",) if plan is not None else ()) + (("-DK3OV_FOLD=1",) if S.K3_FOLD and not save else ())
                                          + (("-DK3OV_MUB=1",) if gatef else ()))
        bn, _ = cfg
        fields = [
            I._map(tri, [64, 64], [m, h], [m * 2]),
            I._map(z1, [64, 128], [d, m], [d * 2]),
            I._map(wpf, [64, bn], [h, d], [h * 2]),
            I._map(wgf, [64, bn], [d, d], [d * 2]),
            I._map(z1, [64, 64], [d, m], [d * 2]),
            I._map(y, [64, 64], [d, m], [d * 2]),
            vec, xs, m, m // 128, None, pv, gv, mu, rs, n, *([mub(tri, h, m)] if gatef else []),
        ]
        if plan is not None:
            from .h100_b200style_mskip import k3_fields

            fields += k3_fields(plan, n, z1, y)
        kernel.launch((min(m // 128, num_sms(z.device.index)), 1, 1), (384, 1, 1), [T._launch_module().Struct(fields)], smem)
        return ([y, z1, ab, tri, xs, mu, rs, vec, *((wpf, wgf) if regen else (pv, gv))] + ([plan] if plan is not None else [])) if save else [y]


def _forward_fake(leaves, pp, mask, skip=0):
    z = leaves[0]
    h, d = leaves[6].shape[1], z.shape[-1]
    rows, n = z.shape[0] * z.shape[1], z.shape[1]
    m = rows * n
    f32 = torch.float32
    pg = [torch.empty_like(leaves[6]), torch.empty_like(leaves[5])] if skip & 2 else [z.new_empty((m, d)), z.new_empty((m, d))]   # regen: wpf, wgf
    return [torch.empty_like(z), torch.empty_like(z), z.new_empty((2 * h, rows, n)), z.new_empty((h, rows, n)), z.new_empty((m, 2), dtype=f32),
            z.new_empty((m,), dtype=f32), z.new_empty((m,), dtype=f32), z.new_empty((4, d), dtype=f32), *pg] + (
        [z.new_empty((2 + 3 * rows // 2,), dtype=torch.int32)] if skip & 1 else [])   # + the skip plan


@opaque(fake=_forward_fake, name="trimul_h100_pairwrite_forward")
def forward(leaves: list[torch.Tensor], pp: torch.Tensor, mask: torch.Tensor, skip: int = 0) -> list[torch.Tensor]:
    """Training forward: [y, z1, *saved activations]. skip: masked-row skipping (``trimul_pair_write``)."""
    return _run_forward(leaves, pp, mask, True, skip)


def _inference_fake(leaves, pp, mask, skip=0):
    return torch.empty_like(leaves[0])


@opaque(fake=_inference_fake, name="trimul_h100_pairwrite_inference")
def inference(leaves: list[torch.Tensor], pp: torch.Tensor, mask: torch.Tensor, skip: int = 0) -> torch.Tensor:
    """y = z1 + TriMulOutgoing(z1) without saving anything."""
    return _run_forward(leaves, pp, mask, False, skip)[0]


def _backward_fake(leaves, pp, mask, saved, dy, master_mask, into, into_mask, add_mask, skip=0):
    return [torch.empty_like(leaves[0]), torch.empty_like(pp),
            *(leaves[0].new_empty(0, dtype=torch.float32) if into_mask & (1 << i)
              else torch.empty_like(w, dtype=torch.float32 if master_mask & (1 << i) else torch.bfloat16) for i, w in enumerate(leaves[1:]))]


@opaque(fake=_backward_fake, name="trimul_h100_pairwrite_backward", mutates_args=("into",))
def backward(leaves: list[torch.Tensor], pp: torch.Tensor, mask: torch.Tensor, saved: list[torch.Tensor], dy: torch.Tensor,
             master_mask: int, into: list[torch.Tensor], into_mask: int, add_mask: int, skip: int = 0) -> list[torch.Tensor]:
    """[dz, dpp, *leaf gradients]: ``h100_b200style.backward``'s rows path (hidden != pair) with the pair-write LN_in backward."""
    from .b200_train import _contract_bwd
    from . import h100_b200style_bwd_rows as RW
    from . import h100_b200style_gemm as G

    z, wl, wlg, wr, wrg, wg, wp, gi, bi, go, bo = leaves
    x, ab, tri, xs, mu, rs, vec, pv, gv = saved[:9]
    n, d, h = z.shape[1], z.shape[-1], wp.shape[1]
    m, p = z.shape[0] * n * n, 2 * h
    with T.native_context(z.device):
        E = K._aux()
        workspace = (x.new_empty(G.WORKSPACE, dtype=torch.uint8)
                     if any(G._selection(d, h, n, role, m) is not None for role in ("dt", "dwp", "dw", "dxn")) else None)
        dy2 = dy.contiguous().view(m, d)
        dpr = x.new_empty((m, d))
        dcat = x.new_empty((m, 2 * p + d))
        s1, s2 = torch.empty_like(mu), torch.empty_like(mu)
        acc = x.new_empty((4 * d + 2 * h,), dtype=torch.float32)
        plan = None
        skip, regen = skip & 1, bool(skip & 2)
        if skip:   # masked-row skipping (h100_b200style_mskip): the forward's plan
            plan = saved[9]
        from . import h100_b200style_k3gate as KG

        fused = regen and skip and KG.has_rows(tri, h, m)   # the fused gate backward (K3 on z1 with the gate backward in its epilogue)
        if fused:
            KG.gate(x, tri, pv, gv, vec, xs, plan, n, dy2, dpr, dcat[:, 2 * p:], s1, s2)
        else:
            if regen:   # the saved P / G slots hold (wpf, wgf): regenerate P / G (K3 on z1), freed after the gate backward
                pv, gv = K.regen_pg(x, tri, pv, gv, vec, xs, plan, n)
            RW.gate_bwd(E, dy2, pv, gv, None, vec, mu, rs, dpr, dcat[:, 2 * p:], s1, s2, acc[: 2 * d], n, mask if skip else None)
        del pv, gv
        dt = torch.empty_like(tri)
        from . import h100_b200style_dtl as DL
        if PW_DTL and DL.serves(dpr, tri, wp):   # the dt GEMM with the LN_out backward in its epilogue (as the plain path, BWD_DTL)
            from .h100_b200style_mskip import SKIP_DTL
            DL.dt_lnout(E, wp, dpr, tri, mu, rs, s1, s2, go, dt, acc[4 * d:], *((plan, n) if plan is not None and SKIP_DTL else ()))
        else:
            RW.lnout_bwd(E, G.mm(wp.t(), dpr.t(), workspace, d, h, n, "dt"), tri, mu, rs, s1, s2, go, dt, acc[4 * d:])
        mwp = KG.dwp_ext(dpr, tri, h, m) if fused else G.mm(dpr.t(), tri.view(h, m).t(), workspace, d, h, n, "dwp", fp32=True)
        mwp_ld = mwp.shape[1] if fused else 0
        dpl = _contract_bwd(ab, dt, K._per_direction(h, 1), 1)
        wcat = RW.pack_cat(wl, wlg, wr, wrg, wg)
        w1 = wcat[: 2 * p]
        pm = owned_bf16_mask(mask, n, x.device, z.shape[0])
        xn = x.new_empty((m, d))
        if not K._front(x, w1, pm, gi, bi, ab, xs, dpl, dcat, xn=xn, plan=plan):
            E.ln_apply(x.view(m, d), xs[:, 0].contiguous(), xs[:, 1].contiguous(), gi, bi, xn)
        dw = G.mm(dcat.t(), xn, workspace, d, h, n, "dw", fp32=True)
        dxn = G.mm(dcat, wcat, workspace, d, h, n, "dxn", m=m)
        dz = T.take_input_grad(z)
        dpp = torch.empty_like(pp)
        lnin_bwd(E, dxn, x.view(m, d), dy2, xs, gi, dz.view(m, d), acc[2 * d: 4 * d], pp, mask, dpp, bool(skip))
        return [dz, dpp, *RW.grads_out(dw, mwp, acc, go, bo, master_mask, h, d, into, into_mask, add_mask, mwp_ld)]


class _Training(torch.autograd.Function):
    @staticmethod
    def forward(ctx, skip, mask, z, pp, *weights):
        ctx.skip = skip
        ctx.master_mask = sum(1 << i for i, w in enumerate(weights) if w.dtype == torch.float32)
        kernel_leaves = [z, *cast_training_weights(weights[:6]), *weights[6:]]
        y, *saved = forward(kernel_leaves, pp, mask, skip)
        kernel_leaves[0] = saved[0]   # z1 in z's place (only its shape is read): the caller's z is not kept alive
        ctx.save_for_backward(mask, pp, *kernel_leaves, *saved)
        ctx.params = weights
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        vals = ctx.saved_tensors
        mask, pp, leaves, saved = vals[0], vals[1], list(vals[2:13]), list(vals[13:])
        weights = ctx.params  # leaf gradients written / added into .grad by the gradient kernel where they take it (_grad_into)
        ctx.params = None
        into, into_mask, add_mask = grad_slots(weights, ctx.master_mask)
        grads = backward(leaves, pp, mask, saved, dy, ctx.master_mask, into, into_mask, add_mask, ctx.skip)
        return (None, None, grads[0], grads[1], *(None if into_mask & (1 << i) else g for i, g in enumerate(grads[2:])))


def serves(module, z, pp, mask):
    """The fused path: outgoing, pair 384 / hidden 256, bf16 z [B, N, N, 384] (N a multiple of 128), pp [B, N, 768] bf16, a bool token
    mask [B, N]; H100."""
    return (z.is_cuda and z.dtype == torch.bfloat16 and z.ndim == 4 and z.shape[1] == z.shape[2] and z.shape[-1] == D
            and getattr(module, "outgoing", False) and module.d_hidden == H and z.shape[1] % 128 == 0 and 128 <= z.shape[1]
            and z.shape[0] * z.shape[1] ** 2 < 2 ** 31
            and pp.dtype == torch.bfloat16 and tuple(pp.shape) == (z.shape[0], z.shape[1], 2 * D)
            and mask is not None and mask.dtype == torch.bool and tuple(mask.shape) == tuple(z.shape[:2])
            and module.ln_pair.eps == 1e-5 and module.ln_out.eps == 1e-5
            and not (module.training and getattr(module, "p_drop", 0.0) > 0)
            and torch.cuda.get_device_capability(z.device) == (9, 0))


def trimul_pair_write(module, z, pp, mask):
    """``module(z1, mask)`` (the engine TriangleMultiplication's residual form, outgoing) with z1 = (z + pi_j pj_i) m_i m_j computed
    inside K1: see the module docstring. ``serves`` must hold."""
    z, pp, mask = z.contiguous(), pp.contiguous(), mask.contiguous()
    weights = [module.to_left.weight, module.to_left_gate.weight, module.to_right.weight, module.to_right_gate.weight,
               module.to_gate.weight, module.to_out.weight, module.ln_pair.weight, module.ln_pair.bias, module.ln_out.weight,
               module.ln_out.bias]
    tok = mask.reshape(-1)
    # skip_masked_rows: the caller-set module flag (ln_out bias zero and frozen) -> exact masked-row tile skipping (h100_b200style_mskip)
    skip = int(bool(getattr(module, "skip_masked_rows", False)))
    if torch.is_grad_enabled() and (z.requires_grad or pp.requires_grad or any(w.requires_grad for w in weights)):
        # bit 1: P / G not kept, regenerated in the backward (h100_b200style.REGEN_PG)
        return _Training.apply(skip | (2 if (K.REGEN_PG or (K.GATE_FUSED and skip)) else 0), tok, z, pp, *weights)
    return inference([z, *cast_training_weights(weights[:6]), *weights[6:]], pp, tok, skip)
