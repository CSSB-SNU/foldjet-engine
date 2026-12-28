// PWA forward (inference), native 64-row design, sm_90a: valid at every N % 64 == 0 (64, 128, 192, ...), S % 4 == 0.
//   out[s,i,:] = msa[s,i,:] + sum_h (sigmoid(y[s,i,:] Wg_h^T) .* o_h[s,i,:]) Wo_h,   o_h[s,i,:] = sum_j w[h,i,j] v[h][j][s*C + :]
// The tile is 64 token rows x TWO s-pairs: one consumer warpgroup per s-pair (64 x 64 wgmma tiles, the whole epilogue in registers), both
// consumers share the W chunk (one 64 x 64 tile per j-chunk) and each reads its own v chunk.  There is no 128-row tile, no tail kind and no
// zero j-chunk: N / 64 row blocks x S / 4 s-pair couples tiles, dealt in s-couple-major order so the row blocks that run together read the
// same v from L2.  The arithmetic per output row is pwa_fwd3's (the same wgmma shapes and accumulation order): the output is bit-identical.
// An optional cluster of CS CTAs holds one row block and CS consecutive s-couples; rank 0 multicasts the W chunk.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>
#include "sm90_ptx.cuh"
#include "pwa_ln_rows.cuh"

namespace {
constexpr int H = 8, C = 32, D = 64, HC = H * C;
constexpr int BS = 2, BJ = 64, NB = BS * C;
constexpr int TILE = 64 * 64;                            // 8 KiB bf16 tile
constexpr int THREADS = 384;
constexpr int NST = 6;                                   // ring slots, one j-chunk each (6 x 24 KiB: deeper than 3 x 48 KiB, and no half-filled stage at an odd chunk count)
constexpr int JPS = 1;                                   // j-chunks per stage
constexpr int STG = JPS * 3 * TILE;                      // stage: [W | v consumer 0 | v consumer 1] = 24 KiB

namespace wg {
using csrc_sm90::wg::commit;
using csrc_sm90::wg::fence;
using csrc_sm90::wg::mma_m64n32k16_rs;
using csrc_sm90::wg::mma_m64n64k16_kmn;
using csrc_sm90::wg::mma_m64n64k16_rs;
using csrc_sm90::wg::proxy_fence;
using csrc_sm90::wg::reg_alloc;
using csrc_sm90::wg::reg_dealloc;
using csrc_sm90::wg::wait;
constexpr uint32_t SBO = 64;
__device__ __forceinline__ int off(int r, int kc) { return r * 64 + ((kc ^ (r & 7)) << 3); }
__device__ __forceinline__ uint64_t desc(const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  uint64_t d = static_cast<uint64_t>((a >> 4) & 0x3FFFull);
  d |= (static_cast<uint64_t>(1) << 16);
  d |= (static_cast<uint64_t>(SBO) << 32);
  d |= (static_cast<uint64_t>(1) << 62);
  return d;
}
__device__ __forceinline__ uint64_t desc_mn(const void* p) { return desc(p); }
__device__ __forceinline__ int off64(int r, int kc) { return r * 32 + ((kc ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ uint64_t desc64(const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  uint64_t d = static_cast<uint64_t>((a >> 4) & 0x3FFFull);
  d |= (static_cast<uint64_t>(1) << 16);
  d |= (static_cast<uint64_t>(32) << 32);
  d |= (static_cast<uint64_t>(2) << 62);
  return d;
}
}  // namespace wg

namespace tma {
using csrc_sm90::tma::arrive;
using csrc_sm90::tma::arrive_remote;
using csrc_sm90::tma::bar_init;
using csrc_sm90::tma::bar_init_fence;
using csrc_sm90::tma::cluster_rank;
using csrc_sm90::tma::cluster_sync;
using csrc_sm90::tma::commit;
using csrc_sm90::tma::expect_tx;
using csrc_sm90::tma::load_2d;
using csrc_sm90::tma::load_2d_mc;
using csrc_sm90::tma::sa;
using csrc_sm90::tma::store_2d;
using csrc_sm90::tma::wait;
using csrc_sm90::tma::wait_all;
using csrc_sm90::tma::wait_cluster;
using csrc_sm90::tma::wait_read;
__device__ __forceinline__ int sw128(int row, int col64) { return row * 64 + (((col64 >> 3) ^ (row & 7)) << 3) + (col64 & 7); }
}  // namespace tma

__device__ __forceinline__ uint32_t pack2(float a, float b) {
  const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&h);
}

// smem (bf16 elements from a 1 KiB-aligned base)
struct SMX {
  static constexpr int SRING = 0;                                   // [NST][STG]
  static constexpr int SWG = SRING + NST * STG;                     // [2 step parity][32*64] Wg_h
  static constexpr int SWO = SWG + 2 * 32 * 64;                     // [2 step parity][64*32] Wo_h (64B swizzle)
  static constexpr int SOUT = SWO + 2 * 64 * 32;                    // [2 consumers][2 s][TILE] output staging (residual in, sum out)
  static constexpr int SEND = SOUT + 4 * TILE;
  static constexpr int NBAR = 3 * NST + 2 + 2 + 2;                  // full, empty, emptyW, fullW[2], wfree[2], resB[2]
  static constexpr int BYTES = SEND * 2 + NBAR * 8 + 16 + 1024;
};

// tiles of a cluster in order: t -> (s-couple group g = t / NIB, row block ib = t % NIB); this CTA's s-couple is g * cs + rank
struct Sched {
  int NIB, ntile, ncl;
  // tile t of a cluster -> this CTA's first s-pair (ROW: the one s-pair; PAIR: sp, sp + 1) and first row block (ROW: ib, ib + 1 for the two consumers)
  template <int CS, int ROW>
  __device__ __forceinline__ void at(int t, int rank, int& sp, int& ib) const {
    if (ROW) { const int npr = NIB / 2; sp = (t / npr) * CS + rank; ib = 2 * (t % npr); }
    else { sp = 2 * ((t / NIB) * CS + rank); ib = t % NIB; }
  }
};

template <int CS, int ROW, bool LNY>
__global__ void __launch_bounds__(THREADS, 1) pwa_fwd64_kernel(int N, int S, Sched sch,
    const __grid_constant__ CUtensorMap wmap,    // w16 [H*N][N]        box (64 j, 128 i) (ROW) / (64 j, 64 i)
    const __grid_constant__ CUtensorMap vmap,    // vhm [H*N][S*C]      box (64 (s,c), 64 j)
    const __nv_bfloat16* __restrict__ Yg,        // y   [S*N][D]        (read as RS fragments); LNY: msa itself, normalised in the fragments (pwa_ln_rows.cuh)
    const LnRows ln,
    const __grid_constant__ CUtensorMap rmap,    // msa [S*N][D]        box (64, 64)
    const __grid_constant__ CUtensorMap gmap,    // wg  [HC][D]         box (64, 32)
    const __grid_constant__ CUtensorMap omap_w,  // wo  [D][HC]         box (32, 64), 64B swizzle
    const __grid_constant__ CUtensorMap outmap) { // out [S*N][D]       box (64, 64)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  unsigned char* smb = smem_raw + ((1024u - (sbase & 1023u)) & 1023u);
  __nv_bfloat16* sm = reinterpret_cast<__nv_bfloat16*>(smb);
  using L = SMX;
  __nv_bfloat16* sRing = sm + L::SRING;
  __nv_bfloat16* sWGb = sm + L::SWG;
  __nv_bfloat16* sWOb = sm + L::SWO;
  __nv_bfloat16* sOUTb = sm + L::SOUT;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smb + L::SEND * 2);
  uint64_t* full = bars;                 // [NST]
  uint64_t* empty = full + NST;          // [NST], count 8 (the local consumer warps)
  uint64_t* emptyW = empty + NST;        // [NST], count 2 * CS (every consumer warpgroup of the cluster), used on rank 0 only
  uint64_t* fullW = emptyW + NST;        // [2] step parity
  uint64_t* wfree = fullW + 2;           // [2], count 2
  uint64_t* resB = wfree + 2;            // [2] per consumer: residual tiles landed
  const int tid = threadIdx.x, lane = tid & 31;
  const int NCH = N / 64;                                        // j-chunks per head
  const int NSPH = (NCH + JPS - 1) / JPS;                        // stages per head (the last holds one chunk when NCH is odd)
  const uint32_t rank = CS > 1 ? tma::cluster_rank() : 0;
  const int cid = blockIdx.x / CS, ncl = sch.ncl;

  if (tid == 0) {
    for (int i = 0; i < NST; ++i) { tma::bar_init(full + i, 1); tma::bar_init(empty + i, 8); tma::bar_init(emptyW + i, 2 * CS); }
    for (int i = 0; i < 2; ++i) { tma::bar_init(fullW + i, 1); tma::bar_init(wfree + i, 2); tma::bar_init(resB + i, 1); }
    tma::bar_init_fence();
    wg::proxy_fence();
  }
  __syncthreads();
  if (CS > 1) tma::cluster_sync();

  if (tid >= 256) {
    // ===================== producer: one issuing thread per ring SLOT =====================
    // producer warp pw owns the slots st with st % 4 == pw (the uses of a slot stay in order on one thread)
    wg::reg_dealloc();
    const int pw = (tid - 256) >> 5;
    if (lane == 0 && pw < NST) {
      int gs = 0, gh = 0;
      for (int t = cid; t < sch.ntile; t += ncl) {
        int sp, ib;
        sch.at<CS, ROW>(t, (int)rank, sp, ib);
        const int i0 = ib * 64;
        for (int k = 0; k < H; ++k, ++gh) {
          const int hb = gh & 1;
          if (pw == 0) {
            if (gh >= 2) tma::wait(wfree + hb, ((gh >> 1) - 1) & 1);
            tma::expect_tx(fullW + hb, (32 * 64 + 64 * 32) * 2);
            tma::load_2d(&gmap, tma::sa(sWGb + hb * 32 * 64), fullW + hb, 0, k * C);
            tma::load_2d(&omap_w, tma::sa(sWOb + hb * 64 * 32), fullW + hb, k * C, 0);
          }
          for (int js = 0; js < NSPH; ++js, ++gs) {
            const int st = gs % NST;
            if ((st & 3) != pw) continue;
            __nv_bfloat16* stg = sRing + st * STG;
            if (gs >= NST) tma::wait(empty + st, ((gs / NST) - 1) & 1);
            const int nq = min(JPS, NCH - js * JPS);
            tma::expect_tx(full + st, nq * 3 * TILE * 2);          // W (multicast from rank 0) + 2 v; tx may go transiently negative
            if (CS > 1 && rank == 0 && gs >= NST) tma::wait_cluster(emptyW + st, ((gs / NST) - 1) & 1);
            for (int q = 0; q < nq; ++q) {
              const int jc = js * JPS + q;
              __nv_bfloat16* chunk = stg + q * 3 * TILE;
              if (CS == 1) tma::load_2d(&wmap, tma::sa(chunk), full + st, jc * BJ, k * N + i0);
              else if (rank == 0) tma::load_2d_mc(&wmap, tma::sa(chunk), full + st, jc * BJ, k * N + i0, (uint16_t)((1u << CS) - 1));
              if (ROW) tma::load_2d(&vmap, tma::sa(chunk + 2 * TILE), full + st, sp * NB, k * N + jc * BJ);
              else {
                tma::load_2d(&vmap, tma::sa(chunk + TILE), full + st, sp * NB, k * N + jc * BJ);
                tma::load_2d(&vmap, tma::sa(chunk + 2 * TILE), full + st, (sp + 1) * NB, k * N + jc * BJ);
              }
            }
          }
        }
      }
    }
  } else {
  // ===================== consumer c: the s-pair sp + c of the tile =====================
  wg::reg_alloc();
  const int c = tid >> 7, wtid = tid & 127, wl = wtid >> 5;
  auto wg_sync = [&]() { asm volatile("bar.sync %0, 128;\n" :: "r"(1 + c) : "memory"); };
  const int r_acc = wl * 16 + (lane >> 2);
  auto release = [&](int gg) {
    if (lane == 0) tma::arrive(empty + (gg % NST));
    if (CS > 1 && wtid == 0) tma::arrive_remote(emptyW + (gg % NST), 0);
  };
  __nv_bfloat16* sOUT = sOUTb + c * 2 * TILE;
  float oacc[32], gacc0[16], gacc1[16], out0[32], out1[32];
  uint32_t yf[2][16];
  const int cq = (lane & 3) * 2;
  auto geom = [&](int t, int& s0, int& i0) {
    int sp, ib;
    sch.at<CS, ROW>(t, (int)rank, sp, ib);
    s0 = (ROW ? sp : sp + c) * BS;
    i0 = (ROW ? ib + c : ib) * 64;
  };
  auto load_y = [&](int t) {
    if (t >= sch.ntile) return;
    int s0, i0;
    geom(t, s0, i0);
#pragma unroll
    for (int si = 0; si < BS; ++si) {
      const uint32_t* base = reinterpret_cast<const uint32_t*>(Yg + ((long)(s0 + si) * N + i0) * D);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        yf[si][ks * 4 + 0] = __ldg(base + (r_acc * D + ks * 16 + cq) / 2);
        yf[si][ks * 4 + 1] = __ldg(base + ((r_acc + 8) * D + ks * 16 + cq) / 2);
        yf[si][ks * 4 + 2] = __ldg(base + (r_acc * D + ks * 16 + 8 + cq) / 2);
        yf[si][ks * 4 + 3] = __ldg(base + ((r_acc + 8) * D + ks * 16 + 8 + cq) / 2);
      }
    }
  };
  int gs = 0, gh = 0, nres = 0;
  load_y(cid);
  for (int t = cid; t < sch.ntile; t += ncl) {
    int s0, i0;
    geom(t, s0, i0);
    if (LNY) { ln_rows_frag(yf[0], ln, cq); ln_rows_frag(yf[1], ln, cq); }   // the rows load_y prefetched
#pragma unroll
    for (int q = 0; q < 32; ++q) { out0[q] = 0.f; out1[q] = 0.f; }
    for (int k = 0; k < H; ++k, ++gh) {
      const int hb = gh & 1;
      if (k == H / 2 && wtid == 0) {                                // residual tiles into the output staging
        tma::wait_read<0>();                                         // the previous tile's out store has read it
        tma::expect_tx(resB + c, 2 * TILE * 2);
        for (int si = 0; si < BS; ++si) tma::load_2d(&rmap, tma::sa(sOUT + si * TILE), resB + c, 0, (s0 + si) * N + i0);
      }
      tma::wait(fullW + hb, (gh >> 1) & 1);
      const __nv_bfloat16* wgt = sWGb + hb * 32 * 64;
      const __nv_bfloat16* wot = sWOb + hb * 64 * 32;
      wg::fence();
#pragma unroll
      for (int si = 0; si < BS; ++si)
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks)
          wg::mma_m64n32k16_rs(yf[si][ks * 4 + 0], yf[si][ks * 4 + 1], yf[si][ks * 4 + 2], yf[si][ks * 4 + 3], wg::desc(wgt + wg::off(0, ks * 2)), si == 0 ? gacc0 : gacc1, ks == 0 ? 0 : 1);
      wg::commit();
      // ---- contraction ----
      for (int js = 0; js < NSPH; ++js, ++gs) {
        const int st = gs % NST;
        tma::wait(full + st, (gs / NST) & 1);
        wg::fence();
        const __nv_bfloat16* base = sRing + st * STG;
        const int nq = min(JPS, NCH - js * JPS);
        for (int q = 0; q < nq; ++q) {
          const __nv_bfloat16* a = base + q * 3 * TILE + (ROW ? c * TILE : 0);
          const __nv_bfloat16* bv = base + q * 3 * TILE + (ROW ? 2 : 1 + c) * TILE;
#pragma unroll
          for (int ks = 0; ks < BJ / 16; ++ks)
            wg::mma_m64n64k16_kmn(wg::desc(a + wg::off(0, ks * 2)), wg::desc_mn(bv + ks * 16 * 64), oacc, (js == 0 && q == 0 && ks == 0) ? 0 : 1);
        }
        wg::commit();
        if (js > 0) { wg::wait<1>(); release(gs - 1); }
        if (js == 0 && k > 0) {
          wg::wait<1>();
          wg_sync();
          if (wtid == 0) tma::arrive(wfree + ((gh - 1) & 1));
        }
      }
      wg::wait<0>();
      release(gs - 1);
      // ---- gate, out-projection ----
      wg::fence();
#pragma unroll
      for (int si = 0; si < BS; ++si) {
        uint32_t af[8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float* o = oacc + (si * 4 + nt) * 4;
          const float* gg = (si == 0 ? gacc0 : gacc1) + nt * 4;
          const float u0 = o[0] / (1.f + __expf(-gg[0])), u1 = o[1] / (1.f + __expf(-gg[1]));
          const float u2 = o[2] / (1.f + __expf(-gg[2])), u3 = o[3] / (1.f + __expf(-gg[3]));
          af[nt * 2 + 0] = pack2(u0, u1);
          af[nt * 2 + 1] = pack2(u2, u3);
        }
        float* out = si == 0 ? out0 : out1;
        wg::mma_m64n64k16_rs(af[0], af[1], af[2], af[3], wg::desc64(wot + wg::off64(0, 0)), out, 1);
        wg::mma_m64n64k16_rs(af[4], af[5], af[6], af[7], wg::desc64(wot + wg::off64(0, 2)), out, 1);
      }
      wg::commit();
      if (k == H - 1) {
        wg::wait<0>();
        wg_sync();
        if (wtid == 0) tma::arrive(wfree + hb);
        load_y(t + ncl);
      }
    }
    wg::wait<0>();
    // ---- residual add and the output store ----
    tma::wait(resB + c, nres & 1);
    ++nres;
#pragma unroll
    for (int si = 0; si < BS; ++si) {
      float* out = si == 0 ? out0 : out1;
      __nv_bfloat16* so = sOUT + si * TILE;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int cc = nt * 8 + (lane & 3) * 2;
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(so + tma::sw128(r_acc, cc)));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(so + tma::sw128(r_acc + 8, cc)));
        const float u0 = __bfloat162float(__float2bfloat16(out[nt * 4 + 0])), u1 = __bfloat162float(__float2bfloat16(out[nt * 4 + 1]));
        const float u2 = __bfloat162float(__float2bfloat16(out[nt * 4 + 2])), u3 = __bfloat162float(__float2bfloat16(out[nt * 4 + 3]));
        *reinterpret_cast<uint32_t*>(so + tma::sw128(r_acc, cc)) = pack2(lo.x + u0, lo.y + u1);
        *reinterpret_cast<uint32_t*>(so + tma::sw128(r_acc + 8, cc)) = pack2(hi.x + u2, hi.y + u3);
      }
    }
    wg::proxy_fence();
    wg_sync();
    if (wtid == 0) {
      for (int si = 0; si < BS; ++si) tma::store_2d(&outmap, tma::sa(sOUT + si * TILE), 0, (s0 + si) * N + i0);
      tma::commit();
    }
  }
  if (wtid == 0) tma::wait_all();
  }
  if (CS > 1) tma::cluster_sync();
}

PFN_cuTensorMapEncodeTiled_v12000 tma_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr;
#if CUDART_VERSION >= 12050
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr));
#else
    C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr));
#endif
    TORCH_CHECK(p != nullptr && qr == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap map2d(void* base, long rows, long cols, int box_cols, int box_rows, CUtensorMapSwizzle sw, const char* what) {
  alignas(64) CUtensorMap m{};
  uint64_t gdim[2] = {(uint64_t)cols, (uint64_t)rows};
  uint64_t gstride[1] = {(uint64_t)cols * 2};
  uint32_t bdim[2] = {(uint32_t)box_cols, (uint32_t)box_rows};
  uint32_t estride[2] = {1, 1};
  CUresult r = tma_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, gdim, gstride, bdim, estride,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(", what, ") failed: ", (int)r);
  return m;
}
}  // namespace

template <int CS, int ROW, bool LNY>
void launch64_t(int N, int S, const Sched& sch, int grid, const CUtensorMap& wmap, const CUtensorMap& vmap, const __nv_bfloat16* ymap, const LnRows& ln,
              const CUtensorMap& rmap, const CUtensorMap& gmap, const CUtensorMap& omap_w, const CUtensorMap& outmap) {
  constexpr int BYTES = SMX::BYTES;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(pwa_fwd64_kernel<CS, ROW, LNY>, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = BYTES; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pwa_fwd64_kernel<CS, ROW, LNY>, N, S, sch, wmap, vmap, ymap, ln, rmap, gmap, omap_w, outmap));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int CS, int ROW, class... A>
void launch64(int N, int S, const Sched& sch, int grid, const CUtensorMap& wmap, const CUtensorMap& vmap, const __nv_bfloat16* ymap, const LnRows& ln, const A&... a) {
  if (ln.w != nullptr) launch64_t<CS, ROW, true>(N, S, sch, grid, wmap, vmap, ymap, ln, a...);
  else launch64_t<CS, ROW, false>(N, S, sch, grid, wmap, vmap, ymap, ln, a...);
}

// cs: cluster size (1 or 2); S / 4 must be a multiple of cs
torch::Tensor pwa_fwd64(torch::Tensor w16, torch::Tensor vhm, torch::Tensor y, torch::Tensor wgw, torch::Tensor wow, torch::Tensor msa, int64_t cs, int64_t max_clusters, bool row_mode, c10::optional<torch::Tensor> lnw, c10::optional<torch::Tensor> lnb, double eps) {
  TORCH_CHECK(w16.is_cuda() && w16.scalar_type() == torch::kBFloat16 && w16.is_contiguous() && w16.dim() == 3 && w16.size(0) == H, "w16: [H, N, N] bf16");
  const int N = (int)w16.size(1);
  TORCH_CHECK(N % 64 == 0 && N >= 64, "N must be a multiple of 64");
  TORCH_CHECK(vhm.is_contiguous() && vhm.dim() == 3 && vhm.size(0) == H && vhm.size(1) == N && vhm.size(2) % C == 0, "vhm: [H, N, S*C]");
  const int S = (int)(vhm.size(2) / C);
  TORCH_CHECK(S % (2 * BS) == 0, "S must be a multiple of 4");
  TORCH_CHECK(y.is_contiguous() && y.sizes() == torch::IntArrayRef({S, N, D}), "y: [S, N, D]");
  TORCH_CHECK(msa.is_contiguous() && msa.sizes() == torch::IntArrayRef({S, N, D}), "msa: [S, N, D]");
  TORCH_CHECK(wgw.is_contiguous() && wgw.sizes() == torch::IntArrayRef({HC, D}), "wg: [HC, D]");
  TORCH_CHECK(wow.is_contiguous() && wow.sizes() == torch::IntArrayRef({D, HC}), "wo: [D, HC]");
  const int NSP = S / BS;
  const int NCP = S / (2 * BS);                                   // s-couples
  TORCH_CHECK((cs == 1 || cs == 2) && NCP % cs == 0, "cluster size 1 or 2; S / 4 a multiple of cs");
  TORCH_CHECK(cs == 1 || NSP % (int)cs == 0, "S / 2 a multiple of cs");
  auto out = torch::empty({S, N, D}, y.options());
  const bool row = N % 128 == 0 && row_mode;
  CUtensorMap wmap = map2d(w16.data_ptr(), (long)H * N, N, 64, row ? 128 : 64, CU_TENSOR_MAP_SWIZZLE_128B, "w");
  CUtensorMap vmap = map2d(vhm.data_ptr(), (long)H * N, (long)S * C, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "v");
  const __nv_bfloat16* ymap = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  const LnRows ln = ln_rows_args(lnw, lnb, eps);                  // given: `y` is msa itself and the kernel normalises it
  CUtensorMap rmap = map2d(msa.data_ptr(), (long)S * N, D, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "msa");
  CUtensorMap gmap = map2d(wgw.data_ptr(), HC, D, 64, 32, CU_TENSOR_MAP_SWIZZLE_128B, "wg");
  CUtensorMap omap_w = map2d(wow.data_ptr(), D, HC, 32, 64, CU_TENSOR_MAP_SWIZZLE_64B, "wo");
  CUtensorMap outmap = map2d(out.data_ptr(), (long)S * N, D, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, "out");
  static int sms = 0;
  if (sms == 0) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, y.device().index());
  Sched sch;
  sch.NIB = N / 64;
  sch.ntile = row ? (sch.NIB / 2) * NSP / (int)cs : sch.NIB * (NCP / (int)cs);
  int ncl = std::min(sch.ntile, sms / (int)cs);
  if (max_clusters > 0 && max_clusters < ncl) ncl = (int)max_clusters;
  sch.ncl = ncl;
  const int grid = ncl * (int)cs;
  if (cs == 1) { if (row) launch64<1, 1>(N, S, sch, grid, wmap, vmap, ymap, ln, rmap, gmap, omap_w, outmap); else launch64<1, 0>(N, S, sch, grid, wmap, vmap, ymap, ln, rmap, gmap, omap_w, outmap); }
  else { if (row) launch64<2, 1>(N, S, sch, grid, wmap, vmap, ymap, ln, rmap, gmap, omap_w, outmap); else launch64<2, 0>(N, S, sch, grid, wmap, vmap, ymap, ln, rmap, gmap, omap_w, outmap); }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.def("pwa_fwd64", &pwa_fwd64, "PWA inference forward, native 64-row tiles (N % 64 == 0, S % 4 == 0)", py::arg("w16"), py::arg("vhm"), py::arg("y"), py::arg("wg"),
          py::arg("wo"), py::arg("msa"), py::arg("cs") = 1, py::arg("max_clusters") = 0, py::arg("row_mode") = true, py::arg("lnw") = py::none(), py::arg("lnb") = py::none(), py::arg("eps") = 1e-5);
}
