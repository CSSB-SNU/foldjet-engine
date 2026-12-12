// RFD4-Proteina's SDPA pair bias on tensor cores (sm_80+ mma.sync m16n8k16 bf16, cp.async, ldmatrix), for G attention blocks that
// read the same pair z (G 1 or 2: the two blocks between two pair updates share z, so one pass serves both):
//
//   forward   out[g, b, h, i, j] = m_i m_j ? rstd(b, i, j) sum_c W'_g[h, c] z[b, i, j, c] : (m_i ? -1e4 : 0)      W'_g = W_g diag(w_g) (bf16)
//   backward  G_h = m_i m_j dT (all G HG heads);  dzh = G W' (per row);  dz = dpass + rstd (dzh - zh mean_c(dzh zh))   (zh = z rstd)
//             Gz[h, c] = sum_rows G_h zh_c   ->   dW_g = Gz_g diag(w_g),  dw_g[c] = sum_h W_g[h, c] Gz_g[h, c]   (on the host)
//
// z [B, N, N, C] bf16 (C 256 / 384), m [B, N] bool, out / dT [G, B, HG, N, N] bf16 (HG 12 / 16 heads per block, HT = G HG <= 32,
// padded to HP = 16 / 32 in the MMAs). dpass (optional): the gradient of z from its other consumers, added in the dz store (so autograd
// does not add two pair-sized tensors).
// Forward: each warp owns chunks of 16 consecutive keys of one (b, i): its rows go to a private double buffer by cp.async (masked keys
// zero-filled without a global read, masked query rows not read), the 16 x HP head tile is HP/8 x C/16 MMAs, the row sums of squares
// come from the A fragments, the head-major stores go through the consumed z buffer (32-byte runs per head).
// Backward: a CTA (8 warps) owns tiles of 128 keys of one (b, i), z double buffered by cp.async, dT prefetched into registers one tile
// ahead; rstd per row, z -> zh in place, then Gz (warp w: channels [w C/8, (w+1) C/8), all 128 rows) and the per-row dz (warp w: rows
// [16 w, 16 w + 16)), dz written back over zh in shared memory and stored coalesced (+ dpass). Per-CTA Gz partials, summed by the
// caller in a fixed order (bitwise repeatable).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr float NEG = -1e4f;
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid) {
  const int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int K>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(K)); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void stsm4(uint32_t addr, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float sq2(uint32_t v) {
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
  return f.x * f.x + f.y * f.y;
}

// z tile in shared memory: row r (C bf16) at r * 2C bytes, its 16-byte chunk q at chunk q ^ (r & 7) (conflict-free ldmatrix)
template <int C>
__device__ __forceinline__ uint32_t zoff(int r, int c) { return r * (2 * C) + ((((c >> 3) ^ (r & 7))) << 4) + ((c & 7) << 1); }

template <int HG, int G>
struct Heads {
  static constexpr int HT = HG * G;
  static constexpr int HP = HT <= 16 ? 16 : 32;
  static_assert(HT <= 32, "at most 32 heads");
};

// ------------------------------------------------------------------------------------------------------------------------- forward
constexpr int FW = 8;                  // warps per CTA (one CTA per SM: 8 private double buffers)
template <int C, int HP>
constexpr int fwd_smem() { return HP * (C + 8) * 2 + FW * 2 * 16 * C * 2; }

// OT: __nv_bfloat16 (inference) or float (training: the logits are not rounded before the softmax).
template <int C, int HG, int G, class OT>
__global__ void __launch_bounds__(FW * 32, 1) fwd_tc(const __nv_bfloat16* __restrict__ z, const bool* __restrict__ m,
                                                     const __nv_bfloat16* __restrict__ wp, OT* __restrict__ out, int B,
                                                     int N, float eps) {
  constexpr int HT = Heads<HG, G>::HT, HP = Heads<HG, G>::HP;
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int WS = C + 8;            // W' row stride (elements)
  __nv_bfloat16* sW = reinterpret_cast<__nv_bfloat16*>(smem);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint8_t* zb = smem + HP * WS * 2 + warp * (2 * 16 * C * 2);
  for (int idx = threadIdx.x; idx < HP * C; idx += FW * 32) sW[(idx / C) * WS + idx % C] = wp[idx];
  __syncthreads();

  const int cpr = N / 16;                                   // chunks per (b, i)
  const long long chunks = static_cast<long long>(B) * N * cpr;
  const long long stride = static_cast<long long>(gridDim.x) * FW;
  const long long plane = static_cast<long long>(N) * N;
  const int g = lane >> 2, t = lane & 3;
  auto issue = [&](long long ch, int buf) {
    const long long bi = ch / cpr;
    const int j0 = static_cast<int>(ch % cpr) * 16, b = static_cast<int>(bi / N);
    if (m[bi]) {
      const uint32_t base = smem_u32(zb + buf * 16 * C * 2);
#pragma unroll
      for (int k = 0; k < 16 * C / 8 / 32; ++k) {
        const int q = lane + 32 * k, r = q / (C / 8), cc = q % (C / 8);
        const bool v = m[static_cast<long long>(b) * N + j0 + r];
        cp16(base + zoff<C>(r, cc * 8), z + ((bi * N + j0 + r) * C + cc * 8), v);
      }
    }
    cp_commit();
  };
  constexpr int PV = 16 / sizeof(OT), PR = 16 / PV;   // values per 16-byte store (8 bf16 | 4 fp32), stores per 16-value head row
  auto store_tile = [&](const OT* stage, int b, int i, int j0, bool zero) {
    for (int q = lane; q < PR * HT; q += 32) {
      const int hh = q / PR, part = q % PR, gi = hh / HG, hl = hh % HG;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (!zero) v = *reinterpret_cast<const uint4*>(stage + hh * 16 + part * PV);
      *reinterpret_cast<uint4*>(out + ((static_cast<long long>(gi) * B + b) * HG + hl) * plane + static_cast<long long>(i) * N + j0 + part * PV) = v;
    }
  };
  auto cvt = [](float x) {
    if constexpr (sizeof(OT) == 4) return x;
    else return __float2bfloat16_rn(x);
  };
  long long ch = static_cast<long long>(blockIdx.x) * FW + warp;
  if (ch < chunks) issue(ch, 0); else cp_commit();
  for (int it = 0; ch < chunks; ch += stride, ++it) {
    const long long nx = ch + stride;
    if (nx < chunks) issue(nx, (it + 1) & 1); else cp_commit();
    cp_wait<1>();
    __syncwarp();
    const long long bi = ch / cpr;
    const int j0 = static_cast<int>(ch % cpr) * 16, b = static_cast<int>(bi / N), i = static_cast<int>(bi % N);
    if (m[bi]) {
      uint8_t* cur = zb + (it & 1) * 16 * C * 2;
      const uint32_t zs = smem_u32(cur);
      float acc[HP / 8][4] = {};
      float sl = 0.f, sh = 0.f;
#pragma unroll 4
      for (int k0 = 0; k0 < C; k0 += 16) {
        uint32_t a[4];
        ldsm4(a, zs + zoff<C>(lane & 15, k0 + ((lane >> 4) << 3)));
        sl += sq2(a[0]) + sq2(a[2]);
        sh += sq2(a[1]) + sq2(a[3]);
#pragma unroll
        for (int hg = 0; hg < HP / 16; ++hg) {
          uint32_t w4[4];
          ldsm4(w4, smem_u32(sW + (hg * 16 + (lane & 7) + ((lane >> 4) << 3)) * WS + k0 + (((lane >> 3) & 1) << 3)));
          mma(acc[2 * hg], a, w4[0], w4[1]);
          mma(acc[2 * hg + 1], a, w4[2], w4[3]);
        }
      }
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        sl += __shfl_xor_sync(FULL, sl, o);
        sh += __shfl_xor_sync(FULL, sh, o);
      }
      const bool ol = m[static_cast<long long>(b) * N + j0 + g], oh = m[static_cast<long long>(b) * N + j0 + g + 8];
      const float rl = rsqrtf(sl * (1.f / C) + eps), rh = rsqrtf(sh * (1.f / C) + eps);
      __syncwarp();   // every lane's ldmatrix of the chunk is done: its buffer becomes the [HP][16] stage
      OT* stage = reinterpret_cast<OT*>(cur);
#pragma unroll
      for (int nt = 0; nt < HP / 8; ++nt) {
        const int h = nt * 8 + 2 * t;
        stage[h * 16 + g] = cvt(ol ? acc[nt][0] * rl : NEG);
        stage[(h + 1) * 16 + g] = cvt(ol ? acc[nt][1] * rl : NEG);
        stage[h * 16 + g + 8] = cvt(oh ? acc[nt][2] * rh : NEG);
        stage[(h + 1) * 16 + g + 8] = cvt(oh ? acc[nt][3] * rh : NEG);
      }
      __syncwarp();
      store_tile(stage, b, i, j0, false);
    } else {
      store_tile(nullptr, b, i, j0, true);
    }
    __syncwarp();
  }
  cp_wait<0>();
}

// ------------------------------------------------------------------------------------------------------------------------ backward
constexpr int BW = 8;                  // warps per CTA
constexpr int TR = 16 * BW;            // keys per tile
constexpr int GS = TR + 8;             // g tile row stride (elements)
template <int C, int HP>
constexpr int bwd_smem() { return 2 * TR * C * 2 + HP * GS * 2 + C * HP * 2 + TR * 4 + TR; }

template <int C, int HG, int G>
__global__ void __launch_bounds__(BW * 32, 1) bwd_tc(const __nv_bfloat16* __restrict__ z, const bool* __restrict__ m,
                                                     const __nv_bfloat16* __restrict__ wt, const __nv_bfloat16* __restrict__ dT,
                                                     const __nv_bfloat16* __restrict__ dpass, __nv_bfloat16* __restrict__ dz,
                                                     float* __restrict__ gz_part, int B, int N, float eps) {
  constexpr int HT = Heads<HG, G>::HT, HP = Heads<HG, G>::HP, MT = HP / 16;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* zb = smem;                                                          // [2][TR][C] swizzled
  __nv_bfloat16* gm = reinterpret_cast<__nv_bfloat16*>(smem + 2 * TR * C * 2); // [HP][GS] masked dT, heads x keys
  __nv_bfloat16* sWt = gm + HP * GS;                                           // [C][HP] W'^T
  float* rs = reinterpret_cast<float*>(sWt + C * HP);                          // [TR]
  bool* smk = reinterpret_cast<bool*>(rs + TR);                                // [TR] the tile's key mask
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  for (int idx = tid; idx < C * HP; idx += BW * 32) sWt[idx] = wt[idx];
  for (int idx = tid; idx < HP * GS; idx += BW * 32) gm[idx] = __float2bfloat16_rn(0.f);
  constexpr int CW = C / BW;           // Gz channels per warp (48 / 32)
  constexpr int NG = CW / 16;          // its 16-wide groups
  constexpr int GPT = (HT * TR / 2 + BW * 32 - 1) / (BW * 32);   // dT pairs per thread per tile
  float gz[MT][NG][2][4] = {};

  const int tpr = N / TR;
  const long long tiles = static_cast<long long>(B) * N * tpr;
  const long long plane = static_cast<long long>(N) * N;
  auto issue = [&](long long tt, int buf) {
    if (tt < tiles) {
      const long long bi = tt / tpr;
      const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
      if (m[bi]) {
        const uint32_t base = smem_u32(zb + buf * TR * C * 2);
#pragma unroll 4
        for (int q = tid; q < TR * C / 8; q += BW * 32) {
          const int r = q / (C / 8), cc = q % (C / 8);
          cp16(base + zoff<C>(r, cc * 8), z + ((bi * N + j0 + r) * C + cc * 8), m[static_cast<long long>(b) * N + j0 + r]);
        }
      }
    }
    cp_commit();
  };
  __nv_bfloat162 gr[GPT];
  auto load_g = [&](long long tt) {
    if (tt >= tiles) return;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N), i = static_cast<int>(bi % N);
    if (!m[bi]) return;
#pragma unroll
    for (int q = 0; q < GPT; ++q) {
      const int idx = tid + q * BW * 32;
      if (idx < HT * TR / 2) {
        const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2)), gi = hh / HG, hl = hh % HG;
        gr[q] = *reinterpret_cast<const __nv_bfloat162*>(dT + ((static_cast<long long>(gi) * B + b) * HG + hl) * plane +
                                                          static_cast<long long>(i) * N + j0 + jj);
      }
    }
  };
  long long tt = blockIdx.x;
  issue(tt, 0);
  issue(tt + gridDim.x, 1);
  load_g(tt);
  __syncthreads();
  for (int it = 0; tt < tiles; tt += gridDim.x, ++it) {
    const int buf = it & 1;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
    if (tid < TR) smk[tid] = m[static_cast<long long>(b) * N + j0 + tid];
    if (dpass && lane < 16 && m[bi]) {   // the warp's 16 dz rows will add dpass: pull them into L2 now
      const __nv_bfloat16* src = dpass + (bi * N + j0 + warp * 16 + lane) * C;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(C * 2) : "memory");
    }
    cp_wait<1>();
    __syncthreads();
    const bool* mb = smk;
    if (!m[bi]) {
      // a masked query row: this path's dz is 0 (dz = dpass)
      for (int q = tid; q < TR * C / 8; q += BW * 32) {
        const int r = q / (C / 8), cc = q % (C / 8);
        const long long o = (bi * N + j0 + r) * C + cc * 8;
        *reinterpret_cast<uint4*>(dz + o) = dpass ? *reinterpret_cast<const uint4*>(dpass + o) : make_uint4(0, 0, 0, 0);
      }
    } else {
      uint8_t* cur = zb + buf * TR * C * 2;
      const uint32_t zs = smem_u32(cur);
      const int r0 = warp * 16;
      // 1. rstd of the warp's 16 rows (from ldmatrix A fragments, as the forward)
      {
        float sl = 0.f, sh = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < C; k0 += 16) {
          uint32_t a[4];
          ldsm4(a, zs + zoff<C>(r0 + (lane & 15), k0 + ((lane >> 4) << 3)));
          sl += sq2(a[0]) + sq2(a[2]);
          sh += sq2(a[1]) + sq2(a[3]);
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          sl += __shfl_xor_sync(FULL, sl, o);
          sh += __shfl_xor_sync(FULL, sh, o);
        }
        if (t == 0) {
          rs[r0 + g] = mb[r0 + g] ? rsqrtf(sl * (1.f / C) + eps) : 0.f;
          rs[r0 + g + 8] = mb[r0 + g + 8] ? rsqrtf(sh * (1.f / C) + eps) : 0.f;
        }
      }
      __syncwarp();
      // 2a. zh = z rstd over the warp's rows, in place
#pragma unroll 4
      for (int q = lane; q < 16 * C / 8; q += 32) {
        const int r = r0 + q / (C / 8), cc = q % (C / 8);
        uint4* p = reinterpret_cast<uint4*>(cur + zoff<C>(r, cc * 8));
        uint4 v = *p;
        __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&v);
        const float s = rs[r];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(h2[k]);
          h2[k] = __floats2bfloat162_rn(f.x * s, f.y * s);
        }
        *p = v;
      }
      // 2b. masked dT tile [h][j] from the prefetched registers
#pragma unroll
      for (int q = 0; q < GPT; ++q) {
        const int idx = tid + q * BW * 32;
        if (idx < HT * TR / 2) {
          const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2));
          const float2 f = __bfloat1622float2(gr[q]);
          *reinterpret_cast<__nv_bfloat162*>(gm + hh * GS + jj) = __floats2bfloat162_rn(mb[jj] ? f.x : 0.f, mb[jj + 1] ? f.y : 0.f);
        }
      }
      __syncthreads();
      // 3. Gz[h, c] += sum_j G[h, j] zh[j, c] for the warp's channels
#pragma unroll 2
      for (int k0 = 0; k0 < TR; k0 += 16) {
        uint32_t a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(a[mt], smem_u32(gm + (mt * 16 + (lane & 15)) * GS + k0 + ((lane >> 4) << 3)));
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
          uint32_t bz[4];
          ldsm4t(bz, zs + zoff<C>(k0 + (lane & 7) + (((lane >> 3) & 1) << 3), warp * CW + ng * 16 + ((lane >> 4) << 3)));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma(gz[mt][ng][0], a[mt], bz[0], bz[1]);
            mma(gz[mt][ng][1], a[mt], bz[2], bz[3]);
          }
        }
      }
      // 4. the warp's rows: A = G[j][h] (ldmatrix.trans of gm), dzh = G W' per 16 channels; dot = sum_c dzh_c zh_c
      uint32_t ag[MT][4];
#pragma unroll
      for (int ks = 0; ks < MT; ++ks)
        ldsm4t(ag[ks], smem_u32(gm + (ks * 16 + (lane & 7) + ((lane >> 4) << 3)) * GS + r0 + (((lane >> 3) & 1) << 3)));
      auto dzh_tile = [&](int c0, float (&d)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int k = 0; k < 4; ++k) d[nt][k] = 0.f;
#pragma unroll
        for (int ks = 0; ks < MT; ++ks) {
          uint32_t bw[4];
          ldsm4(bw, smem_u32(sWt + (c0 + (lane & 7) + ((lane >> 4) << 3)) * HP + ks * 16 + (((lane >> 3) & 1) << 3)));
          mma(d[0], ag[ks], bw[0], bw[1]);
          mma(d[1], ag[ks], bw[2], bw[3]);
        }
      };
      float dl = 0.f, dh = 0.f;
#pragma unroll 2
      for (int c0 = 0; c0 < C; c0 += 16) {
        float d[2][4];
        dzh_tile(c0, d);
        uint32_t zf[4];   // zh at the accumulator positions: rows g / g + 8, channels c0 + 2t (+8)
        ldsm4(zf, zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
          const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
          dl += d[nt][0] * zl.x + d[nt][1] * zl.y;
          dh += d[nt][2] * zh.x + d[nt][3] * zh.y;
        }
      }
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        dl += __shfl_xor_sync(FULL, dl, o);
        dh += __shfl_xor_sync(FULL, dh, o);
      }
      const float rl = rs[r0 + g], rh = rs[r0 + g + 8];
      const float kl = dl * (1.f / C), kh = dh * (1.f / C);
      __syncthreads();   // every warp's Gz reads of the tile are done: dz may overwrite zh
      constexpr int PER = 16 * C / 8 / 32;
      uint4 dp[PER];   // the warp's dpass rows, in flight during step 5
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = r0 + q / (C / 8), cc = q % (C / 8);
        dp[k] = dpass ? *reinterpret_cast<const uint4*>(dpass + (bi * N + j0 + r) * C + cc * 8) : make_uint4(0, 0, 0, 0);
      }
      // 5. dz = rstd (dzh - zh dot / C), over zh in shared memory
#pragma unroll 2
      for (int c0 = 0; c0 < C; c0 += 16) {
        float d[2][4];
        dzh_tile(c0, d);
        uint32_t zf[4];
        ldsm4(zf, zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
          const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
          __nv_bfloat162 ol = __floats2bfloat162_rn(rl * (d[nt][0] - zl.x * kl), rl * (d[nt][1] - zl.y * kl));
          __nv_bfloat162 oh = __floats2bfloat162_rn(rh * (d[nt][2] - zh.x * kh), rh * (d[nt][3] - zh.y * kh));
          zf[2 * nt] = *reinterpret_cast<uint32_t*>(&ol);
          zf[2 * nt + 1] = *reinterpret_cast<uint32_t*>(&oh);
        }
        stsm4(zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)), zf);
      }
      __syncwarp();
      // 6. the warp's 16 rows of dz (+ dpass), coalesced
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = r0 + q / (C / 8), cc = q % (C / 8);
        const long long o = (bi * N + j0 + r) * C + cc * 8;
        uint4 v = *reinterpret_cast<const uint4*>(cur + zoff<C>(r, cc * 8));
        if (dpass) {
          const uint4 p = dp[k];
          __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&v);
          const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 fa = __bfloat1622float2(a2[k]), fp = __bfloat1622float2(p2[k]);
            a2[k] = __floats2bfloat162_rn(fa.x + fp.x, fa.y + fp.y);
          }
        }
        *reinterpret_cast<uint4*>(dz + o) = v;
      }
    }
    __syncthreads();   // the buffer and the dT tile are free
    issue(tt + 2LL * gridDim.x, buf);
    load_g(tt + gridDim.x);
  }
  cp_wait<0>();
  float* dst = gz_part + static_cast<long long>(blockIdx.x) * HP * C;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int ng = 0; ng < NG; ++ng)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c = warp * CW + ng * 16 + nt * 8 + 2 * t, h = mt * 16 + g;
        dst[h * C + c] = gz[mt][ng][nt][0];
        dst[h * C + c + 1] = gz[mt][ng][nt][1];
        dst[(h + 8) * C + c] = gz[mt][ng][nt][2];
        dst[(h + 8) * C + c + 1] = gz[mt][ng][nt][3];
      }
}

// ------------------------------------------------------------------------------------------------- backward, latency trimmed (bwd4)
// bwd_tc statement for statement (dz and the Gz partials bitwise equal), minus the stalls ncu shows (bwd_tc<384, 12, 2>, 2026-11-11):
//  * the token mask staged in shared memory once (B N <= MS): the cp.async issue, the dT prefetch and the tile flags no longer wait on
//    dependent global mask loads (~12 % of the stall samples)
//  * the W'^T B fragments of the dzh MMAs loaded one channel group ahead (the MMA waited on its ldmatrix: ~25 % of the samples)
//  * the dT prefetch of tile t + 1 issued before the dz stores of tile t (it waited behind them)
constexpr int MS = 1024;               // the largest B N whose mask is staged in shared memory
template <int C, int HP>
constexpr int bwd4_smem() { return bwd_smem<C, HP>() + MS; }

template <int C, int HG, int G>
__global__ void __launch_bounds__(BW * 32, 1) bwd4_tc(const __nv_bfloat16* __restrict__ z, const bool* __restrict__ m,
                                                      const __nv_bfloat16* __restrict__ wt, const __nv_bfloat16* __restrict__ dT,
                                                      const __nv_bfloat16* __restrict__ dpass, __nv_bfloat16* __restrict__ dz,
                                                      float* __restrict__ gz_part, int B, int N, float eps) {
  constexpr int HT = Heads<HG, G>::HT, HP = Heads<HG, G>::HP, MT = HP / 16;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* zb = smem;                                                          // [2][TR][C] swizzled
  __nv_bfloat16* gm = reinterpret_cast<__nv_bfloat16*>(smem + 2 * TR * C * 2); // [HP][GS] masked dT, heads x keys
  __nv_bfloat16* sWt = gm + HP * GS;                                           // [C][HP] W'^T
  float* rs = reinterpret_cast<float*>(sWt + C * HP);                          // [TR]
  bool* smk = reinterpret_cast<bool*>(rs + TR);                                // [TR] the tile's key mask
  bool* smm = smk + TR;                                                        // [B N] the token mask (B N <= MS)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  for (int idx = tid; idx < C * HP; idx += BW * 32) sWt[idx] = wt[idx];
  for (int idx = tid; idx < HP * GS; idx += BW * 32) gm[idx] = __float2bfloat16_rn(0.f);
  const bool mins = B * N <= MS;
  if (mins)
    for (int idx = tid; idx < B * N; idx += BW * 32) smm[idx] = m[idx];
  __syncthreads();
  const bool* mk = mins ? smm : m;
  constexpr int CW = C / BW;           // Gz channels per warp (48 / 32)
  constexpr int NG = CW / 16;          // its 16-wide groups
  constexpr int GPT = (HT * TR / 2 + BW * 32 - 1) / (BW * 32);   // dT pairs per thread per tile
  float gz[MT][NG][2][4] = {};

  const int tpr = N / TR;
  const long long tiles = static_cast<long long>(B) * N * tpr;
  const long long plane = static_cast<long long>(N) * N;
  auto issue = [&](long long tt, int buf) {
    if (tt < tiles) {
      const long long bi = tt / tpr;
      const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
      if (mk[bi]) {
        const uint32_t base = smem_u32(zb + buf * TR * C * 2);
#pragma unroll 4
        for (int q = tid; q < TR * C / 8; q += BW * 32) {
          const int r = q / (C / 8), cc = q % (C / 8);
          cp16(base + zoff<C>(r, cc * 8), z + ((bi * N + j0 + r) * C + cc * 8), mk[static_cast<long long>(b) * N + j0 + r]);
        }
      }
    }
    cp_commit();
  };
  __nv_bfloat162 gr[GPT];
  auto load_g = [&](long long tt) {
    if (tt >= tiles) return;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N), i = static_cast<int>(bi % N);
    if (!mk[bi]) return;
#pragma unroll
    for (int q = 0; q < GPT; ++q) {
      const int idx = tid + q * BW * 32;
      if (idx < HT * TR / 2) {
        const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2)), gi = hh / HG, hl = hh % HG;
        gr[q] = *reinterpret_cast<const __nv_bfloat162*>(dT + ((static_cast<long long>(gi) * B + b) * HG + hl) * plane +
                                                          static_cast<long long>(i) * N + j0 + jj);
      }
    }
  };
  long long tt = blockIdx.x;
  issue(tt, 0);
  issue(tt + gridDim.x, 1);
  load_g(tt);
  __syncthreads();
  for (int it = 0; tt < tiles; tt += gridDim.x, ++it) {
    const int buf = it & 1;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
    const bool live = mk[bi];
    if (tid < TR) smk[tid] = mk[static_cast<long long>(b) * N + j0 + tid];
    if (dpass && lane < 16 && live) {   // the warp's 16 dz rows will add dpass: pull them into L2 now
      const __nv_bfloat16* src = dpass + (bi * N + j0 + warp * 16 + lane) * C;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(C * 2) : "memory");
    }
    cp_wait<1>();
    __syncthreads();
    const bool* mb = smk;
    if (!live) {
      // a masked query row: this path's dz is 0 (dz = dpass)
      load_g(tt + gridDim.x);
      for (int q = tid; q < TR * C / 8; q += BW * 32) {
        const int r = q / (C / 8), cc = q % (C / 8);
        const long long o = (bi * N + j0 + r) * C + cc * 8;
        *reinterpret_cast<uint4*>(dz + o) = dpass ? *reinterpret_cast<const uint4*>(dpass + o) : make_uint4(0, 0, 0, 0);
      }
    } else {
      uint8_t* cur = zb + buf * TR * C * 2;
      const uint32_t zs = smem_u32(cur);
      const int r0 = warp * 16;
      // 1. rstd of the warp's 16 rows (from ldmatrix A fragments, as the forward)
      {
        float sl = 0.f, sh = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < C; k0 += 16) {
          uint32_t a[4];
          ldsm4(a, zs + zoff<C>(r0 + (lane & 15), k0 + ((lane >> 4) << 3)));
          sl += sq2(a[0]) + sq2(a[2]);
          sh += sq2(a[1]) + sq2(a[3]);
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          sl += __shfl_xor_sync(FULL, sl, o);
          sh += __shfl_xor_sync(FULL, sh, o);
        }
        if (t == 0) {
          rs[r0 + g] = mb[r0 + g] ? rsqrtf(sl * (1.f / C) + eps) : 0.f;
          rs[r0 + g + 8] = mb[r0 + g + 8] ? rsqrtf(sh * (1.f / C) + eps) : 0.f;
        }
      }
      __syncwarp();
      // 2a. zh = z rstd over the warp's rows, in place
#pragma unroll 4
      for (int q = lane; q < 16 * C / 8; q += 32) {
        const int r = r0 + q / (C / 8), cc = q % (C / 8);
        uint4* p = reinterpret_cast<uint4*>(cur + zoff<C>(r, cc * 8));
        uint4 v = *p;
        __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&v);
        const float s = rs[r];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(h2[k]);
          h2[k] = __floats2bfloat162_rn(f.x * s, f.y * s);
        }
        *p = v;
      }
      // 2b. masked dT tile [h][j] from the prefetched registers
#pragma unroll
      for (int q = 0; q < GPT; ++q) {
        const int idx = tid + q * BW * 32;
        if (idx < HT * TR / 2) {
          const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2));
          const float2 f = __bfloat1622float2(gr[q]);
          *reinterpret_cast<__nv_bfloat162*>(gm + hh * GS + jj) = __floats2bfloat162_rn(mb[jj] ? f.x : 0.f, mb[jj + 1] ? f.y : 0.f);
        }
      }
      __syncthreads();
      load_g(tt + gridDim.x);   // the next tile's dT: in flight from here (gr is free once gm holds this tile's)
      // 3. Gz[h, c] += sum_j G[h, j] zh[j, c] for the warp's channels
#pragma unroll 2
      for (int k0 = 0; k0 < TR; k0 += 16) {
        uint32_t a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(a[mt], smem_u32(gm + (mt * 16 + (lane & 15)) * GS + k0 + ((lane >> 4) << 3)));
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
          uint32_t bz[4];
          ldsm4t(bz, zs + zoff<C>(k0 + (lane & 7) + (((lane >> 3) & 1) << 3), warp * CW + ng * 16 + ((lane >> 4) << 3)));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma(gz[mt][ng][0], a[mt], bz[0], bz[1]);
            mma(gz[mt][ng][1], a[mt], bz[2], bz[3]);
          }
        }
      }
      // 4. the warp's rows: A = G[j][h] (ldmatrix.trans of gm), dzh = G W' per 16 channels; dot = sum_c dzh_c zh_c
      uint32_t ag[MT][4];
#pragma unroll
      for (int ks = 0; ks < MT; ++ks)
        ldsm4t(ag[ks], smem_u32(gm + (ks * 16 + (lane & 7) + ((lane >> 4) << 3)) * GS + r0 + (((lane >> 3) & 1) << 3)));
      auto load_bw = [&](int c0, uint32_t (&bw)[MT][4]) {   // W'^T B fragments of channels c0 .. c0 + 15
#pragma unroll
        for (int ks = 0; ks < MT; ++ks)
          ldsm4(bw[ks], smem_u32(sWt + (c0 + (lane & 7) + ((lane >> 4) << 3)) * HP + ks * 16 + (((lane >> 3) & 1) << 3)));
      };
      auto dzh_mma = [&](const uint32_t (&bw)[MT][4], float (&d)[2][4]) {   // bwd_tc's dzh_tile without its loads
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int k = 0; k < 4; ++k) d[nt][k] = 0.f;
#pragma unroll
        for (int ks = 0; ks < MT; ++ks) {
          mma(d[0], ag[ks], bw[ks][0], bw[ks][1]);
          mma(d[1], ag[ks], bw[ks][2], bw[ks][3]);
        }
      };
      float dl = 0.f, dh = 0.f;
      {
        uint32_t bwn[MT][4];   // the next channel group's fragments, one step ahead
        load_bw(0, bwn);
#pragma unroll 2
        for (int c0 = 0; c0 < C; c0 += 16) {
          uint32_t bwc[MT][4];
#pragma unroll
          for (int ks = 0; ks < MT; ++ks)
#pragma unroll
            for (int k = 0; k < 4; ++k) bwc[ks][k] = bwn[ks][k];
          if (c0 + 16 < C) load_bw(c0 + 16, bwn);
          uint32_t zf[4];   // zh at the accumulator positions: rows g / g + 8, channels c0 + 2t (+8)
          ldsm4(zf, zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
          float d[2][4];
          dzh_mma(bwc, d);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
            const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
            dl += d[nt][0] * zl.x + d[nt][1] * zl.y;
            dh += d[nt][2] * zh.x + d[nt][3] * zh.y;
          }
        }
      }
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        dl += __shfl_xor_sync(FULL, dl, o);
        dh += __shfl_xor_sync(FULL, dh, o);
      }
      const float rl = rs[r0 + g], rh = rs[r0 + g + 8];
      const float kl = dl * (1.f / C), kh = dh * (1.f / C);
      __syncthreads();   // every warp's Gz reads of the tile are done: dz may overwrite zh
      constexpr int PER = 16 * C / 8 / 32;
      uint4 dp[PER];   // the warp's dpass rows, in flight during step 5
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = r0 + q / (C / 8), cc = q % (C / 8);
        dp[k] = dpass ? *reinterpret_cast<const uint4*>(dpass + (bi * N + j0 + r) * C + cc * 8) : make_uint4(0, 0, 0, 0);
      }
      // 5. dz = rstd (dzh - zh dot / C), over zh in shared memory
      {
        uint32_t bwn[MT][4];
        load_bw(0, bwn);
#pragma unroll 2
        for (int c0 = 0; c0 < C; c0 += 16) {
          uint32_t bwc[MT][4];
#pragma unroll
          for (int ks = 0; ks < MT; ++ks)
#pragma unroll
            for (int k = 0; k < 4; ++k) bwc[ks][k] = bwn[ks][k];
          if (c0 + 16 < C) load_bw(c0 + 16, bwn);
          uint32_t zf[4];
          ldsm4(zf, zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
          float d[2][4];
          dzh_mma(bwc, d);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
            const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
            __nv_bfloat162 ol = __floats2bfloat162_rn(rl * (d[nt][0] - zl.x * kl), rl * (d[nt][1] - zl.y * kl));
            __nv_bfloat162 oh = __floats2bfloat162_rn(rh * (d[nt][2] - zh.x * kh), rh * (d[nt][3] - zh.y * kh));
            zf[2 * nt] = *reinterpret_cast<uint32_t*>(&ol);
            zf[2 * nt + 1] = *reinterpret_cast<uint32_t*>(&oh);
          }
          stsm4(zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)), zf);
        }
      }
      __syncwarp();
      // 6. the warp's 16 rows of dz (+ dpass), coalesced
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = r0 + q / (C / 8), cc = q % (C / 8);
        const long long o = (bi * N + j0 + r) * C + cc * 8;
        uint4 v = *reinterpret_cast<const uint4*>(cur + zoff<C>(r, cc * 8));
        if (dpass) {
          const uint4 p = dp[k];
          __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&v);
          const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 fa = __bfloat1622float2(a2[e]), fp = __bfloat1622float2(p2[e]);
            a2[e] = __floats2bfloat162_rn(fa.x + fp.x, fa.y + fp.y);
          }
        }
        *reinterpret_cast<uint4*>(dz + o) = v;
      }
    }
    __syncthreads();   // the buffer and the dT tile are free
    issue(tt + 2LL * gridDim.x, buf);
  }
  cp_wait<0>();
  float* dst = gz_part + static_cast<long long>(blockIdx.x) * HP * C;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int ng = 0; ng < NG; ++ng)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c = warp * CW + ng * 16 + nt * 8 + 2 * t, h = mt * 16 + g;
        dst[h * C + c] = gz[mt][ng][nt][0];
        dst[h * C + c + 1] = gz[mt][ng][nt][1];
        dst[(h + 8) * C + c] = gz[mt][ng][nt][2];
        dst[(h + 8) * C + c + 1] = gz[mt][ng][nt][3];
      }
}

// --------------------------------------------------------------------------------------------- backward, register trimmed (bwd5)
// bwd4_tc (bitwise as bwd_tc) with fewer live registers (bwd4_tc<384, 12, 2>: 255 + spills, the spill reloads stall):
//  * the W'^T fragments double buffered in two named sets (no register copies: bwd4's copies waited on the loads)
//  * VAR bit 0: the Gz accumulators live in the CTA's fp32 partial (L2), loaded before step 1 and stored after step 3 of each tile
//    (the same fp32 values through the same MMA chain: bitwise), instead of 48 registers for the whole kernel
//  * VAR bit 1: the dpass register loads issued before step 4 (two steps of cover instead of one)
template <int C, int HG, int G, int VAR>
__global__ void __launch_bounds__(BW * 32, 1) bwd5_tc(const __nv_bfloat16* __restrict__ z, const bool* __restrict__ m,
                                                      const __nv_bfloat16* __restrict__ wt, const __nv_bfloat16* __restrict__ dT,
                                                      const __nv_bfloat16* __restrict__ dpass, __nv_bfloat16* __restrict__ dz,
                                                      float* __restrict__ gz_part, int B, int N, float eps) {
  constexpr int HT = Heads<HG, G>::HT, HP = Heads<HG, G>::HP, MT = HP / 16;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* zb = smem;                                                          // [2][TR][C] swizzled
  __nv_bfloat16* gm = reinterpret_cast<__nv_bfloat16*>(smem + 2 * TR * C * 2); // [HP][GS] masked dT, heads x keys
  __nv_bfloat16* sWt = gm + HP * GS;                                           // [C][HP] W'^T
  float* rs = reinterpret_cast<float*>(sWt + C * HP);                          // [TR]
  bool* smk = reinterpret_cast<bool*>(rs + TR);                                // [TR] the tile's key mask
  bool* smm = smk + TR;                                                        // [B N] the token mask (B N <= MS)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  for (int idx = tid; idx < C * HP; idx += BW * 32) sWt[idx] = wt[idx];
  for (int idx = tid; idx < HP * GS; idx += BW * 32) gm[idx] = __float2bfloat16_rn(0.f);
  const bool mins = B * N <= MS;
  if (mins)
    for (int idx = tid; idx < B * N; idx += BW * 32) smm[idx] = m[idx];
  __syncthreads();
  const bool* mk = mins ? smm : m;
  constexpr int CW = C / BW;           // Gz channels per warp (48 / 32)
  constexpr int NG = CW / 16;          // its 16-wide groups
  constexpr int GPT = (HT * TR / 2 + BW * 32 - 1) / (BW * 32);   // dT pairs per thread per tile
  float gz[MT][NG][2][4] = {};
  constexpr bool GZM = (VAR & 1) != 0, DPE = (VAR & 2) != 0;
  float* gzc = gz_part + static_cast<long long>(blockIdx.x) * HP * C;   // this CTA's Gz partial (each lane: its own elements)
  auto gz_io = [&](bool store) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int ng = 0; ng < NG; ++ng)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = warp * CW + ng * 16 + nt * 8 + 2 * t, h = mt * 16 + g;
          float2* lo = reinterpret_cast<float2*>(gzc + h * C + c);
          float2* hi = reinterpret_cast<float2*>(gzc + (h + 8) * C + c);
          if (store) {
            *lo = make_float2(gz[mt][ng][nt][0], gz[mt][ng][nt][1]);
            *hi = make_float2(gz[mt][ng][nt][2], gz[mt][ng][nt][3]);
          } else {
            const float2 a = *lo, b = *hi;
            gz[mt][ng][nt][0] = a.x; gz[mt][ng][nt][1] = a.y; gz[mt][ng][nt][2] = b.x; gz[mt][ng][nt][3] = b.y;
          }
        }
  };
  if constexpr (GZM) gz_io(true);   // the partial starts at 0

  const int tpr = N / TR;
  const long long tiles = static_cast<long long>(B) * N * tpr;
  const long long plane = static_cast<long long>(N) * N;
  auto issue = [&](long long tt, int buf) {
    if (tt < tiles) {
      const long long bi = tt / tpr;
      const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
      if (mk[bi]) {
        const uint32_t base = smem_u32(zb + buf * TR * C * 2);
#pragma unroll 4
        for (int q = tid; q < TR * C / 8; q += BW * 32) {
          const int r = q / (C / 8), cc = q % (C / 8);
          cp16(base + zoff<C>(r, cc * 8), z + ((bi * N + j0 + r) * C + cc * 8), mk[static_cast<long long>(b) * N + j0 + r]);
        }
      }
    }
    cp_commit();
  };
  __nv_bfloat162 gr[GPT];
  auto load_g = [&](long long tt) {
    if (tt >= tiles) return;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N), i = static_cast<int>(bi % N);
    if (!mk[bi]) return;
#pragma unroll
    for (int q = 0; q < GPT; ++q) {
      const int idx = tid + q * BW * 32;
      if (idx < HT * TR / 2) {
        const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2)), gi = hh / HG, hl = hh % HG;
        gr[q] = *reinterpret_cast<const __nv_bfloat162*>(dT + ((static_cast<long long>(gi) * B + b) * HG + hl) * plane +
                                                          static_cast<long long>(i) * N + j0 + jj);
      }
    }
  };
  long long tt = blockIdx.x;
  issue(tt, 0);
  issue(tt + gridDim.x, 1);
  load_g(tt);
  __syncthreads();
  for (int it = 0; tt < tiles; tt += gridDim.x, ++it) {
    const int buf = it & 1;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
    const bool live = mk[bi];
    if (tid < TR) smk[tid] = mk[static_cast<long long>(b) * N + j0 + tid];
    if (dpass && lane < 16 && live) {   // the warp's 16 dz rows will add dpass: pull them into L2 now
      const __nv_bfloat16* src = dpass + (bi * N + j0 + warp * 16 + lane) * C;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(C * 2) : "memory");
    }
    cp_wait<1>();
    __syncthreads();
    const bool* mb = smk;
    if (!live) {
      // a masked query row: this path's dz is 0 (dz = dpass)
      load_g(tt + gridDim.x);
      for (int q = tid; q < TR * C / 8; q += BW * 32) {
        const int r = q / (C / 8), cc = q % (C / 8);
        const long long o = (bi * N + j0 + r) * C + cc * 8;
        *reinterpret_cast<uint4*>(dz + o) = dpass ? *reinterpret_cast<const uint4*>(dpass + o) : make_uint4(0, 0, 0, 0);
      }
    } else {
      if constexpr (GZM) gz_io(false);   // the running Gz partial (L2), in flight during steps 1 - 2
      uint8_t* cur = zb + buf * TR * C * 2;
      const uint32_t zs = smem_u32(cur);
      const int r0 = warp * 16;
      // 1. rstd of the warp's 16 rows (from ldmatrix A fragments, as the forward)
      {
        float sl = 0.f, sh = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < C; k0 += 16) {
          uint32_t a[4];
          ldsm4(a, zs + zoff<C>(r0 + (lane & 15), k0 + ((lane >> 4) << 3)));
          sl += sq2(a[0]) + sq2(a[2]);
          sh += sq2(a[1]) + sq2(a[3]);
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          sl += __shfl_xor_sync(FULL, sl, o);
          sh += __shfl_xor_sync(FULL, sh, o);
        }
        if (t == 0) {
          rs[r0 + g] = mb[r0 + g] ? rsqrtf(sl * (1.f / C) + eps) : 0.f;
          rs[r0 + g + 8] = mb[r0 + g + 8] ? rsqrtf(sh * (1.f / C) + eps) : 0.f;
        }
      }
      __syncwarp();
      // 2a. zh = z rstd over the warp's rows, in place
#pragma unroll 4
      for (int q = lane; q < 16 * C / 8; q += 32) {
        const int r = r0 + q / (C / 8), cc = q % (C / 8);
        uint4* p = reinterpret_cast<uint4*>(cur + zoff<C>(r, cc * 8));
        uint4 v = *p;
        __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&v);
        const float s = rs[r];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(h2[k]);
          h2[k] = __floats2bfloat162_rn(f.x * s, f.y * s);
        }
        *p = v;
      }
      // 2b. masked dT tile [h][j] from the prefetched registers
#pragma unroll
      for (int q = 0; q < GPT; ++q) {
        const int idx = tid + q * BW * 32;
        if (idx < HT * TR / 2) {
          const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2));
          const float2 f = __bfloat1622float2(gr[q]);
          *reinterpret_cast<__nv_bfloat162*>(gm + hh * GS + jj) = __floats2bfloat162_rn(mb[jj] ? f.x : 0.f, mb[jj + 1] ? f.y : 0.f);
        }
      }
      __syncthreads();
      load_g(tt + gridDim.x);   // the next tile's dT: in flight from here (gr is free once gm holds this tile's)
      // 3. Gz[h, c] += sum_j G[h, j] zh[j, c] for the warp's channels
#pragma unroll 2
      for (int k0 = 0; k0 < TR; k0 += 16) {
        uint32_t a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(a[mt], smem_u32(gm + (mt * 16 + (lane & 15)) * GS + k0 + ((lane >> 4) << 3)));
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
          uint32_t bz[4];
          ldsm4t(bz, zs + zoff<C>(k0 + (lane & 7) + (((lane >> 3) & 1) << 3), warp * CW + ng * 16 + ((lane >> 4) << 3)));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma(gz[mt][ng][0], a[mt], bz[0], bz[1]);
            mma(gz[mt][ng][1], a[mt], bz[2], bz[3]);
          }
        }
      }
      if constexpr (GZM) gz_io(true);
      constexpr int PER = 16 * C / 8 / 32;
      uint4 dp[PER];   // the warp's dpass rows, in flight during step 5 (DPE: steps 4 and 5)
      auto load_dp = [&]() {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
          const int q = lane + 32 * k, r = r0 + q / (C / 8), cc = q % (C / 8);
          dp[k] = dpass ? *reinterpret_cast<const uint4*>(dpass + (bi * N + j0 + r) * C + cc * 8) : make_uint4(0, 0, 0, 0);
        }
      };
      if constexpr (DPE) load_dp();
      // 4. the warp's rows: A = G[j][h] (ldmatrix.trans of gm), dzh = G W' per 16 channels; dot = sum_c dzh_c zh_c
      uint32_t ag[MT][4];
#pragma unroll
      for (int ks = 0; ks < MT; ++ks)
        ldsm4t(ag[ks], smem_u32(gm + (ks * 16 + (lane & 7) + ((lane >> 4) << 3)) * GS + r0 + (((lane >> 3) & 1) << 3)));
      auto load_bw = [&](int c0, uint32_t (&bw)[MT][4]) {   // W'^T B fragments of channels c0 .. c0 + 15
#pragma unroll
        for (int ks = 0; ks < MT; ++ks)
          ldsm4(bw[ks], smem_u32(sWt + (c0 + (lane & 7) + ((lane >> 4) << 3)) * HP + ks * 16 + (((lane >> 3) & 1) << 3)));
      };
      auto dzh_mma = [&](const uint32_t (&bw)[MT][4], float (&d)[2][4]) {   // bwd_tc's dzh_tile without its loads
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int k = 0; k < 4; ++k) d[nt][k] = 0.f;
#pragma unroll
        for (int ks = 0; ks < MT; ++ks) {
          mma(d[0], ag[ks], bw[ks][0], bw[ks][1]);
          mma(d[1], ag[ks], bw[ks][2], bw[ks][3]);
        }
      };
      float dl = 0.f, dh = 0.f;
      auto dot_step = [&](int c0, const uint32_t (&bw)[MT][4]) {
        uint32_t zf[4];   // zh at the accumulator positions: rows g / g + 8, channels c0 + 2t (+8)
        ldsm4(zf, zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
        float d[2][4];
        dzh_mma(bw, d);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
          const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
          dl += d[nt][0] * zl.x + d[nt][1] * zl.y;
          dh += d[nt][2] * zh.x + d[nt][3] * zh.y;
        }
      };
      {
        uint32_t b0[MT][4], b1[MT][4];   // W'^T fragments of the even / odd channel groups, each loaded one group ahead
        load_bw(0, b0);
#pragma unroll 1
        for (int c0 = 0; c0 < C; c0 += 32) {
          load_bw(c0 + 16, b1);
          dot_step(c0, b0);
          if (c0 + 32 < C) load_bw(c0 + 32, b0);
          dot_step(c0 + 16, b1);
        }
      }
#pragma unroll
      for (int o = 1; o <= 2; o <<= 1) {
        dl += __shfl_xor_sync(FULL, dl, o);
        dh += __shfl_xor_sync(FULL, dh, o);
      }
      const float rl = rs[r0 + g], rh = rs[r0 + g + 8];
      const float kl = dl * (1.f / C), kh = dh * (1.f / C);
      __syncthreads();   // every warp's Gz reads of the tile are done: dz may overwrite zh
      if constexpr (!DPE) load_dp();
      // 5. dz = rstd (dzh - zh dot / C), over zh in shared memory
      auto dz_step = [&](int c0, const uint32_t (&bw)[MT][4]) {
        uint32_t zf[4];
        ldsm4(zf, zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
        float d[2][4];
        dzh_mma(bw, d);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
          const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
          __nv_bfloat162 ol = __floats2bfloat162_rn(rl * (d[nt][0] - zl.x * kl), rl * (d[nt][1] - zl.y * kl));
          __nv_bfloat162 oh = __floats2bfloat162_rn(rh * (d[nt][2] - zh.x * kh), rh * (d[nt][3] - zh.y * kh));
          zf[2 * nt] = *reinterpret_cast<uint32_t*>(&ol);
          zf[2 * nt + 1] = *reinterpret_cast<uint32_t*>(&oh);
        }
        stsm4(zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)), zf);
      };
      {
        uint32_t b0[MT][4], b1[MT][4];
        load_bw(0, b0);
#pragma unroll 1
        for (int c0 = 0; c0 < C; c0 += 32) {
          load_bw(c0 + 16, b1);
          dz_step(c0, b0);
          if (c0 + 32 < C) load_bw(c0 + 32, b0);
          dz_step(c0 + 16, b1);
        }
      }
      __syncwarp();
      // 6. the warp's 16 rows of dz (+ dpass), coalesced
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = r0 + q / (C / 8), cc = q % (C / 8);
        const long long o = (bi * N + j0 + r) * C + cc * 8;
        uint4 v = *reinterpret_cast<const uint4*>(cur + zoff<C>(r, cc * 8));
        if (dpass) {
          const uint4 p = dp[k];
          __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&v);
          const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 fa = __bfloat1622float2(a2[e]), fp = __bfloat1622float2(p2[e]);
            a2[e] = __floats2bfloat162_rn(fa.x + fp.x, fa.y + fp.y);
          }
        }
        *reinterpret_cast<uint4*>(dz + o) = v;
      }
    }
    __syncthreads();   // the buffer and the dT tile are free
    issue(tt + 2LL * gridDim.x, buf);
  }
  cp_wait<0>();
  if constexpr (GZM) return;   // the partial is already in memory
  float* dst = gz_part + static_cast<long long>(blockIdx.x) * HP * C;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int ng = 0; ng < NG; ++ng)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c = warp * CW + ng * 16 + nt * 8 + 2 * t, h = mt * 16 + g;
        dst[h * C + c] = gz[mt][ng][nt][0];
        dst[h * C + c + 1] = gz[mt][ng][nt][1];
        dst[(h + 8) * C + c] = gz[mt][ng][nt][2];
        dst[(h + 8) * C + c + 1] = gz[mt][ng][nt][3];
      }
}

// ------------------------------------------------------------------------------------------------ backward, channel-owned dz (bwd6)
// bwd4_tc with step 5 (dz) owned by channel slices instead of row groups: warp w computes dz for all 128 rows x its CW = C / 8
// channels (the slice its Gz already owns), so its W'^T B fragments (NG x MT x 4 registers) are loaded once per kernel instead of
// 2 MT ldmatrix per 16 channels per tile, and dpass is added in the MMA fragment layout (loads one row tile ahead) before the bf16 dz
// goes to shared memory: step 6 is a plain coalesced copy (no 96 dpass registers). Per element the same statements: bitwise.
//  (tried, removed: step 4 channel-owned with bwd_tc's order kept by handing the running per-lane sums warp to warp through shared
//   memory + epoch flags -- bitwise, but the 8-warp wavefront made it slower: 388 vs 356 us, job 46252)
//  VAR bit 1: the dpass fragments through a 3-deep ring of row tiles (the first two issued before step 4) instead of one tile ahead
//  VAR bit 0: also step 4 (the dot) channel-owned: per-warp partial dots (the same per-lane terms in the same channel order within the
//    warp), summed over the 8 warps in a fixed order in shared memory -- the fp32 order of the dot changes (dz not bitwise; Gz is)
template <int C, int HP>
constexpr int bwd6_smem() { return bwd4_smem<C, HP>() + TR * 4; }   // + kk

template <int C, int HG, int G, int VAR>
__global__ void __launch_bounds__(BW * 32, 1) bwd6_tc(const __nv_bfloat16* __restrict__ z, const bool* __restrict__ m,
                                                      const __nv_bfloat16* __restrict__ wt, const __nv_bfloat16* __restrict__ dT,
                                                      const __nv_bfloat16* __restrict__ dpass, __nv_bfloat16* __restrict__ dz,
                                                      float* __restrict__ gz_part, int B, int N, float eps) {
  constexpr int HT = Heads<HG, G>::HT, HP = Heads<HG, G>::HP, MT = HP / 16;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* zb = smem;                                                          // [2][TR][C] swizzled
  __nv_bfloat16* gm = reinterpret_cast<__nv_bfloat16*>(smem + 2 * TR * C * 2); // [HP][GS] masked dT, heads x keys
  __nv_bfloat16* sWt = gm + HP * GS;                                           // [C][HP] W'^T
  float* rs = reinterpret_cast<float*>(sWt + C * HP);                          // [TR]
  bool* smk = reinterpret_cast<bool*>(rs + TR);                                // [TR] the tile's key mask
  bool* smm = smk + TR;                                                        // [B N] the token mask (B N <= MS)
  float* kk = reinterpret_cast<float*>(smm + MS);                              // [TR] dot / C per row
  float* red = reinterpret_cast<float*>(sWt);                                  // VAR 1: [BW][TR] partial dots (sWt is free then)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  constexpr bool CD = (VAR & 1) != 0, PF3 = (VAR & 2) != 0;
  for (int idx = tid; idx < C * HP; idx += BW * 32) sWt[idx] = wt[idx];
  for (int idx = tid; idx < HP * GS; idx += BW * 32) gm[idx] = __float2bfloat16_rn(0.f);
  const bool mins = B * N <= MS;
  if (mins)
    for (int idx = tid; idx < B * N; idx += BW * 32) smm[idx] = m[idx];
  __syncthreads();
  const bool* mk = mins ? smm : m;
  constexpr int CW = C / BW;           // Gz / dz channels per warp (48 / 32)
  constexpr int NG = CW / 16;          // its 16-wide groups
  constexpr int GPT = (HT * TR / 2 + BW * 32 - 1) / (BW * 32);   // dT pairs per thread per tile
  float gz[MT][NG][2][4] = {};
  uint32_t wr[NG][MT][4];              // this warp's W'^T B fragments (channels warp CW + 16 ng ..), for the whole kernel
#pragma unroll
  for (int ng = 0; ng < NG; ++ng)
#pragma unroll
    for (int ks = 0; ks < MT; ++ks)
      ldsm4(wr[ng][ks], smem_u32(sWt + (warp * CW + ng * 16 + (lane & 7) + ((lane >> 4) << 3)) * HP + ks * 16 + (((lane >> 3) & 1) << 3)));
  if constexpr (CD) __syncthreads();   // every warp holds its fragments: sWt becomes the partial-dot scratch

  const int tpr = N / TR;
  const long long tiles = static_cast<long long>(B) * N * tpr;
  const long long plane = static_cast<long long>(N) * N;
  auto issue = [&](long long tt, int buf) {
    if (tt < tiles) {
      const long long bi = tt / tpr;
      const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
      if (mk[bi]) {
        const uint32_t base = smem_u32(zb + buf * TR * C * 2);
#pragma unroll 4
        for (int q = tid; q < TR * C / 8; q += BW * 32) {
          const int r = q / (C / 8), cc = q % (C / 8);
          cp16(base + zoff<C>(r, cc * 8), z + ((bi * N + j0 + r) * C + cc * 8), mk[static_cast<long long>(b) * N + j0 + r]);
        }
      }
    }
    cp_commit();
  };
  __nv_bfloat162 gr[GPT];
  auto load_g = [&](long long tt) {
    if (tt >= tiles) return;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N), i = static_cast<int>(bi % N);
    if (!mk[bi]) return;
#pragma unroll
    for (int q = 0; q < GPT; ++q) {
      const int idx = tid + q * BW * 32;
      if (idx < HT * TR / 2) {
        const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2)), gi = hh / HG, hl = hh % HG;
        gr[q] = *reinterpret_cast<const __nv_bfloat162*>(dT + ((static_cast<long long>(gi) * B + b) * HG + hl) * plane +
                                                          static_cast<long long>(i) * N + j0 + jj);
      }
    }
  };
  long long tt = blockIdx.x;
  issue(tt, 0);
  issue(tt + gridDim.x, 1);
  load_g(tt);
  __syncthreads();
  for (int it = 0; tt < tiles; tt += gridDim.x, ++it) {
    const int buf = it & 1;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
    const bool live = mk[bi];
    if (tid < TR) smk[tid] = mk[static_cast<long long>(b) * N + j0 + tid];
    if (dpass && lane < 16 && live) {   // the warp's 16 dz rows will add dpass: pull them into L2 now
      const __nv_bfloat16* src = dpass + (bi * N + j0 + warp * 16 + lane) * C;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(C * 2) : "memory");
    }
    cp_wait<1>();
    __syncthreads();
    const bool* mb = smk;
    if (!live) {
      // a masked query row: this path's dz is 0 (dz = dpass)
      load_g(tt + gridDim.x);
      for (int q = tid; q < TR * C / 8; q += BW * 32) {
        const int r = q / (C / 8), cc = q % (C / 8);
        const long long o = (bi * N + j0 + r) * C + cc * 8;
        *reinterpret_cast<uint4*>(dz + o) = dpass ? *reinterpret_cast<const uint4*>(dpass + o) : make_uint4(0, 0, 0, 0);
      }
    } else {
      uint8_t* cur = zb + buf * TR * C * 2;
      const uint32_t zs = smem_u32(cur);
      const int r0 = warp * 16;
      // 1. rstd of the warp's 16 rows (from ldmatrix A fragments, as the forward)
      {
        float sl = 0.f, sh = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < C; k0 += 16) {
          uint32_t a[4];
          ldsm4(a, zs + zoff<C>(r0 + (lane & 15), k0 + ((lane >> 4) << 3)));
          sl += sq2(a[0]) + sq2(a[2]);
          sh += sq2(a[1]) + sq2(a[3]);
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          sl += __shfl_xor_sync(FULL, sl, o);
          sh += __shfl_xor_sync(FULL, sh, o);
        }
        if (t == 0) {
          rs[r0 + g] = mb[r0 + g] ? rsqrtf(sl * (1.f / C) + eps) : 0.f;
          rs[r0 + g + 8] = mb[r0 + g + 8] ? rsqrtf(sh * (1.f / C) + eps) : 0.f;
        }
      }
      __syncwarp();
      // 2a. zh = z rstd over the warp's rows, in place
#pragma unroll 4
      for (int q = lane; q < 16 * C / 8; q += 32) {
        const int r = r0 + q / (C / 8), cc = q % (C / 8);
        uint4* p = reinterpret_cast<uint4*>(cur + zoff<C>(r, cc * 8));
        uint4 v = *p;
        __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&v);
        const float s = rs[r];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(h2[k]);
          h2[k] = __floats2bfloat162_rn(f.x * s, f.y * s);
        }
        *p = v;
      }
      // 2b. masked dT tile [h][j] from the prefetched registers
#pragma unroll
      for (int q = 0; q < GPT; ++q) {
        const int idx = tid + q * BW * 32;
        if (idx < HT * TR / 2) {
          const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2));
          const float2 f = __bfloat1622float2(gr[q]);
          *reinterpret_cast<__nv_bfloat162*>(gm + hh * GS + jj) = __floats2bfloat162_rn(mb[jj] ? f.x : 0.f, mb[jj + 1] ? f.y : 0.f);
        }
      }
      __syncthreads();
      load_g(tt + gridDim.x);   // the next tile's dT: in flight from here (gr is free once gm holds this tile's)
      // 3. Gz[h, c] += sum_j G[h, j] zh[j, c] for the warp's channels
#pragma unroll 2
      for (int k0 = 0; k0 < TR; k0 += 16) {
        uint32_t a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(a[mt], smem_u32(gm + (mt * 16 + (lane & 15)) * GS + k0 + ((lane >> 4) << 3)));
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
          uint32_t bz[4];
          ldsm4t(bz, zs + zoff<C>(k0 + (lane & 7) + (((lane >> 3) & 1) << 3), warp * CW + ng * 16 + ((lane >> 4) << 3)));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma(gz[mt][ng][0], a[mt], bz[0], bz[1]);
            mma(gz[mt][ng][1], a[mt], bz[2], bz[3]);
          }
        }
      }
      auto load_ag = [&](int rr, uint32_t (&a)[MT][4]) {   // A = G[j][h] of rows rr .. rr + 15 (ldmatrix.trans of gm)
#pragma unroll
        for (int ks = 0; ks < MT; ++ks)
          ldsm4t(a[ks], smem_u32(gm + (ks * 16 + (lane & 7) + ((lane >> 4) << 3)) * GS + rr + (((lane >> 3) & 1) << 3)));
      };
      auto dzh_mma = [&](const uint32_t (&a)[MT][4], const uint32_t (&bw)[MT][4], float (&d)[2][4]) {   // bwd_tc's dzh_tile
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int k = 0; k < 4; ++k) d[nt][k] = 0.f;
#pragma unroll
        for (int ks = 0; ks < MT; ++ks) {
          mma(d[0], a[ks], bw[ks][0], bw[ks][1]);
          mma(d[1], a[ks], bw[ks][2], bw[ks][3]);
        }
      };
      // dpass at the accumulator positions of step 5 (rows rr + g / + 8, channels c0 + 2t / + 8; L2: prefetched at tile start)
      const long long row0 = bi * N + j0;   // the token of the tile's row 0
      auto load_dpf = [&](int rr, uint32_t (&p)[NG][4]) {
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
          const __nv_bfloat16* s = dpass + (row0 + rr + g) * C + warp * CW + ng * 16 + 2 * t;
          p[ng][0] = *reinterpret_cast<const uint32_t*>(s);
          p[ng][1] = *reinterpret_cast<const uint32_t*>(s + 8 * C);
          p[ng][2] = *reinterpret_cast<const uint32_t*>(s + 8);
          p[ng][3] = *reinterpret_cast<const uint32_t*>(s + 8 * C + 8);
        }
      };
      uint32_t pq[3][NG][4] = {};   // PF3: a 3-deep ring of row tiles' dpass fragments, the first two issued before step 4
      if constexpr (PF3) {
        if (dpass) {
          load_dpf(0, pq[0]);
          load_dpf(16, pq[1]);
        }
      }
      if constexpr (!CD) {
        // 4. the warp's rows: dzh = G W' per 16 channels; dot = sum_c dzh_c zh_c (bwd4_tc, the order of bwd_tc)
        uint32_t ag[MT][4];
        load_ag(r0, ag);
        auto load_bw = [&](int c0, uint32_t (&bw)[MT][4]) {
#pragma unroll
          for (int ks = 0; ks < MT; ++ks)
            ldsm4(bw[ks], smem_u32(sWt + (c0 + (lane & 7) + ((lane >> 4) << 3)) * HP + ks * 16 + (((lane >> 3) & 1) << 3)));
        };
        float dl = 0.f, dh = 0.f;
        uint32_t bwn[MT][4];   // the next channel group's fragments, one step ahead
        load_bw(0, bwn);
#pragma unroll 2
        for (int c0 = 0; c0 < C; c0 += 16) {
          uint32_t bwc[MT][4];
#pragma unroll
          for (int ks = 0; ks < MT; ++ks)
#pragma unroll
            for (int k = 0; k < 4; ++k) bwc[ks][k] = bwn[ks][k];
          if (c0 + 16 < C) load_bw(c0 + 16, bwn);
          uint32_t zf[4];   // zh at the accumulator positions: rows g / g + 8, channels c0 + 2t (+8)
          ldsm4(zf, zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
          float d[2][4];
          dzh_mma(ag, bwc, d);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
            const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
            dl += d[nt][0] * zl.x + d[nt][1] * zl.y;
            dh += d[nt][2] * zh.x + d[nt][3] * zh.y;
          }
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          dl += __shfl_xor_sync(FULL, dl, o);
          dh += __shfl_xor_sync(FULL, dh, o);
        }
        if (t == 0) {
          kk[r0 + g] = dl * (1.f / C);
          kk[r0 + g + 8] = dh * (1.f / C);
        }
      } else {
        // 4'. channel-owned partial dots: rows rr x this warp's channels, then the 8 partials of a row in warp order
#pragma unroll 1
        for (int rr = 0; rr < TR; rr += 16) {
          uint32_t a[MT][4];
          load_ag(rr, a);
          float pl = 0.f, ph = 0.f;
#pragma unroll
          for (int ng = 0; ng < NG; ++ng) {
            const int c0 = warp * CW + ng * 16;
            uint32_t zf[4];
            ldsm4(zf, zs + zoff<C>(rr + (lane & 15), c0 + ((lane >> 4) << 3)));
            float d[2][4];
            dzh_mma(a, wr[ng], d);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
              const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
              pl += d[nt][0] * zl.x + d[nt][1] * zl.y;
              ph += d[nt][2] * zh.x + d[nt][3] * zh.y;
            }
          }
#pragma unroll
          for (int o = 1; o <= 2; o <<= 1) {
            pl += __shfl_xor_sync(FULL, pl, o);
            ph += __shfl_xor_sync(FULL, ph, o);
          }
          if (t == 0) {
            red[warp * TR + rr + g] = pl;
            red[warp * TR + rr + g + 8] = ph;
          }
        }
        __syncthreads();
        if (tid < TR) {
          float s = 0.f;
#pragma unroll
          for (int w = 0; w < BW; ++w) s += red[w * TR + tid];
          kk[tid] = s * (1.f / C);
        }
      }
      __syncthreads();   // kk complete; every warp's zh reads (Gz, dot) are done: dz may overwrite zh
      // 5. dz = rstd (dzh - zh dot / C) (+ dpass) for all rows x this warp's channels, over zh in shared memory. dpass at the
      //    accumulator positions (rows rr + g / + 8, channels c0 + 2t / + 8), loaded one row tile ahead (L2: prefetched at tile start)
      auto dz_rows = [&](int rr, const uint32_t (&p)[NG][4]) {
        uint32_t a[MT][4];
        load_ag(rr, a);
        const float rl = rs[rr + g], rh = rs[rr + g + 8], kl = kk[rr + g], kh = kk[rr + g + 8];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
          const int c0 = warp * CW + ng * 16;
          uint32_t zf[4];
          ldsm4(zf, zs + zoff<C>(rr + (lane & 15), c0 + ((lane >> 4) << 3)));
          float d[2][4];
          dzh_mma(a, wr[ng], d);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
            const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
            __nv_bfloat162 ol = __floats2bfloat162_rn(rl * (d[nt][0] - zl.x * kl), rl * (d[nt][1] - zl.y * kl));
            __nv_bfloat162 oh = __floats2bfloat162_rn(rh * (d[nt][2] - zh.x * kh), rh * (d[nt][3] - zh.y * kh));
            if (dpass) {   // bwd_tc step 6: the bf16 dz + dpass in fp32, rounded
              const float2 fa = __bfloat1622float2(ol), fb = __bfloat1622float2(oh);
              const float2 pa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p[ng][2 * nt]));
              const float2 pb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p[ng][2 * nt + 1]));
              ol = __floats2bfloat162_rn(fa.x + pa.x, fa.y + pa.y);
              oh = __floats2bfloat162_rn(fb.x + pb.x, fb.y + pb.y);
            }
            zf[2 * nt] = *reinterpret_cast<uint32_t*>(&ol);
            zf[2 * nt + 1] = *reinterpret_cast<uint32_t*>(&oh);
          }
          stsm4(zs + zoff<C>(rr + (lane & 15), c0 + ((lane >> 4) << 3)), zf);
        }
      };
      if constexpr (PF3) {   // the ring: row tile rt + 2 issued while rt is computed
#pragma unroll
        for (int rt = 0; rt < TR / 16; ++rt) {
          if (dpass && rt + 2 < TR / 16) load_dpf((rt + 2) * 16, pq[(rt + 2) % 3]);
          dz_rows(rt * 16, pq[rt % 3]);
        }
      } else {
        uint32_t p0[NG][4] = {}, p1[NG][4] = {};
        if (dpass) load_dpf(0, p0);
#pragma unroll 1
        for (int rr = 0; rr < TR; rr += 32) {
          if (dpass) load_dpf(rr + 16, p1);
          dz_rows(rr, p0);
          if (dpass && rr + 32 < TR) load_dpf(rr + 32, p0);
          dz_rows(rr + 16, p1);
        }
      }
      __syncthreads();   // every channel slice of dz is in shared memory
      // 6. the warp's 16 rows of dz, coalesced
      constexpr int PER = 16 * C / 8 / 32;
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = r0 + q / (C / 8), cc = q % (C / 8);
        *reinterpret_cast<uint4*>(dz + (row0 + r) * C + cc * 8) = *reinterpret_cast<const uint4*>(cur + zoff<C>(r, cc * 8));
      }
    }
    __syncthreads();   // the buffer and the dT tile are free
    issue(tt + 2LL * gridDim.x, buf);
  }
  cp_wait<0>();
  float* dst = gz_part + static_cast<long long>(blockIdx.x) * HP * C;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int ng = 0; ng < NG; ++ng)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c = warp * CW + ng * 16 + nt * 8 + 2 * t, h = mt * 16 + g;
        dst[h * C + c] = gz[mt][ng][nt][0];
        dst[h * C + c + 1] = gz[mt][ng][nt][1];
        dst[(h + 8) * C + c] = gz[mt][ng][nt][2];
        dst[(h + 8) * C + c + 1] = gz[mt][ng][nt][3];
      }
}

// ------------------------------------------------------------------------------------------------------------ backward, 16 warps
// bwd_tc's tile (128 keys of one (b, i), z double buffered by cp.async, dT one tile ahead in registers) and its arithmetic statement
// for statement (dz and the Gz partials bitwise equal), on 16 warps instead of 8 (bwd_tc is latency bound at 2 warps per scheduler).
// Warp w = (row group rw = w & 7: rows [16 rw, 16 rw + 16); half hw = w >> 3). Per tile:
//   A  hw 0: rstd of its rows (bwd_tc step 1)              | hw 1: the masked dT tile from its registers (step 2b)
//   B  zh = z rstd in place, the warp's rows x its channel half
//   C  hw 0: dot_r = sum_c dzh zh over all C (step 4) -> kk | hw 1: Gz over channels [rw C/8, (rw+1) C/8) (step 3)
//   D  dz = rstd (dzh - zh dot / C) (+ dpass) for the warp's rows x its channel half (steps 5, 6)
// One owner per reduction (rstd, dot, Gz) keeps every summation order of bwd_tc.
constexpr int BW3 = 16;
template <int C, int HP>
constexpr int bwd3_smem() { return bwd_smem<C, HP>() + TR * 4; }

template <int C, int HG, int G>
__global__ void __launch_bounds__(BW3 * 32, 1) bwd3_tc(const __nv_bfloat16* __restrict__ z, const bool* __restrict__ m,
                                                       const __nv_bfloat16* __restrict__ wt, const __nv_bfloat16* __restrict__ dT,
                                                       const __nv_bfloat16* __restrict__ dpass, __nv_bfloat16* __restrict__ dz,
                                                       float* __restrict__ gz_part, int B, int N, float eps) {
  constexpr int HT = Heads<HG, G>::HT, HP = Heads<HG, G>::HP, MT = HP / 16;
  constexpr int NTH = BW3 * 32;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* zb = smem;                                                          // [2][TR][C] swizzled
  __nv_bfloat16* gm = reinterpret_cast<__nv_bfloat16*>(smem + 2 * TR * C * 2); // [HP][GS] masked dT, heads x keys
  __nv_bfloat16* sWt = gm + HP * GS;                                           // [C][HP] W'^T
  float* rs = reinterpret_cast<float*>(sWt + C * HP);                          // [TR]
  bool* smk = reinterpret_cast<bool*>(rs + TR);                                // [TR] the tile's key mask
  float* kk = reinterpret_cast<float*>(smk + TR);                              // [TR] dot / C per row
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int rw = warp & 7, hw = warp >> 3, ht = tid & 255;                     // ht: thread index within the half
  for (int idx = tid; idx < C * HP; idx += NTH) sWt[idx] = wt[idx];
  for (int idx = tid; idx < HP * GS; idx += NTH) gm[idx] = __float2bfloat16_rn(0.f);
  constexpr int CW = C / 8;            // Gz channels per hw-1 warp (48 / 32)
  constexpr int NG = CW / 16;
  constexpr int GPT = (HT * TR / 2 + 255) / 256;   // dT pairs per hw-1 thread per tile
  constexpr int CH = C / 2;            // channels per half
  constexpr int QH = CH / 8;           // 16-byte chunks per row half
  float gz[MT][NG][2][4] = {};

  const int tpr = N / TR;
  const long long tiles = static_cast<long long>(B) * N * tpr;
  auto issue = [&](long long tt, int buf) {
    if (tt < tiles) {
      const long long bi = tt / tpr;
      const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
      if (m[bi]) {
        const uint32_t base = smem_u32(zb + buf * TR * C * 2);
#pragma unroll 4
        for (int q = tid; q < TR * C / 8; q += NTH) {
          const int r = q / (C / 8), cc = q % (C / 8);
          cp16(base + zoff<C>(r, cc * 8), z + ((bi * N + j0 + r) * C + cc * 8), m[static_cast<long long>(b) * N + j0 + r]);
        }
      }
    }
    cp_commit();
  };
  const long long plane = static_cast<long long>(N) * N;
  __nv_bfloat162 gr[GPT];
  auto load_g = [&](long long tt) {
    if (tt >= tiles || hw == 0) return;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N), i = static_cast<int>(bi % N);
    if (!m[bi]) return;
#pragma unroll
    for (int q = 0; q < GPT; ++q) {
      const int idx = ht + q * 256;
      if (idx < HT * TR / 2) {
        const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2)), gi = hh / HG, hl = hh % HG;
        gr[q] = *reinterpret_cast<const __nv_bfloat162*>(dT + ((static_cast<long long>(gi) * B + b) * HG + hl) * plane +
                                                          static_cast<long long>(i) * N + j0 + jj);
      }
    }
  };
  long long tt = blockIdx.x;
  issue(tt, 0);
  issue(tt + gridDim.x, 1);
  load_g(tt);
  __syncthreads();
  for (int it = 0; tt < tiles; tt += gridDim.x, ++it) {
    const int buf = it & 1;
    const long long bi = tt / tpr;
    const int j0 = static_cast<int>(tt % tpr) * TR, b = static_cast<int>(bi / N);
    const bool live = m[bi];
    if (tid < TR) smk[tid] = m[static_cast<long long>(b) * N + j0 + tid];
    if (dpass && lane < 16 && live) {   // the warp's 16 dz rows x its channel half will add dpass: pull them into L2 now
      const __nv_bfloat16* src = dpass + (bi * N + j0 + rw * 16 + lane) * C + hw * CH;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(CH * 2) : "memory");
    }
    cp_wait<1>();
    __syncthreads();
    const bool* mb = smk;
    if (!live) {
      for (int q = tid; q < TR * C / 8; q += NTH) {
        const int r = q / (C / 8), cc = q % (C / 8);
        const long long o = (bi * N + j0 + r) * C + cc * 8;
        *reinterpret_cast<uint4*>(dz + o) = dpass ? *reinterpret_cast<const uint4*>(dpass + o) : make_uint4(0, 0, 0, 0);
      }
    } else {
      uint8_t* cur = zb + buf * TR * C * 2;
      const uint32_t zs = smem_u32(cur);
      const int r0 = rw * 16;
      if (hw == 0) {   // A: rstd of the warp's 16 rows
        float sl = 0.f, sh = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < C; k0 += 16) {
          uint32_t a[4];
          ldsm4(a, zs + zoff<C>(r0 + (lane & 15), k0 + ((lane >> 4) << 3)));
          sl += sq2(a[0]) + sq2(a[2]);
          sh += sq2(a[1]) + sq2(a[3]);
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          sl += __shfl_xor_sync(FULL, sl, o);
          sh += __shfl_xor_sync(FULL, sh, o);
        }
        if (t == 0) {
          rs[r0 + g] = mb[r0 + g] ? rsqrtf(sl * (1.f / C) + eps) : 0.f;
          rs[r0 + g + 8] = mb[r0 + g + 8] ? rsqrtf(sh * (1.f / C) + eps) : 0.f;
        }
      } else {         // A: masked dT tile [h][j] from the prefetched registers
#pragma unroll
        for (int q = 0; q < GPT; ++q) {
          const int idx = ht + q * 256;
          if (idx < HT * TR / 2) {
            const int hh = idx / (TR / 2), jj = 2 * (idx % (TR / 2));
            const float2 f = __bfloat1622float2(gr[q]);
            *reinterpret_cast<__nv_bfloat162*>(gm + hh * GS + jj) = __floats2bfloat162_rn(mb[jj] ? f.x : 0.f, mb[jj + 1] ? f.y : 0.f);
          }
        }
      }
      __syncthreads();
      // B: zh = z rstd in place, the warp's rows x its channel half
#pragma unroll 4
      for (int q = lane; q < 16 * QH; q += 32) {
        const int r = r0 + q / QH, cc = hw * QH + q % QH;
        uint4* p = reinterpret_cast<uint4*>(cur + zoff<C>(r, cc * 8));
        uint4 v = *p;
        __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&v);
        const float s = rs[r];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(h2[k]);
          h2[k] = __floats2bfloat162_rn(f.x * s, f.y * s);
        }
        *p = v;
      }
      __syncthreads();
      uint32_t ag[MT][4];   // A = G[j][h] of the warp's rows (ldmatrix.trans of gm)
#pragma unroll
      for (int ks = 0; ks < MT; ++ks)
        ldsm4t(ag[ks], smem_u32(gm + (ks * 16 + (lane & 7) + ((lane >> 4) << 3)) * GS + r0 + (((lane >> 3) & 1) << 3)));
      auto dzh_tile = [&](int c0, float (&d)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int k = 0; k < 4; ++k) d[nt][k] = 0.f;
#pragma unroll
        for (int ks = 0; ks < MT; ++ks) {
          uint32_t bw[4];
          ldsm4(bw, smem_u32(sWt + (c0 + (lane & 7) + ((lane >> 4) << 3)) * HP + ks * 16 + (((lane >> 3) & 1) << 3)));
          mma(d[0], ag[ks], bw[0], bw[1]);
          mma(d[1], ag[ks], bw[2], bw[3]);
        }
      };
      if (hw == 1) {   // C: Gz[h, c] += sum_j G[h, j] zh[j, c] for channels [rw CW, (rw + 1) CW)
#pragma unroll 2
        for (int k0 = 0; k0 < TR; k0 += 16) {
          uint32_t a[MT][4];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ldsm4(a[mt], smem_u32(gm + (mt * 16 + (lane & 15)) * GS + k0 + ((lane >> 4) << 3)));
#pragma unroll
          for (int ng = 0; ng < NG; ++ng) {
            uint32_t bz[4];
            ldsm4t(bz, zs + zoff<C>(k0 + (lane & 7) + (((lane >> 3) & 1) << 3), rw * CW + ng * 16 + ((lane >> 4) << 3)));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma(gz[mt][ng][0], a[mt], bz[0], bz[1]);
              mma(gz[mt][ng][1], a[mt], bz[2], bz[3]);
            }
          }
        }
      } else {         // C: dot = sum_c dzh_c zh_c of the warp's rows
        float dl = 0.f, dh = 0.f;
#pragma unroll 2
        for (int c0 = 0; c0 < C; c0 += 16) {
          float d[2][4];
          dzh_tile(c0, d);
          uint32_t zf[4];
          ldsm4(zf, zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
            const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
            dl += d[nt][0] * zl.x + d[nt][1] * zl.y;
            dh += d[nt][2] * zh.x + d[nt][3] * zh.y;
          }
        }
#pragma unroll
        for (int o = 1; o <= 2; o <<= 1) {
          dl += __shfl_xor_sync(FULL, dl, o);
          dh += __shfl_xor_sync(FULL, dh, o);
        }
        if (t == 0) {
          kk[r0 + g] = dl * (1.f / C);
          kk[r0 + g + 8] = dh * (1.f / C);
        }
      }
      __syncthreads();   // every warp's Gz reads of the tile are done (dz may overwrite zh); kk complete
      const float rl = rs[r0 + g], rh = rs[r0 + g + 8], kl = kk[r0 + g], kh = kk[r0 + g + 8];
      constexpr int PER = 16 * QH / 32;
      uint4 dp[PER];   // the warp's dpass rows x half, in flight during step D
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = r0 + q / QH, cc = hw * QH + q % QH;
        dp[k] = dpass ? *reinterpret_cast<const uint4*>(dpass + (bi * N + j0 + r) * C + cc * 8) : make_uint4(0, 0, 0, 0);
      }
      // D: dz = rstd (dzh - zh dot / C) over zh in shared memory, the warp's channel half
#pragma unroll 2
      for (int c0 = hw * CH; c0 < hw * CH + CH; c0 += 16) {
        float d[2][4];
        dzh_tile(c0, d);
        uint32_t zf[4];
        ldsm4(zf, zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt]));
          const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&zf[2 * nt + 1]));
          __nv_bfloat162 ol = __floats2bfloat162_rn(rl * (d[nt][0] - zl.x * kl), rl * (d[nt][1] - zl.y * kl));
          __nv_bfloat162 oh = __floats2bfloat162_rn(rh * (d[nt][2] - zh.x * kh), rh * (d[nt][3] - zh.y * kh));
          zf[2 * nt] = *reinterpret_cast<uint32_t*>(&ol);
          zf[2 * nt + 1] = *reinterpret_cast<uint32_t*>(&oh);
        }
        stsm4(zs + zoff<C>(r0 + (lane & 15), c0 + ((lane >> 4) << 3)), zf);
      }
      __syncwarp();
      // the warp's 16 rows x half of dz (+ dpass), coalesced
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = r0 + q / QH, cc = hw * QH + q % QH;
        const long long o = (bi * N + j0 + r) * C + cc * 8;
        uint4 v = *reinterpret_cast<const uint4*>(cur + zoff<C>(r, cc * 8));
        if (dpass) {
          const uint4 p = dp[k];
          __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&v);
          const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&p);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 fa = __bfloat1622float2(a2[e]), fp = __bfloat1622float2(p2[e]);
            a2[e] = __floats2bfloat162_rn(fa.x + fp.x, fa.y + fp.y);
          }
        }
        *reinterpret_cast<uint4*>(dz + o) = v;
      }
    }
    __syncthreads();   // the buffer and the dT tile are free
    issue(tt + 2LL * gridDim.x, buf);
    load_g(tt + gridDim.x);
  }
  cp_wait<0>();
  if (hw == 1) {
    float* dst = gz_part + static_cast<long long>(blockIdx.x) * HP * C;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int ng = 0; ng < NG; ++ng)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int c = rw * CW + ng * 16 + nt * 8 + 2 * t, h = mt * 16 + g;
          dst[h * C + c] = gz[mt][ng][nt][0];
          dst[h * C + c + 1] = gz[mt][ng][nt][1];
          dst[(h + 8) * C + c] = gz[mt][ng][nt][2];
          dst[(h + 8) * C + c + 1] = gz[mt][ng][nt][3];
        }
  }
}

// ---------------------------------------------------------------------------------------------------------------- backward, warp form
// Each warp owns chunks of 16 keys of one (b, i) as the forward (private double-buffered z rows, no CTA barriers): rstd from the A
// fragments, G (masked dT) fragments straight from global, dzh = G W' on the MMAs, dz = dpass + rstd (dzh - zh mean(dzh zh)) written
// over the chunk's z and stored coalesced; the chunk's dpass rows are loaded into registers before the chunk's math (latency hidden).
// Gs = G rstd goes out [HT, M] bf16 for Gz = Gs z (one cuBLAS GEMM on the host).
template <int C, int HP>
constexpr int bwd2_smem() { return C * HP * 2 + FW * 2 * 16 * C * 2; }

template <int C, int HG, int G>
__global__ void __launch_bounds__(FW * 32, 1) bwd2_tc(const __nv_bfloat16* __restrict__ z, const bool* __restrict__ m,
                                                      const __nv_bfloat16* __restrict__ wt, const __nv_bfloat16* __restrict__ dT,
                                                      const __nv_bfloat16* __restrict__ dpass, __nv_bfloat16* __restrict__ dz,
                                                      __nv_bfloat16* __restrict__ gs, int B, int N, float eps) {
  constexpr int HT = Heads<HG, G>::HT, HP = Heads<HG, G>::HP, KS = HP / 16;
  constexpr int PER = 16 * C / 8 / 32;   // 16-byte row chunks per lane (24 / 16)
  extern __shared__ __align__(128) uint8_t smem[];
  __nv_bfloat16* sWt = reinterpret_cast<__nv_bfloat16*>(smem);     // [C][HP]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  uint8_t* zb = smem + C * HP * 2 + warp * (2 * 16 * C * 2);
  for (int idx = threadIdx.x; idx < C * HP; idx += FW * 32) sWt[idx] = wt[idx];
  __syncthreads();
  const int cpr = N / 16;
  const long long chunks = static_cast<long long>(B) * N * cpr;
  const long long stride = static_cast<long long>(gridDim.x) * FW;
  const long long plane = static_cast<long long>(N) * N;
  const long long M = static_cast<long long>(B) * plane;
  auto issue = [&](long long ch, int buf) {
    const long long bi = ch / cpr;
    const int j0 = static_cast<int>(ch % cpr) * 16, b = static_cast<int>(bi / N);
    if (m[bi]) {
      const uint32_t base = smem_u32(zb + buf * 16 * C * 2);
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = q / (C / 8), cc = q % (C / 8);
        cp16(base + zoff<C>(r, cc * 8), z + ((bi * N + j0 + r) * C + cc * 8), m[static_cast<long long>(b) * N + j0 + r]);
      }
    }
    cp_commit();
  };
  long long ch = static_cast<long long>(blockIdx.x) * FW + warp;
  if (ch < chunks) issue(ch, 0); else cp_commit();
  for (int it = 0; ch < chunks; ch += stride, ++it) {
    const long long nx = ch + stride;
    if (nx < chunks) issue(nx, (it + 1) & 1); else cp_commit();
    const long long bi = ch / cpr;
    const int j0 = static_cast<int>(ch % cpr) * 16, b = static_cast<int>(bi / N), i = static_cast<int>(bi % N);
    const long long row0 = bi * N + j0;     // token index of the chunk's first row
    uint4 dp[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int q = lane + 32 * k, r = q / (C / 8), cc = q % (C / 8);
      dp[k] = dpass ? *reinterpret_cast<const uint4*>(dpass + (row0 + r) * C + cc * 8) : make_uint4(0, 0, 0, 0);
    }
    if (!m[bi]) {
      cp_wait<1>();
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        const int q = lane + 32 * k, r = q / (C / 8), cc = q % (C / 8);
        *reinterpret_cast<uint4*>(dz + (row0 + r) * C + cc * 8) = dp[k];
      }
      for (int q = lane; q < HT * 2; q += 32) {
        const int hh = q >> 1, half = q & 1;
        *reinterpret_cast<uint4*>(gs + hh * M + row0 + half * 8) = make_uint4(0, 0, 0, 0);
      }
      __syncwarp();
      continue;
    }
    // G fragments (A operand, rows = keys, k = heads) straight from dT, masked by m_j
    const bool ml = m[static_cast<long long>(b) * N + j0 + g], mh = m[static_cast<long long>(b) * N + j0 + g + 8];
    uint32_t ag[KS][4];
    auto gval = [&](int hh, int r, bool ok) -> __nv_bfloat16 {
      if (!ok || hh >= HT) return __float2bfloat16_rn(0.f);
      const int gi = hh / HG, hl = hh % HG;
      return dT[((static_cast<long long>(gi) * B + b) * HG + hl) * plane + static_cast<long long>(i) * N + j0 + r];
    };
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int h0 = ks * 16 + 2 * t;
      __nv_bfloat162 v;
      v = __halves2bfloat162(gval(h0, g, ml), gval(h0 + 1, g, ml));                 ag[ks][0] = *reinterpret_cast<uint32_t*>(&v);
      v = __halves2bfloat162(gval(h0, g + 8, mh), gval(h0 + 1, g + 8, mh));         ag[ks][1] = *reinterpret_cast<uint32_t*>(&v);
      v = __halves2bfloat162(gval(h0 + 8, g, ml), gval(h0 + 9, g, ml));             ag[ks][2] = *reinterpret_cast<uint32_t*>(&v);
      v = __halves2bfloat162(gval(h0 + 8, g + 8, mh), gval(h0 + 9, g + 8, mh));     ag[ks][3] = *reinterpret_cast<uint32_t*>(&v);
    }
    cp_wait<1>();
    __syncwarp();
    uint8_t* cur = zb + (it & 1) * 16 * C * 2;
    const uint32_t zs = smem_u32(cur);
    float sl = 0.f, sh = 0.f;
#pragma unroll 4
    for (int k0 = 0; k0 < C; k0 += 16) {
      uint32_t a[4];
      ldsm4(a, zs + zoff<C>(lane & 15, k0 + ((lane >> 4) << 3)));
      sl += sq2(a[0]) + sq2(a[2]);
      sh += sq2(a[1]) + sq2(a[3]);
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
      sl += __shfl_xor_sync(FULL, sl, o);
      sh += __shfl_xor_sync(FULL, sh, o);
    }
    const float rl = ml ? rsqrtf(sl * (1.f / C) + eps) : 0.f, rh = mh ? rsqrtf(sh * (1.f / C) + eps) : 0.f;
    // Gs = G rstd: this thread's heads (2t, 2t+1, 2t+8, 2t+9 per 16) for rows g, g + 8
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ag[ks][q]));
        const int hh = ks * 16 + 2 * t + ((q >> 1) << 3), r = g + ((q & 1) << 3);
        const float rr = (q & 1) ? rh : rl;
        if (hh < HT) gs[hh * M + row0 + r] = __float2bfloat16_rn(f.x * rr);
        if (hh + 1 < HT) gs[(hh + 1) * M + row0 + r] = __float2bfloat16_rn(f.y * rr);
      }
    auto dzh_tile = [&](int c0, float (&d)[2][4]) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) d[nt][k] = 0.f;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t bw[4];
        ldsm4(bw, smem_u32(sWt + (c0 + (lane & 7) + ((lane >> 4) << 3)) * HP + ks * 16 + (((lane >> 3) & 1) << 3)));
        mma(d[0], ag[ks], bw[0], bw[1]);
        mma(d[1], ag[ks], bw[2], bw[3]);
      }
    };
    float dl = 0.f, dh = 0.f;
#pragma unroll 2
    for (int c0 = 0; c0 < C; c0 += 16) {
      float d[2][4];
      dzh_tile(c0, d);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c = c0 + nt * 8 + 2 * t;
        const float2 zl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cur + zoff<C>(g, c)));
        const float2 zh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cur + zoff<C>(g + 8, c)));
        dl += d[nt][0] * zl.x + d[nt][1] * zl.y;
        dh += d[nt][2] * zh.x + d[nt][3] * zh.y;
      }
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
      dl += __shfl_xor_sync(FULL, dl, o);
      dh += __shfl_xor_sync(FULL, dh, o);
    }
    // dz = rstd dzh - z rstd^3 (sum dzh z) / C   (zh = z rstd)
    const float kl = rl * rl * rl * dl * (1.f / C), kh = rh * rh * rh * dh * (1.f / C);
#pragma unroll 2
    for (int c0 = 0; c0 < C; c0 += 16) {
      float d[2][4];
      dzh_tile(c0, d);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c = c0 + nt * 8 + 2 * t;
        __nv_bfloat162* pl = reinterpret_cast<__nv_bfloat162*>(cur + zoff<C>(g, c));
        __nv_bfloat162* ph = reinterpret_cast<__nv_bfloat162*>(cur + zoff<C>(g + 8, c));
        const float2 zl = __bfloat1622float2(*pl), zh = __bfloat1622float2(*ph);
        *pl = __floats2bfloat162_rn(rl * d[nt][0] - zl.x * kl, rl * d[nt][1] - zl.y * kl);
        *ph = __floats2bfloat162_rn(rh * d[nt][2] - zh.x * kh, rh * d[nt][3] - zh.y * kh);
      }
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < PER; ++k) {
      const int q = lane + 32 * k, r = q / (C / 8), cc = q % (C / 8);
      uint4 v = *reinterpret_cast<const uint4*>(cur + zoff<C>(r, cc * 8));
      if (dpass) {
        __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&v);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&dp[k]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 fa = __bfloat1622float2(a2[e]), fp = __bfloat1622float2(p2[e]);
          a2[e] = __floats2bfloat162_rn(fa.x + fp.x, fa.y + fp.y);
        }
      }
      *reinterpret_cast<uint4*>(dz + (row0 + r) * C + cc * 8) = v;
    }
    __syncwarp();
  }
  cp_wait<0>();
}


int sm_count() {
  int dev = 0, n = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  return n;
}

#define DISPATCH(C_, HG_, G_, ...)                                                                          \
  if (C_ == 384 && HG_ == 12 && G_ == 1) { constexpr int C = 384, HG = 12, G = 1; __VA_ARGS__; }            \
  else if (C_ == 384 && HG_ == 12 && G_ == 2) { constexpr int C = 384, HG = 12, G = 2; __VA_ARGS__; }       \
  else if (C_ == 256 && HG_ == 12 && G_ == 1) { constexpr int C = 256, HG = 12, G = 1; __VA_ARGS__; }       \
  else if (C_ == 256 && HG_ == 12 && G_ == 2) { constexpr int C = 256, HG = 12, G = 2; __VA_ARGS__; }       \
  else if (C_ == 384 && HG_ == 16 && G_ == 1) { constexpr int C = 384, HG = 16, G = 1; __VA_ARGS__; }       \
  else if (C_ == 256 && HG_ == 16 && G_ == 1) { constexpr int C = 256, HG = 16, G = 1; __VA_ARGS__; }       \
  else if (C_ == 384 && HG_ == 16 && G_ == 2) { constexpr int C = 384, HG = 16, G = 2; __VA_ARGS__; }       \
  else if (C_ == 256 && HG_ == 16 && G_ == 2) { constexpr int C = 256, HG = 16, G = 2; __VA_ARGS__; }       \
  else TORCH_CHECK(false, "attn_bias_tc: C in {256, 384}, heads per block in {12, 16}, blocks in {1, 2}");

}  // namespace

// wp: [HP, C] bf16 (W' rows of all blocks, zero padded); out: [G, B, HG, N, N] bf16 or fp32
void fwd(torch::Tensor z, torch::Tensor m, torch::Tensor wp, torch::Tensor out, int64_t HG, int64_t G, double eps) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.is_contiguous() && z.dim() == 4, "z: contiguous bf16 [B, N, N, C]");
  const int B = z.size(0), N = z.size(1), C = z.size(3);
  TORCH_CHECK(N % 16 == 0, "N % 16");
  TORCH_CHECK(m.scalar_type() == torch::kBool && m.is_contiguous() && m.numel() == (long long)B * N, "m: bool [B, N]");
  const int HP = HG * G <= 16 ? 16 : 32;
  TORCH_CHECK(wp.scalar_type() == torch::kBFloat16 && wp.is_contiguous() && wp.size(0) == HP && wp.size(1) == C, "wp: bf16 [HP, C]");
  const bool f32 = out.scalar_type() == torch::kFloat;
  TORCH_CHECK((f32 || out.scalar_type() == torch::kBFloat16) && out.is_contiguous() && out.numel() == (long long)G * B * HG * N * N,
              "out: bf16 | fp32 [G, B, HG, N, N]");
  const at::cuda::CUDAGuard guard(z.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const long long chunks = (long long)B * N * (N / 16);
  DISPATCH(C, (int)HG, (int)G, {
    constexpr int bytes = fwd_smem<C, Heads<HG, G>::HP>();
    const int grid = (int)std::min<long long>((chunks + FW - 1) / FW, (long long)sm_count());
    auto zp = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr());
    auto wpp = reinterpret_cast<const __nv_bfloat16*>(wp.data_ptr());
    if (f32) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(fwd_tc<C, HG, G, float>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      fwd_tc<C, HG, G, float><<<grid, FW * 32, bytes, stream>>>(zp, m.data_ptr<bool>(), wpp, out.data_ptr<float>(), B, N, (float)eps);
    } else {
      C10_CUDA_CHECK(cudaFuncSetAttribute(fwd_tc<C, HG, G, __nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      fwd_tc<C, HG, G, __nv_bfloat16><<<grid, FW * 32, bytes, stream>>>(zp, m.data_ptr<bool>(), wpp,
                                                                        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), B, N, (float)eps);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// wt: [C, HP] bf16 (W'^T); dT: [G, B, HG, N, N] bf16; dpass: [B, N, N, C] bf16 or an empty tensor; returns dz, Gz partials [grid, HP, C]
std::vector<torch::Tensor> bwd(torch::Tensor z, torch::Tensor m, torch::Tensor wt, torch::Tensor dT, torch::Tensor dpass, int64_t HG, int64_t G,
                               double eps) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.is_contiguous() && z.dim() == 4, "z: contiguous bf16 [B, N, N, C]");
  const int B = z.size(0), N = z.size(1), C = z.size(3);
  TORCH_CHECK(N % TR == 0, "N % 128");
  TORCH_CHECK(m.scalar_type() == torch::kBool && m.is_contiguous() && m.numel() == (long long)B * N, "m: bool [B, N]");
  const int HP = HG * G <= 16 ? 16 : 32;
  TORCH_CHECK(wt.scalar_type() == torch::kBFloat16 && wt.is_contiguous() && wt.size(0) == C && wt.size(1) == HP, "wt: bf16 [C, HP]");
  TORCH_CHECK(dT.scalar_type() == torch::kBFloat16 && dT.is_contiguous() && dT.numel() == (long long)G * B * HG * N * N, "dT: bf16 [G, B, HG, N, N]");
  const bool pass = dpass.numel() > 0;
  if (pass) TORCH_CHECK(dpass.scalar_type() == torch::kBFloat16 && dpass.is_contiguous() && dpass.numel() == z.numel(), "dpass like z");
  const at::cuda::CUDAGuard guard(z.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const long long tiles = (long long)B * N * (N / TR);
  const int grid = (int)std::min<long long>(tiles, sm_count());
  auto dz = torch::empty_like(z);
  auto gzp = torch::empty({grid, HP, C}, z.options().dtype(torch::kFloat32));
  DISPATCH(C, (int)HG, (int)G, {
    constexpr int bytes = bwd_smem<C, Heads<HG, G>::HP>();
    static bool attr = false;
    if (!attr) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(bwd_tc<C, HG, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      attr = true;
    }
    bwd_tc<C, HG, G><<<grid, BW * 32, bytes, stream>>>(reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()), m.data_ptr<bool>(),
                                                       reinterpret_cast<const __nv_bfloat16*>(wt.data_ptr()),
                                                       reinterpret_cast<const __nv_bfloat16*>(dT.data_ptr()),
                                                       pass ? reinterpret_cast<const __nv_bfloat16*>(dpass.data_ptr()) : nullptr,
                                                       reinterpret_cast<__nv_bfloat16*>(dz.data_ptr()), gzp.data_ptr<float>(), B, N, (float)eps);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dz, gzp};
}

// bwd3: bwd with the 16-warp kernel (bwd3_tc), the same outputs bit for bit
std::vector<torch::Tensor> bwd3(torch::Tensor z, torch::Tensor m, torch::Tensor wt, torch::Tensor dT, torch::Tensor dpass, int64_t HG, int64_t G,
                               double eps) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.is_contiguous() && z.dim() == 4, "z: contiguous bf16 [B, N, N, C]");
  const int B = z.size(0), N = z.size(1), C = z.size(3);
  TORCH_CHECK(N % TR == 0, "N % 128");
  TORCH_CHECK(m.scalar_type() == torch::kBool && m.is_contiguous() && m.numel() == (long long)B * N, "m: bool [B, N]");
  const int HP = HG * G <= 16 ? 16 : 32;
  TORCH_CHECK(wt.scalar_type() == torch::kBFloat16 && wt.is_contiguous() && wt.size(0) == C && wt.size(1) == HP, "wt: bf16 [C, HP]");
  TORCH_CHECK(dT.scalar_type() == torch::kBFloat16 && dT.is_contiguous() && dT.numel() == (long long)G * B * HG * N * N, "dT: bf16 [G, B, HG, N, N]");
  const bool pass = dpass.numel() > 0;
  if (pass) TORCH_CHECK(dpass.scalar_type() == torch::kBFloat16 && dpass.is_contiguous() && dpass.numel() == z.numel(), "dpass like z");
  const at::cuda::CUDAGuard guard(z.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const long long tiles = (long long)B * N * (N / TR);
  const int grid = (int)std::min<long long>(tiles, sm_count());
  auto dz = torch::empty_like(z);
  auto gzp = torch::empty({grid, HP, C}, z.options().dtype(torch::kFloat32));
  DISPATCH(C, (int)HG, (int)G, {
    constexpr int bytes = bwd3_smem<C, Heads<HG, G>::HP>();
    static bool attr = false;
    if (!attr) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(bwd3_tc<C, HG, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      attr = true;
    }
    bwd3_tc<C, HG, G><<<grid, BW3 * 32, bytes, stream>>>(reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()), m.data_ptr<bool>(),
                                                       reinterpret_cast<const __nv_bfloat16*>(wt.data_ptr()),
                                                       reinterpret_cast<const __nv_bfloat16*>(dT.data_ptr()),
                                                       pass ? reinterpret_cast<const __nv_bfloat16*>(dpass.data_ptr()) : nullptr,
                                                       reinterpret_cast<__nv_bfloat16*>(dz.data_ptr()), gzp.data_ptr<float>(), B, N, (float)eps);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dz, gzp};
}

// bwd4: bwd with the latency-trimmed kernel (bwd4_tc), the same outputs bit for bit
std::vector<torch::Tensor> bwd4(torch::Tensor z, torch::Tensor m, torch::Tensor wt, torch::Tensor dT, torch::Tensor dpass, int64_t HG, int64_t G,
                                double eps) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.is_contiguous() && z.dim() == 4, "z: contiguous bf16 [B, N, N, C]");
  const int B = z.size(0), N = z.size(1), C = z.size(3);
  TORCH_CHECK(N % TR == 0, "N % 128");
  TORCH_CHECK(m.scalar_type() == torch::kBool && m.is_contiguous() && m.numel() == (long long)B * N, "m: bool [B, N]");
  const int HP = HG * G <= 16 ? 16 : 32;
  TORCH_CHECK(wt.scalar_type() == torch::kBFloat16 && wt.is_contiguous() && wt.size(0) == C && wt.size(1) == HP, "wt: bf16 [C, HP]");
  TORCH_CHECK(dT.scalar_type() == torch::kBFloat16 && dT.is_contiguous() && dT.numel() == (long long)G * B * HG * N * N, "dT: bf16 [G, B, HG, N, N]");
  const bool pass = dpass.numel() > 0;
  if (pass) TORCH_CHECK(dpass.scalar_type() == torch::kBFloat16 && dpass.is_contiguous() && dpass.numel() == z.numel(), "dpass like z");
  const at::cuda::CUDAGuard guard(z.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const long long tiles = (long long)B * N * (N / TR);
  const int grid = (int)std::min<long long>(tiles, sm_count());
  auto dz = torch::empty_like(z);
  auto gzp = torch::empty({grid, HP, C}, z.options().dtype(torch::kFloat32));
  DISPATCH(C, (int)HG, (int)G, {
    constexpr int bytes = bwd4_smem<C, Heads<HG, G>::HP>();
    static bool attr = false;
    if (!attr) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(bwd4_tc<C, HG, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      attr = true;
    }
    bwd4_tc<C, HG, G><<<grid, BW * 32, bytes, stream>>>(reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()), m.data_ptr<bool>(),
                                                        reinterpret_cast<const __nv_bfloat16*>(wt.data_ptr()),
                                                        reinterpret_cast<const __nv_bfloat16*>(dT.data_ptr()),
                                                        pass ? reinterpret_cast<const __nv_bfloat16*>(dpass.data_ptr()) : nullptr,
                                                        reinterpret_cast<__nv_bfloat16*>(dz.data_ptr()), gzp.data_ptr<float>(), B, N, (float)eps);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dz, gzp};
}

// bwd5: bwd with the register-trimmed kernel (bwd5_tc; var = its VAR bits 0..3), the same outputs bit for bit
template <int C, int HG, int G, int VAR>
static void launch_bwd5(int grid, cudaStream_t stream, const torch::Tensor& z, const torch::Tensor& m, const torch::Tensor& wt,
                        const torch::Tensor& dT, const torch::Tensor& dpass, bool pass, torch::Tensor& dz, torch::Tensor& gzp, int B, int N,
                        float eps) {
  constexpr int bytes = bwd4_smem<C, Heads<HG, G>::HP>();
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(bwd5_tc<C, HG, G, VAR>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    attr = true;
  }
  bwd5_tc<C, HG, G, VAR><<<grid, BW * 32, bytes, stream>>>(reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()), m.data_ptr<bool>(),
                                                            reinterpret_cast<const __nv_bfloat16*>(wt.data_ptr()),
                                                            reinterpret_cast<const __nv_bfloat16*>(dT.data_ptr()),
                                                            pass ? reinterpret_cast<const __nv_bfloat16*>(dpass.data_ptr()) : nullptr,
                                                            reinterpret_cast<__nv_bfloat16*>(dz.data_ptr()), gzp.data_ptr<float>(), B, N, eps);
}
std::vector<torch::Tensor> bwd5(torch::Tensor z, torch::Tensor m, torch::Tensor wt, torch::Tensor dT, torch::Tensor dpass, int64_t HG, int64_t G,
                                double eps, int64_t var) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.is_contiguous() && z.dim() == 4, "z: contiguous bf16 [B, N, N, C]");
  const int B = z.size(0), N = z.size(1), C = z.size(3);
  TORCH_CHECK(N % TR == 0, "N % 128");
  TORCH_CHECK(m.scalar_type() == torch::kBool && m.is_contiguous() && m.numel() == (long long)B * N, "m: bool [B, N]");
  const int HP = HG * G <= 16 ? 16 : 32;
  TORCH_CHECK(wt.scalar_type() == torch::kBFloat16 && wt.is_contiguous() && wt.size(0) == C && wt.size(1) == HP, "wt: bf16 [C, HP]");
  TORCH_CHECK(dT.scalar_type() == torch::kBFloat16 && dT.is_contiguous() && dT.numel() == (long long)G * B * HG * N * N, "dT: bf16 [G, B, HG, N, N]");
  TORCH_CHECK(var >= 0 && var < 4, "bwd5 variant 0..3");
  const bool pass = dpass.numel() > 0;
  if (pass) TORCH_CHECK(dpass.scalar_type() == torch::kBFloat16 && dpass.is_contiguous() && dpass.numel() == z.numel(), "dpass like z");
  const at::cuda::CUDAGuard guard(z.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const long long tiles = (long long)B * N * (N / TR);
  const int grid = (int)std::min<long long>(tiles, sm_count());
  auto dz = torch::empty_like(z);
  auto gzp = torch::empty({grid, HP, C}, z.options().dtype(torch::kFloat32));
  TORCH_CHECK(C == 384 && HG == 12, "bwd5 (experiment): C 384, 12 heads per block");
  // variants 1..3 measured slower (job 46215: 0.93-0.96x of bwd_tc at G 2 + dpass) and are no longer instantiated
  TORCH_CHECK(var == 0, "bwd5: only variant 0 is built");
  if (G == 1) launch_bwd5<384, 12, 1, 0>(grid, stream, z, m, wt, dT, dpass, pass, dz, gzp, B, N, (float)eps);
  else launch_bwd5<384, 12, 2, 0>(grid, stream, z, m, wt, dT, dpass, pass, dz, gzp, B, N, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dz, gzp};
}

// bwd6: the channel-owned-dz kernel (bwd6_tc). var 0: bitwise as bwd_tc (all configs); var 1: + channel-owned dot (C 384, 12 heads;
// dz not bitwise: the dot's fp32 order)
template <int C, int HG, int G, int VAR>
static void launch_bwd6(int grid, cudaStream_t stream, const torch::Tensor& z, const torch::Tensor& m, const torch::Tensor& wt,
                        const torch::Tensor& dT, const torch::Tensor& dpass, bool pass, torch::Tensor& dz, torch::Tensor& gzp, int B, int N,
                        float eps) {
  constexpr int bytes = bwd6_smem<C, Heads<HG, G>::HP>();
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(bwd6_tc<C, HG, G, VAR>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    attr = true;
  }
  bwd6_tc<C, HG, G, VAR><<<grid, BW * 32, bytes, stream>>>(reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()), m.data_ptr<bool>(),
                                                            reinterpret_cast<const __nv_bfloat16*>(wt.data_ptr()),
                                                            reinterpret_cast<const __nv_bfloat16*>(dT.data_ptr()),
                                                            pass ? reinterpret_cast<const __nv_bfloat16*>(dpass.data_ptr()) : nullptr,
                                                            reinterpret_cast<__nv_bfloat16*>(dz.data_ptr()), gzp.data_ptr<float>(), B, N, eps);
}
std::vector<torch::Tensor> bwd6(torch::Tensor z, torch::Tensor m, torch::Tensor wt, torch::Tensor dT, torch::Tensor dpass, int64_t HG, int64_t G,
                                double eps, int64_t var) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.is_contiguous() && z.dim() == 4, "z: contiguous bf16 [B, N, N, C]");
  const int B = z.size(0), N = z.size(1), C = z.size(3);
  TORCH_CHECK(N % TR == 0, "N % 128");
  TORCH_CHECK(m.scalar_type() == torch::kBool && m.is_contiguous() && m.numel() == (long long)B * N, "m: bool [B, N]");
  const int HP = HG * G <= 16 ? 16 : 32;
  TORCH_CHECK(wt.scalar_type() == torch::kBFloat16 && wt.is_contiguous() && wt.size(0) == C && wt.size(1) == HP, "wt: bf16 [C, HP]");
  TORCH_CHECK(dT.scalar_type() == torch::kBFloat16 && dT.is_contiguous() && dT.numel() == (long long)G * B * HG * N * N, "dT: bf16 [G, B, HG, N, N]");
  TORCH_CHECK(var == 2 || (var >= 0 && var < 4 && C == 384 && HG == 12), "bwd6: variant 2, or 0 / 1 / 3 at C 384 / 12 heads");
  const bool pass = dpass.numel() > 0;
  if (pass) TORCH_CHECK(dpass.scalar_type() == torch::kBFloat16 && dpass.is_contiguous() && dpass.numel() == z.numel(), "dpass like z");
  const at::cuda::CUDAGuard guard(z.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const long long tiles = (long long)B * N * (N / TR);
  const int grid = (int)std::min<long long>(tiles, sm_count());
  auto dz = torch::empty_like(z);
  auto gzp = torch::empty({grid, HP, C}, z.options().dtype(torch::kFloat32));
  if (var == 1) {
    if (G == 1) launch_bwd6<384, 12, 1, 1>(grid, stream, z, m, wt, dT, dpass, pass, dz, gzp, B, N, (float)eps);
    else launch_bwd6<384, 12, 2, 1>(grid, stream, z, m, wt, dT, dpass, pass, dz, gzp, B, N, (float)eps);
  } else if (var == 0) {
    if (G == 1) launch_bwd6<384, 12, 1, 0>(grid, stream, z, m, wt, dT, dpass, pass, dz, gzp, B, N, (float)eps);
    else launch_bwd6<384, 12, 2, 0>(grid, stream, z, m, wt, dT, dpass, pass, dz, gzp, B, N, (float)eps);
  } else if (var == 3) {
    if (G == 1) launch_bwd6<384, 12, 1, 3>(grid, stream, z, m, wt, dT, dpass, pass, dz, gzp, B, N, (float)eps);
    else launch_bwd6<384, 12, 2, 3>(grid, stream, z, m, wt, dT, dpass, pass, dz, gzp, B, N, (float)eps);
  } else {   // var 2 (the production variant): every config
    DISPATCH(C, (int)HG, (int)G, { launch_bwd6<C, HG, G, 2>(grid, stream, z, m, wt, dT, dpass, pass, dz, gzp, B, N, (float)eps); });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dz, gzp};
}

std::vector<torch::Tensor> bwd2(torch::Tensor z, torch::Tensor m, torch::Tensor wt, torch::Tensor dT, torch::Tensor dpass, int64_t HG, int64_t G, double eps) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.is_contiguous() && z.dim() == 4, "z: contiguous bf16 [B, N, N, C]");
  const int B = z.size(0), N = z.size(1), C = z.size(3);
  TORCH_CHECK(N % 16 == 0, "N % 16");
  TORCH_CHECK(m.scalar_type() == torch::kBool && m.is_contiguous() && m.numel() == (long long)B * N, "m: bool [B, N]");
  const int HP = HG * G <= 16 ? 16 : 32;
  TORCH_CHECK(wt.scalar_type() == torch::kBFloat16 && wt.is_contiguous() && wt.size(0) == C && wt.size(1) == HP, "wt: bf16 [C, HP]");
  TORCH_CHECK(dT.scalar_type() == torch::kBFloat16 && dT.is_contiguous() && dT.numel() == (long long)G * B * HG * N * N, "dT: bf16 [G, B, HG, N, N]");
  const bool pass = dpass.numel() > 0;
  if (pass) TORCH_CHECK(dpass.scalar_type() == torch::kBFloat16 && dpass.is_contiguous() && dpass.numel() == z.numel(), "dpass like z");
  const at::cuda::CUDAGuard guard(z.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const long long chunks = (long long)B * N * (N / 16);
  auto dz = torch::empty_like(z);
  auto gs = torch::empty({HG * G, (long long)B * N * N}, z.options());
  DISPATCH(C, (int)HG, (int)G, {
    constexpr int bytes = bwd2_smem<C, Heads<HG, G>::HP>();
    static bool attr = false;
    if (!attr) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(bwd2_tc<C, HG, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      attr = true;
    }
    const int grid = (int)std::min<long long>((chunks + FW - 1) / FW, (long long)sm_count());
    bwd2_tc<C, HG, G><<<grid, FW * 32, bytes, stream>>>(reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()), m.data_ptr<bool>(),
                                                        reinterpret_cast<const __nv_bfloat16*>(wt.data_ptr()),
                                                        reinterpret_cast<const __nv_bfloat16*>(dT.data_ptr()),
                                                        pass ? reinterpret_cast<const __nv_bfloat16*>(dpass.data_ptr()) : nullptr,
                                                        reinterpret_cast<__nv_bfloat16*>(dz.data_ptr()),
                                                        reinterpret_cast<__nv_bfloat16*>(gs.data_ptr()), B, N, (float)eps);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dz, gs};
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Small parameter-side kernels of the training pass (one launch each instead of the cat / mul / pad / cast / sum glue):
//   fold:   W' = [W_1 diag(w_1); W_2 diag(w_2)] zero padded to [HP, C]: fp32, bf16 and the bf16 transpose [C, HP]
//   gzsum:  Gz = sum over the CTA partials [P, HP, C] (fixed order)
//   unfold: dW_k = Gz_k diag(w_k), dw_k = colsum(W_k o Gz_k), written (or, with the add bit, added) into the given fp32 tensors
struct FoldArgs {
  const float* w[2];
  const float* W[2];
  float* dw[2];
  float* dW[2];
  int add;  // bit 2k: dw_k, bit 2k + 1: dW_k
};
__global__ void k_pb_fold(FoldArgs a, int g, int hg, int hp, int C, float* __restrict__ wp, __nv_bfloat16* __restrict__ wpb,
                          __nv_bfloat16* __restrict__ wpt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hp * C) return;
  const int h = i / C, c = i % C;
  float v = 0.f;
  if (h < g * hg) { const int k = h / hg, r = h % hg; v = a.W[k][(size_t)r * C + c] * a.w[k][c]; }
  wp[i] = v;
  const __nv_bfloat16 b = __float2bfloat16(v);
  wpb[i] = b;
  wpt[(size_t)c * hp + h] = b;
}
// grid (C / 32, HP), 256 threads: 32 columns x 8 partial strides
__global__ void __launch_bounds__(256) k_pb_gzsum(const float* __restrict__ gzp, int P, int hp, int C, float* __restrict__ gz) {
  __shared__ float red[8][33];
  const int cx = threadIdx.x & 31, py = threadIdx.x >> 5, c = blockIdx.x * 32 + cx, h = blockIdx.y;
  float s = 0.f;
  if (c < C)
    for (int p = py; p < P; p += 8) s += gzp[((size_t)p * hp + h) * C + c];
  red[py][cx] = s;
  __syncthreads();
  if (py == 0 && c < C) {
    float t = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) t += red[j][cx];
    gz[(size_t)h * C + c] = t;
  }
}
__global__ void k_pb_unfold(FoldArgs a, const float* __restrict__ gz, int g, int hg, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  for (int k = 0; k < g; k++) {
    float s = 0.f;
    const float wk = a.w[k][c];
    for (int r = 0; r < hg; r++) {
      const float v = gz[(size_t)(k * hg + r) * C + c];
      s += a.W[k][(size_t)r * C + c] * v;
      float* o = a.dW[k] + (size_t)r * C + c;
      *o = ((a.add >> (2 * k + 1)) & 1) ? *o + v * wk : v * wk;
    }
    float* o = a.dw[k] + c;
    *o = ((a.add >> (2 * k)) & 1) ? *o + s : s;
  }
}
static FoldArgs fold_args(const std::vector<torch::Tensor>& ws, const std::vector<torch::Tensor>& Ws, int64_t C) {
  TORCH_CHECK(ws.size() == Ws.size() && ws.size() >= 1 && ws.size() <= 2);
  FoldArgs a{};
  for (size_t k = 0; k < ws.size(); k++) {
    TORCH_CHECK(ws[k].scalar_type() == torch::kFloat32 && Ws[k].scalar_type() == torch::kFloat32 && ws[k].is_contiguous() && Ws[k].is_contiguous());
    TORCH_CHECK(ws[k].numel() == C && Ws[k].size(1) == C && Ws[k].size(0) == Ws[0].size(0));
    a.w[k] = ws[k].data_ptr<float>(); a.W[k] = Ws[k].data_ptr<float>();
  }
  return a;
}
// -> (W' fp32 [HP, C], W' bf16 [HP, C], W'^T bf16 [C, HP])
std::vector<torch::Tensor> pb_fold(std::vector<torch::Tensor> ws, std::vector<torch::Tensor> Ws, int64_t hp) {
  const int64_t C = ws[0].numel(), g = ws.size(), hg = Ws[0].size(0);
  FoldArgs a = fold_args(ws, Ws, C);
  TORCH_CHECK(g * hg <= hp);
  auto o = ws[0].options();
  auto wp = torch::empty({hp, C}, o), wpb = torch::empty({hp, C}, o.dtype(torch::kBFloat16)), wpt = torch::empty({C, hp}, o.dtype(torch::kBFloat16));
  const int n = (int)(hp * C);
  k_pb_fold<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(a, (int)g, (int)hg, (int)hp, (int)C, wp.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(wpb.data_ptr()), reinterpret_cast<__nv_bfloat16*>(wpt.data_ptr()));
  return {wp, wpb, wpt};
}
torch::Tensor pb_gzsum(torch::Tensor gzp) {
  TORCH_CHECK(gzp.scalar_type() == torch::kFloat32 && gzp.is_contiguous() && gzp.dim() == 3);
  const int64_t P = gzp.size(0), hp = gzp.size(1), C = gzp.size(2);
  auto gz = torch::empty({hp, C}, gzp.options());
  k_pb_gzsum<<<dim3((unsigned)((C + 31) / 32), (unsigned)hp), 256, 0, at::cuda::getCurrentCUDAStream()>>>(gzp.data_ptr<float>(), (int)P, (int)hp,
                                                                                                       (int)C, gz.data_ptr<float>());
  return gz;
}
// outs: (dw_1, dW_1[, dw_2, dW_2]) fp32 contiguous; add: bit i adds into outs[i]
void pb_unfold(torch::Tensor gz, std::vector<torch::Tensor> ws, std::vector<torch::Tensor> Ws, std::vector<torch::Tensor> outs, int64_t add) {
  const int64_t C = ws[0].numel(), g = ws.size(), hg = Ws[0].size(0);
  FoldArgs a = fold_args(ws, Ws, C);
  TORCH_CHECK(gz.scalar_type() == torch::kFloat32 && gz.is_contiguous() && gz.size(1) == C && gz.size(0) >= g * hg && (int64_t)outs.size() == 2 * g);
  for (int64_t k = 0; k < g; k++) {
    for (int j = 0; j < 2; j++) {
      const auto& t = outs[2 * k + j];
      TORCH_CHECK(t.scalar_type() == torch::kFloat32 && t.is_contiguous() && t.numel() == (j ? hg * C : C), "unfold output");
    }
    a.dw[k] = outs[2 * k].data_ptr<float>(); a.dW[k] = outs[2 * k + 1].data_ptr<float>();
  }
  a.add = (int)add;
  k_pb_unfold<<<(int)((C + 127) / 128), 128, 0, at::cuda::getCurrentCUDAStream()>>>(a, gz.data_ptr<float>(), (int)g, (int)hg, (int)C);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pb_fold", &pb_fold, "W' fp32, bf16 and bf16 transpose");
  m.def("pb_gzsum", &pb_gzsum, "Gz from its CTA partials");
  m.def("pb_unfold", &pb_unfold, "dw, dW from Gz into fp32 tensors");
  m.def("bwd2", &bwd2, "backward, warp form: dz (+ dpass) and Gs = G rstd [HT, M] for Gz = Gs z");
  m.def("fwd", &fwd, "masked SDPA pair bias of 1-2 attention blocks on tensor cores");
  m.def("bwd", &bwd, "its backward: dz (+ dpass) and per-CTA Gz partials");
  m.def("bwd3", &bwd3, "the backward on 16 warps per CTA (bwd3_tc): the same outputs");
  m.def("bwd4", &bwd4, "the backward, latency trimmed (bwd4_tc): the same outputs");
  m.def("bwd5", &bwd5, "the backward, register trimmed (bwd5_tc, variant bits): the same outputs");
  m.def("bwd6", &bwd6, "the backward, channel-owned dz (bwd6_tc; var 1: + channel-owned dot)");
}
