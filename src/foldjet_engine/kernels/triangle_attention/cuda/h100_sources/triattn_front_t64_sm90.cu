// TriangleAttention front + tail for H100 (sm_90a), d_pair 128, 4 heads x 32, at any pair length L that is a multiple of 64 (len64): the
// kernels tri_front_sm90 / tri_tail_sm90 of triattn_mod_sm90.cu, inference forms, with the tile geometry of a pair that is not a multiple of 128.
//
// Tiles are 128 FLAT tokens (b, i, j) (R = B L L is a multiple of 128 whenever L is a multiple of 64): a plain tile is a plain 2-D box.  The
// ending node reads x through a 4-D map whose box cannot cross the end of a row; a 64-token half of a tile never does (L % 64 == 0), so
// the transposed loads are two 64-row boxes (``load_pair64``).  The bias is written with rows padded to Sp columns (Sp = L rounded up to
// 128 when ``pad``; the columns past L are -inf: the core's key tail), the dropout scale of the tail is cached per (b, j block) with the grid
// a multiple of the L / 64 blocks of a row (the original: L / 128).
//
// front:  y = LN(x) (never stored); q | k | v | g = y . W^T  (four 128 x 128 projections, bf16, the [rows][128] projection layout the
//         attention core reads); sbias[b, h, i, j] = (y . Wb[h]) / scale, bf16, masked keys (mask[b, j] false) = -inf -- the core's
//         bias operand, head-major.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include "sm90.cuh"
using namespace sm90;

namespace {
constexpr int C = 128;                                    // d_pair
__device__ __forceinline__ uint32_t pack2h(float a, float b) {       // fp16 pair, a -> low half
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
constexpr int NH = 4;                                     // heads (bias outputs)
// VTW (opt-in FP8 PV route, h100_sm90.FP8_PV_FUSED): V leaves the front as two e4m3 planes of V^T (hi, and the rounding residual x16
// rounded again), the layout the FP8 core reads (triattn_h16_sm90.cu, TA_F8HL): [B, N, 4 heads, 2 planes, 32 channels, S keys], the keys of
// each group of 32 permuted by vt_pos; the scale is static (VINV [4] = 1 / the per-head power of two), values past 448 saturate and set
// OVF.
__device__ __forceinline__ unsigned short cvt_e4m3x2(float hi_elem, float lo_elem) {   // lo_elem -> the low byte
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi_elem), "f"(lo_elem));
  return r;
}
__device__ __forceinline__ float2 dec_e4m3x2(unsigned short v) {
  uint32_t u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(u) : "h"(v));
  return make_float2(__half2float(__ushort_as_half((unsigned short)(u & 0xffffu))), __half2float(__ushort_as_half((unsigned short)(u >> 16))));
}
__device__ __forceinline__ int vt_pos(int k) {   // position (inside a group of 32) of the key k: the PV wgmma's k32 A-fragment order
  const int blk = k >> 3, rem = k & 7;
  return 16 * (blk >> 1) + 4 * (rem >> 1) + 2 * (blk & 1) + (rem & 1);
}
}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// front.  Tile = 128 rows (one (b, i), 128 consecutive j).  384 threads: warpgroup 0 = TMA producer (the weights once, then the x
// tiles through a two-stage ring); warpgroups 1 / 2 = rows 0-63 / 64-127 of the tile.  A consumer warp ldmatrix-loads its 16 rows of
// x straight into the wgmma A-fragment layout, releases the stage, and normalises in registers (a row's 128 channels sit on the 4
// lanes of a quad: the statistics are two quad sums); the normalised fragments are the A operand of every output chunk (RS wgmma):
// q, k, v, g as four m64n128 chains over the resident [Wq; Wk; Wv; Wg], the bias as one m64n16 chain over Wb (zero-padded to 16
// rows).  The kernel is HBM-bound (it writes four times what it reads): outputs go straight from the accumulators to global memory,
// a quad transposing its words so every lane stores 16 contiguous bytes.
// A 128-row tile of the pair at flat row `row`: plain (tr = 0) one 2-D box of 128 rows (map box rows 128); transposed (tr) two 4-D boxes of
// 64 rows (map box rows 64), each inside one row of the logical pair because L % 64 == 0.  `dst` = the tile's [128][64] 128B-swizzled half.
__device__ __forceinline__ void load_pair64(const void* map, uint32_t dst, uint32_t bar, int c0, int row, int L, int tr) {
  if (!tr) { load_2d(map, dst, bar, c0, row); return; }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    int i, j, b; pair_coord(row + 64 * hh, L, i, j, b);
    load_4d(map, dst + hh * 64 * 128, bar, c0, j, i, b);
  }
}

namespace fr {
constexpr int BM = 128, NX = 2;
constexpr int XT = BM * C;                                // x tile [2 halves][128][64], 128B swizzle (32 KiB)
constexpr int WT = 4 * C * C;                             // [Wq; Wk; Wv; Wg] [2 halves][512][64] (128 KiB)
constexpr int WBT = 16 * C;                               // Wb [2 halves][16][64] (4 KiB)
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + (WT + WBT + NX * XT) * 2 + 2 * C * 4 + 256;
static_assert(SMEM <= 232448, "smem");
}  // namespace fr

// NOUT: 4 (q, k, v, g), or 3 (q, k, v: the inference tail tri_tail_sm90<true> projects the gate itself from x)
template <int NOUT, int VTW = 0, bool QK8 = false>   // VTW: 0 off, 1 = V^T hi plane, 2 = hi + lo planes; QK8 (EXPERIMENTAL, with
                                                     // VTW): q / k leave as e4m3 (q / sq, k * sq per head: QKINV [8] = 1 / sq | sq)
__global__ void __launch_bounds__(fr::THREADS, 1) tri_front_sm90(
    int L, int Sp, int ntiles, float eps, float inv_scale, int tr,
    int h16,                                              // q / k / v and the bias in fp16 (the operands of
                                                          // the fp16 core, triattn_h16_sm90.cu); g stays bf16
    const __grid_constant__ CUtensorMap xmap,             // x [R][128] bf16, box (64, 128), 128B swizzle (tr: the 4-D transposed pair map)
    const __grid_constant__ CUtensorMap wmap,             // W4 [512][128] bf16, box (64, 256), 128B swizzle
    const __grid_constant__ CUtensorMap wbmap,            // Wb16 [16][128] bf16, box (64, 16), 128B swizzle
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const bool* __restrict__ MASK,                        // [B][L] key mask or nullptr
    const __grid_constant__ CUtensorMap qmap,             // q / k / v / g [R][128] bf16, box (64, 64), 128B swizzle (TMA stores)
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap gmap,
    void* __restrict__ BIAS,                              // [B][4][L][L] bf16, or fp16 (h16)
    unsigned char* __restrict__ VT, const float* __restrict__ VINV, int* __restrict__ OVF,   // VTW: V^T planes, 1 / scale
                                                                                             // per head, overflow flag
    const float* __restrict__ QKINV = nullptr) {
  using namespace fr;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sW = sa(smb), sWb = sW + WT * 2, sX = sWb + WBT * 2, sGB = sX + NX * XT * 2, bar0 = sGB + 2 * C * 4;
  float* gb = reinterpret_cast<float*>(smb + (sGB - sW));                    // gamma [128] | beta [128]
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8 + 8 * s; };
  auto xe = [&](int s) { return bar0 + 8 + 8 * (NX + s); };                 // count 8: every consumer warp holds its fragments
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid < 2 * C) gb[tid] = tid < C ? LNW[tid] : LNB[tid - C];
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&xmap); prefetch_map(&wmap); prefetch_map(&wbmap);
      expect_tx(wf, (WT + WBT) * 2);
      for (int kh = 0; kh < 2; ++kh) {
        for (int nb = 0; nb < 2; ++nb) load_2d(&wmap, sW + (kh * 4 * C + nb * 256) * 64 * 2, wf, kh * 64, nb * 256);
        load_2d(&wbmap, sWb + kh * 16 * 64 * 2, wf, kh * 64, 0);
      }
      int st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        wait(xe(st), ph ^ 1);
        expect_tx(xf(st), XT * 2);
        for (int kh = 0; kh < 2; ++kh) load_pair64(&xmap, sX + (st * XT + kh * BM * 64) * 2, xf(st), kh * 64, t * BM, L, tr);
        if (++st == NX) { st = 0; ph ^= 1; }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  wait(wf, 0);
  int st = 0, ph = 0;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    wait(xf(st), ph);
    const uint32_t xs = sX + st * XT * 2;                      // the x stage; its rows are this tile's output staging afterwards
    // ldmatrix address of 16-byte chunk c16 (of the 256-byte row) for this lane's row: the x tile's [2 halves][128][64] 128B swizzle
    auto chunk = [&](int c16) { return xs + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4); };
    uint32_t xa[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) ldsm_x4(chunk(2 * kb + lcol8), xa[kb]);
    // LayerNorm of rows g (words 0, 2 of each block) and g + 8 (words 1, 3), fp32
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
      s0 += (a.x + a.y) + (b.x + b.y); s1 += (c.x + c.y) + (d.x + d.y);
    }
    const float mu0 = quad_sum(s0) * (1.f / C), mu1 = quad_sum(s1) * (1.f / C);
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
      v0 += (a.x - mu0) * (a.x - mu0) + (a.y - mu0) * (a.y - mu0) + (b.x - mu0) * (b.x - mu0) + (b.y - mu0) * (b.y - mu0);
      v1 += (c.x - mu1) * (c.x - mu1) + (c.y - mu1) * (c.y - mu1) + (d.x - mu1) * (d.x - mu1) + (d.y - mu1) * (d.y - mu1);
    }
    const float r0 = rsqrtf(quad_sum(v0) * (1.f / C) + eps), r1 = rsqrtf(quad_sum(v1) * (1.f / C) + eps);
    uint32_t ya[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {                        // channels 16 kb + 8 hf + 2 t4 + {0, 1}
        const int k = 16 * kb + 8 * hf + 2 * t4;
        const float2 gm = *reinterpret_cast<const float2*>(gb + k), bt = *reinterpret_cast<const float2*>(gb + C + k);
        const float2 a = bf2f(xa[kb][2 * hf]), c = bf2f(xa[kb][2 * hf + 1]);
        ya[kb][2 * hf] = pack2(fmaf((a.x - mu0) * r0, gm.x, bt.x), fmaf((a.y - mu0) * r0, gm.y, bt.y));
        ya[kb][2 * hf + 1] = pack2(fmaf((c.x - mu1) * r1, gm.x, bt.x), fmaf((c.y - mu1) * r1, gm.y, bt.y));
      }
    }
    const long row = (long)t * BM + 64 * w + 16 * wi + g8;      // this lane's first row; its second is row + 8
    const CUtensorMap* omaps[4] = {&qmap, &kmap, &vmap, &gmap};
    float accs[2][64];                                         // chunk c + 1's GEMM runs while chunk c is stored
    auto issue = [&](float (&acc)[64], int c) {
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n128<0>(acc, ya[kb], desc_k128(sW + ((kb >> 2) * 4 * C + c * C) * 128 + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
    };
    issue(accs[0], 0);
#pragma unroll
    for (int c = 0; c < NOUT; ++c) {
      float (&acc)[64] = accs[c & 1];
      if (c + 1 < NOUT) { issue(accs[(c + 1) & 1], c + 1); wg_wait<1>(); } else wg_wait<0>();
      fence_regs(acc);
      // stage the warpgroup's 64 rows of chunk c over its rows of the x stage (stmatrix, the TMA store's 128B swizzle), then one
      // thread stores them; the previous chunk's store must have finished reading the staging first
      if (c > 0) {
        if (T == 0) bulk_wait_read<0>();
        named_sync(3 + w, 128);
      }
      if (QK8 && c < 2) {
        // EXPERIMENTAL (QK8): q (c 0) / k (c 1) as e4m3 rows of 128 bytes, staged over this warpgroup's rows of the x stage's first half
        // (128B swizzle: chunk ^ row % 8), then one TMA store of [64 rows][128 bytes] (the host made omaps[c] a uint8 map)
        unsigned char* st8 = smb + (xs - sW) + w * 8192;
        float inv[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) inv[h] = QKINV[4 * c + h];
        bool ovf = false;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int rr = 16 * wi + g8 + 8 * hf;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const float x0 = acc[4 * i + 2 * hf] * inv[i >> 2], x1 = acc[4 * i + 2 * hf + 1] * inv[i >> 2];
            ovf |= (fabsf(x0) > 448.f) | (fabsf(x1) > 448.f);
            const int col = 8 * i + 2 * t4;
            *reinterpret_cast<unsigned short*>(st8 + rr * 128 + ((((col >> 4) ^ (rr & 7))) << 4) + (col & 15)) = cvt_e4m3x2(x1, x0);
          }
        }
        if (__any_sync(0xffffffffu, ovf) && lane == 0) atomicOr(OVF, 1);
        fence_proxy_async();
        named_sync(3 + w, 128);
        if (T == 0) {
          store_2d(omaps[c], xs + 64 * w * 128, 0, t * BM + 64 * w);
          bulk_commit();
        }
        continue;
      }
      if (VTW && c == 2) {
        // V as e4m3 hi / lo planes of V^T: this warpgroup's 64 keys, staged transposed [plane][channel][64 keys] in the two 8 KiB pieces of
        // the x stage it owns (plane p at p * 16 KiB + w * 8 KiB; the previous chunk's TMA store has finished reading them), 64-byte rows
        // with the words XOR-swizzled by 4 (channel / 2 mod 4) (conflict-free byte stores), then stored as 16-byte chunks: 64 contiguous
        // keys per (head, plane, channel)
        unsigned char* st8 = smb + (xs - sW) + w * 8192;
        float inv[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) inv[h] = VINV[h];
        bool ovf = false;
        const int ja = 16 * wi + g8;                           // this lane's rows inside the warpgroup: ja, ja + 8
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int j = ja + 8 * hf;
          const int pos = 32 * (j >> 5) + vt_pos(j & 31);
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const float x0 = acc[4 * i + 2 * hf] * inv[i >> 2], x1 = acc[4 * i + 2 * hf + 1] * inv[i >> 2];
            ovf |= (fabsf(x0) > 448.f) | (fabsf(x1) > 448.f);
            const unsigned short hi = cvt_e4m3x2(x1, x0);
            const float2 hq = dec_e4m3x2(hi);
            unsigned short lo = 0;
            if (VTW == 2) lo = cvt_e4m3x2((x1 - hq.y) * 16.f, (x0 - hq.x) * 16.f);
            const int ch0 = 8 * i + 2 * t4;                    // channels ch0, ch0 + 1 (the same swizzle: (ch >> 1) & 3 = t4)
            const int sw = 4 * t4;
            const int off = (((pos >> 2) ^ sw) << 2) | (pos & 3);
            st8[ch0 * 64 + off] = (unsigned char)(hi & 0xFF);
            st8[(ch0 + 1) * 64 + off] = (unsigned char)(hi >> 8);
            if (VTW == 2) {
              st8[16384 + ch0 * 64 + off] = (unsigned char)(lo & 0xFF);
              st8[16384 + (ch0 + 1) * 64 + off] = (unsigned char)(lo >> 8);
            }
          }
        }
        if (__any_sync(0xffffffffu, ovf) && lane == 0) atomicOr(OVF, 1);
        fence_proxy_async();
        named_sync(3 + w, 128);
        const long r0 = (long)t * BM, bi = r0 / L;
        const long j0 = r0 - bi * L;
#pragma unroll
        for (int rr = 0; rr < 4 * VTW; ++rr) {
          const int u = T + 128 * rr, pl = u >> 9, ch = (u >> 2) & 127, c16 = u & 3;
          const uint4 val = *reinterpret_cast<const uint4*>(st8 + pl * 16384 + ch * 64 + ((((4 * c16) ^ (4 * ((ch >> 1) & 3))) << 2)));
          const long row = (((bi * 4 + (ch >> 5)) * VTW + pl) * 32 + (ch & 31)) * (long)L + j0 + 64 * w + 16 * c16;
          *reinterpret_cast<uint4*>(VT + row) = val;
        }
        fence_proxy_async();
        named_sync(3 + w, 128);
        continue;
      }
#pragma unroll
      if (h16 && c < 3) {
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2)
          stsm_x4(chunk(2 * i2 + lcol8), pack2h(acc[8 * i2], acc[8 * i2 + 1]), pack2h(acc[8 * i2 + 2], acc[8 * i2 + 3]),
                  pack2h(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2h(acc[8 * i2 + 6], acc[8 * i2 + 7]));
      } else {
#pragma unroll
        for (int i2 = 0; i2 < 8; ++i2)
          stsm_x4(chunk(2 * i2 + lcol8), pack2(acc[8 * i2], acc[8 * i2 + 1]), pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]),
                  pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]));
      }
      fence_proxy_async();
      named_sync(3 + w, 128);
      if (T == 0) {
        for (int kh = 0; kh < 2; ++kh) store_2d(omaps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, t * BM + 64 * w);
        bulk_commit();
      }
    }
    {                                                          // the bias: columns 0..3 of an m64n16 chain over Wb
      float acc[8];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) mma_rs_n16<0>(acc, ya[kb], desc_k128(sWb + (kb >> 2) * 16 * 128 + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      if (t4 < 2) {                                            // lanes t4 = 0 / 1 hold heads 0, 1 / 2, 3
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const long r = row + 8 * hf, bi = r / L;
          const int j = (int)(r - bi * L);
          const long b = bi / L, i = bi - b * L;
          const bool keep = MASK == nullptr || MASK[b * L + j];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 2 * t4 + e;
            const float val = keep ? acc[2 * hf + e] * inv_scale : -INFINITY;
            const long at = ((b * NH + h) * L + i) * (long)Sp + j;
            if (h16) reinterpret_cast<__half*>(BIAS)[at] = __float2half_rn(val > -INFINITY ? fmaxf(fminf(val, 6.0e4f), -6.0e4f) : val);   // finite values clamped to fp16's range
            else reinterpret_cast<__nv_bfloat16*>(BIAS)[at] = __float2bfloat16_rn(val);
            if (j == L - 1)                                    // the padded columns of the row (the core's key tail): -inf
              for (int p = L; p < Sp; ++p) {
                if (h16) reinterpret_cast<__half*>(BIAS)[at + 1 + (p - L)] = __float2half_rn(-INFINITY);
                else reinterpret_cast<__nv_bfloat16*>(BIAS)[at + 1 + (p - L)] = __float2bfloat16_rn(-INFINITY);
              }
          }
        }
      }
    }
    // release the stage once the last store has read it
    if (T == 0) bulk_wait_read<0>();
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(st));
    if (++st == NX) { st = 0; ph ^= 1; }
  }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// tail:  out = x + drop o ((sigmoid(g) o o) . Wo^T [+ bo])   (the gate, the out-projection, its bias, the dropout scale and the residual
//        in one pass, one rounding; drop [B][L (the row's last index j)][128] bf16 = the module's broadcast dropout scale, or none;
//        bo [128] fp32 = RoseTTAFold3's out-projection bias, or none: added after the bf16 sum it was a second rounding at x's scale).
// Tile = 128 rows.  Warpgroup 0 = TMA producer (Wo once; g | o | x per tile through a two-stage ring); warpgroups 1 / 2 = rows
// 0-63 / 64-127.  A consumer warp ldmatrix-loads g, o and x in the wgmma A-fragment layout -- which is also the accumulator
// layout of the same rows and columns -- forms u = sigmoid(g) o o in registers as the A operand of the m64n128 chain over Wo, adds
// drop o acc + x in place, and stages the result over its rows of the g tile for one TMA store.
// GLN (inference): the gate is not read but projected here, g = LN(x) . Wg^T in fp32 (x is loaded for the residual anyway): the front
// skips g (tri_front_sm90<3>), which saves a [R][128] bf16 store and its load (2 of the module's ~10 passes over the pair at d_pair 128),
// and g is no longer rounded to bf16 before the sigmoid.  Wg is resident next to Wo; a stage holds o | x.
namespace tl {
constexpr int BM = 128, NX = 2;
constexpr int XT = BM * C;                                // one [2 halves][128][64] 128B-swizzled tile (32 KiB)
constexpr int THREADS = 384;
template <bool GLN> struct Cfg {
  static constexpr int NA = GLN ? 2 : 3;                  // tiles per stage: o | x, or g | o | x
  static constexpr int NW = GLN ? 2 : 1;                  // resident weights: Wo | Wg, or Wo
  static constexpr int SMEM = 1024 + (NW * C * C + NX * NA * XT) * 2 + 2 * C * 4 + 256;
  static_assert(SMEM <= 232448, "smem");
};
}  // namespace tl

__device__ __forceinline__ float sigmoid_t(float x) {   // 0.5 + 0.5 tanh(x / 2): one MUFU op
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

template <bool GLN>
__global__ void __launch_bounds__(tl::THREADS, 1) tri_tail_sm90(
    // tr: the ending node.  1: the tiles are rows of the transposed pair (x / out through the 4-D maps, g / o as stored); 2: the tiles
    // are rows of the pair as stored (x / out plain) and o is read transposed through its 4-D map -- one strided stream instead of two
    // (the out store among them), for calls without a dropout scale (its rows are indexed in the transposed order)
    int L, int ntiles, const __nv_bfloat16* __restrict__ DROP, int tr, const float* __restrict__ BO, const float* __restrict__ GB,
    const __grid_constant__ CUtensorMap gmap,             // g / o / x [R][128] bf16, box (64, 128), 128B swizzle (GLN: gmap unused)
    const __grid_constant__ CUtensorMap omap,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap wmap,             // Wo [128][128] bf16, box (64, 128), 128B swizzle
    const __grid_constant__ CUtensorMap ymap,             // out [R][128] bf16, box (64, 64), 128B swizzle (TMA store)
    const __grid_constant__ CUtensorMap wgmap,            // GLN: Wg [128][128] bf16, box (64, 128), 128B swizzle
    const float* __restrict__ LNW, const float* __restrict__ LNB, float eps) {   // GLN: the LayerNorm (fp32 [128] each)
  using namespace tl;
  constexpr int NA = Cfg<GLN>::NA, NW = Cfg<GLN>::NW;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sW = sa(smb), sWg = sW + C * C * 2, sX = sW + NW * C * C * 2, sGB = sX + NX * NA * XT * 2, bar0 = sGB + 2 * C * 4;
  float* gbeta = reinterpret_cast<float*>(smb + (sGB - sW));                 // GLN: gamma [128] | beta [128]
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8 + 8 * s; };
  auto xe = [&](int s) { return bar0 + 8 + 8 * (NX + s); };                 // count 8: every consumer warp is done with the stage
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (GLN && tid < 2 * C) gbeta[tid] = tid < C ? LNW[tid] : LNB[tid - C];
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&omap); prefetch_map(&xmap); prefetch_map(&wmap); prefetch_map(&ymap);
      if (GLN) prefetch_map(&wgmap); else prefetch_map(&gmap);
      expect_tx(wf, NW * C * C * 2);
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&wmap, sW + kh * C * 128, wf, kh * 64, 0);
        if (GLN) load_2d(&wgmap, sWg + kh * C * 128, wf, kh * 64, 0);
      }
      int st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        wait(xe(st), ph ^ 1);
        expect_tx(xf(st), NA * XT * 2);
        const CUtensorMap* maps[3] = {GLN ? &omap : &gmap, GLN ? &xmap : &omap, &xmap};
        for (int a = 0; a < NA; ++a)
          for (int kh = 0; kh < 2; ++kh)
            load_pair64(maps[a], sX + ((st * NA + a) * XT + kh * BM * 64) * 2, xf(st), kh * 64, t * BM, L, a == NA - 1 ? tr == 1 : a == NA - 2 ? tr == 2 : 0);
        if (++st == NX) { st = 0; ph ^= 1; }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  wait(wf, 0);
  // the dropout scale of this lane's rows, cached: a CTA keeps one j block, and drop depends on (b, j) only
  uint32_t dfr[16][2];
  long dfb = -1;
  auto load_drop = [&](long b, long j) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const __nv_bfloat16* p = DROP + (b * L + j + 8 * hf) * C + 2 * t4;
#pragma unroll
      for (int i = 0; i < 16; ++i) dfr[i][hf] = *reinterpret_cast<const uint32_t*>(p + 8 * i);
    }
    dfb = b;
  };
  int st = 0, ph = 0;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {   // a CTA keeps one 64-column block phase of the row (the grid is a multiple of L / 64): drop depends on (b, j) only
    wait(xf(st), ph);
    // stage tiles: [g |] o | x; the output is staged over this warp's rows of the first one
    const uint32_t ss = sX + st * NA * XT * 2, os = GLN ? ss : ss + XT * 2, xs = os + XT * 2;
    auto chunk = [&](uint32_t base, int c16) { return base + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4); };
    // x in the A-fragment layout = the accumulator layout of the same rows and columns (the A-fragment words of block kb are the
    // accumulator column blocks 2 kb (words 0, 1) and 2 kb + 1 (words 2, 3))
    uint32_t xa[8][4];
    uint32_t ua[8][4];
    float acc[64];
    if constexpr (GLN) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) ldsm_x4(chunk(xs, 2 * kb + lcol8), xa[kb]);
      // y = LN(x) of rows g (words 0, 2 of each block) and g + 8 (words 1, 3), fp32 statistics: the front's normalisation, operation for
      // operation (the same bf16 y, so the same g up to the GEMM's summation order)
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
        s0 += (a.x + a.y) + (b.x + b.y); s1 += (c.x + c.y) + (d.x + d.y);
      }
      const float mu0 = quad_sum(s0) * (1.f / C), mu1 = quad_sum(s1) * (1.f / C);
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
        v0 += (a.x - mu0) * (a.x - mu0) + (a.y - mu0) * (a.y - mu0) + (b.x - mu0) * (b.x - mu0) + (b.y - mu0) * (b.y - mu0);
        v1 += (c.x - mu1) * (c.x - mu1) + (c.y - mu1) * (c.y - mu1) + (d.x - mu1) * (d.x - mu1) + (d.y - mu1) * (d.y - mu1);
      }
      const float r0 = rsqrtf(quad_sum(v0) * (1.f / C) + eps), r1 = rsqrtf(quad_sum(v1) * (1.f / C) + eps);
      // ya in ua's registers (the gate chain's A operand; ua is formed after the chain retired)
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {                        // channels 16 kb + 8 hf + 2 t4 + {0, 1}
          const int k = 16 * kb + 8 * hf + 2 * t4;
          const float2 gm = *reinterpret_cast<const float2*>(gbeta + k), bt = *reinterpret_cast<const float2*>(gbeta + C + k);
          const float2 a = bf2f(xa[kb][2 * hf]), c = bf2f(xa[kb][2 * hf + 1]);
          ua[kb][2 * hf] = pack2(fmaf((a.x - mu0) * r0, gm.x, bt.x), fmaf((a.y - mu0) * r0, gm.y, bt.y));
          ua[kb][2 * hf + 1] = pack2(fmaf((c.x - mu1) * r1, gm.x, bt.x), fmaf((c.y - mu1) * r1, gm.y, bt.y));
        }
      }
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) mma_rs_n128<0>(acc, ua[kb], desc_k128(sWg + (kb >> 2) * C * 128 + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      // u = sigmoid(g [+ gb]) o o, word e of block kb = accumulator columns 16 kb + 8 (e >> 1) + 2 t4 + {0, 1} of row g + 8 (e & 1)
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t oo[4];
        ldsm_x4(chunk(os, 2 * kb + lcol8), oo);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ai = 8 * kb + 4 * (e >> 1) + 2 * (e & 1);
          float2 a = make_float2(acc[ai], acc[ai + 1]);
          const float2 b = bf2f(oo[e]);
          if (GB != nullptr) {
            const float2 gv = __ldg(reinterpret_cast<const float2*>(GB + 16 * kb + 8 * (e >> 1) + 2 * t4));
            a.x += gv.x;
            a.y += gv.y;
          }
          ua[kb][e] = pack2(sigmoid_t(a.x) * b.x, sigmoid_t(a.y) * b.y);
        }
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t gg[4], oo[4];
        ldsm_x4(chunk(ss, 2 * kb + lcol8), gg);
        ldsm_x4(chunk(os, 2 * kb + lcol8), oo);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float2 a = bf2f(gg[e]);
          const float2 b = bf2f(oo[e]);
          if (GB != nullptr) {                              // word e: columns 16 kb + 8 (e >> 1) + 2 t4, + 1
            const float2 gv = __ldg(reinterpret_cast<const float2*>(GB + 16 * kb + 8 * (e >> 1) + 2 * t4));
            a.x += gv.x;
            a.y += gv.y;
          }
          ua[kb][e] = pack2(sigmoid_t(a.x) * b.x, sigmoid_t(a.y) * b.y);
        }
      }
    }
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) mma_rs_n128<0>(acc, ua[kb], desc_k128(sW + (kb >> 2) * C * 128 + (kb & 3) * 32), kb ? 1u : 0u);
    wg_commit();
    // the residual and the dropout scale meanwhile
    if constexpr (!GLN) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) ldsm_x4(chunk(xs, 2 * kb + lcol8), xa[kb]);
    }
    const long row = (long)t * BM + 64 * w + 16 * wi + g8;
    if (DROP != nullptr && row / ((long)L * L) != dfb) load_drop(row / ((long)L * L), row % L);   // (the grid is a multiple of the L / 64 blocks of a row: this lane's j is the same on every tile of the CTA)
    wg_wait<0>();
    fence_regs(acc);
#pragma unroll
    for (int i = 0; i < 16; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float2 xv = bf2f(xa[i >> 1][2 * (i & 1) + hf]);
        float2 dv = make_float2(1.f, 1.f);
        if (DROP != nullptr) dv = bf2f(dfr[i][hf]);
        if (BO != nullptr) {                              // columns 8 i + 2 t4, + 1 of the accumulator block
          const float2 bv = __ldg(reinterpret_cast<const float2*>(BO + 8 * i + 2 * t4));
          acc[4 * i + 2 * hf] += bv.x;
          acc[4 * i + 2 * hf + 1] += bv.y;
        }
        acc[4 * i + 2 * hf] = fmaf(acc[4 * i + 2 * hf], dv.x, xv.x);
        acc[4 * i + 2 * hf + 1] = fmaf(acc[4 * i + 2 * hf + 1], dv.y, xv.y);
      }
    // stage over this warp's rows of the stage's first tile (its own rows: no other warp reads them) and store
#pragma unroll
    for (int i2 = 0; i2 < 8; ++i2)
      stsm_x4(chunk(ss, 2 * i2 + lcol8), pack2(acc[8 * i2], acc[8 * i2 + 1]), pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]),
              pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]));
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (T == 0) {
      for (int kh = 0; kh < 2; ++kh) store_pair(&ymap, ss + kh * BM * 128 + 64 * w * 128, kh * 64, t * BM + 64 * w, L, tr == 1);
      bulk_commit();
      bulk_wait_read<0>();
    }
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(st));
    if (++st == NX) { st = 0; ph ^= 1; }
  }
}

namespace {
auto bf16ptr(const torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
auto bf16c(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
}  // namespace
// x [R, 128] bf16 (R = B * L * L rows (b, i, j)); lnw / lnb fp32 [128]; w4 = [Wq; Wk; Wv; Wg] [512, 128] bf16; wb16 [16, 128] bf16 (Wb
// in rows 0..3, zeros below); mask [B, L] bool or empty -> (q, k, v, g [R, 128] bf16, sbias [B, 4, L, L] bf16 = bias / scale, masked
// keys -inf)
namespace {
std::vector<torch::Tensor> tri_front_impl(torch::Tensor x, torch::Tensor lnw, torch::Tensor lnb, double eps, torch::Tensor w4, torch::Tensor wb16,
                                          torch::Tensor mask, int64_t B, int64_t L, double scale, bool trans, bool h16, bool gate, bool pad,
                                          c10::optional<torch::Tensor> vinv, c10::optional<torch::Tensor> ovf, int vtp = 2,
                                          c10::optional<torch::Tensor> qkinv = c10::nullopt) {
  const bool vtw = vinv.has_value();
  const bool qk8 = qkinv.has_value();   // EXPERIMENTAL: q / k as e4m3 (qkinv fp32 [8] = 1 / sq | sq per head)
  TORCH_CHECK(!qk8 || (vtw && qkinv->is_cuda() && qkinv->scalar_type() == torch::kFloat32 && qkinv->is_contiguous() && qkinv->numel() == 2 * NH), "qkinv: fp32 [8] with the V^T planes");
  TORCH_CHECK(!vtw || (ovf.has_value() && ovf->is_cuda() && ovf->scalar_type() == torch::kInt32 && ovf->numel() == 1), "ovf: int32 [1] on the device");
  TORCH_CHECK(!vtw || (h16 && !gate && vinv->is_cuda() && vinv->scalar_type() == torch::kFloat32 && vinv->numel() == NH), "VT planes: h16, no gate, vinv fp32 [4]");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.size(-1) == C, "x: [R, 128] bf16");
  const long R = x.numel() / C;
  TORCH_CHECK(R == B * L * L && L % 64 == 0, "rows = B * L * L, L % 64 == 0");
  const int64_t Sp = pad ? (L + 127) / 128 * 128 : L;   // the bias row length: L, or L rounded up to a key tile (the columns past L are -inf)
  TORCH_CHECK(w4.scalar_type() == torch::kBFloat16 && w4.is_contiguous() && w4.size(0) == 4 * C && w4.size(1) == C, "w4 [512, 128] bf16");
  TORCH_CHECK(wb16.scalar_type() == torch::kBFloat16 && wb16.is_contiguous() && wb16.size(0) == 16 && wb16.size(1) == C, "wb16 [16, 128] bf16");
  auto opt = x.options();
  const auto hopt = h16 ? opt.dtype(torch::kHalf) : opt;
  const auto qkopt = qk8 ? opt.dtype(torch::kFloat8_e4m3fn) : hopt;
  auto q = torch::empty({R, C}, qkopt), k = torch::empty({R, C}, qkopt), v = torch::empty({vtw ? 0 : R, C}, hopt), g = torch::empty({gate ? R : 0, C}, opt);
  auto vt = torch::empty({vtw ? B : 0, L, NH, vtp, 32, L}, opt.dtype(torch::kFloat8_e4m3fn));   // the V^T planes
  auto bias = torch::empty({B, NH, L, Sp}, hopt);
  auto lw = lnw.to(torch::kFloat32).contiguous(), lb = lnb.to(torch::kFloat32).contiguous();
  const bool* mp = nullptr;
  torch::Tensor mk;
  if (mask.numel() > 0) { mk = mask.to(torch::kBool).contiguous(); TORCH_CHECK(mk.numel() == B * L, "mask [B, L]"); mp = mk.data_ptr<bool>(); }
  auto m2 = [&](const torch::Tensor& t, uint64_t rows, uint32_t br, const char* what) {
    return make_map<2>(t.data_ptr(), {(uint64_t)C, rows}, {(uint64_t)C}, {64, br}, CU_TENSOR_MAP_SWIZZLE_128B, what); };
  auto pm = [&](const torch::Tensor& t, uint64_t rows, uint32_t br, const char* what) {
    if (!trans) return make_map<2>(t.data_ptr(), {(uint64_t)C, rows}, {(uint64_t)C}, {64, br}, CU_TENSOR_MAP_SWIZZLE_128B, what);
    return make_map<4>(t.data_ptr(), {(uint64_t)C, (uint64_t)L, (uint64_t)L, (uint64_t)(rows / ((uint64_t)L * L))},
                       {(uint64_t)L * C, (uint64_t)C, (uint64_t)L * L * C}, {64, br, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what); };
  CUtensorMap xm = pm(x, R, trans ? 64 : 128, "x"), wm = m2(w4, 4 * C, 256, "w4"), wbm = m2(wb16, 16, 16, "wb16");
  CUtensorMap qm = m2(q, R, 64, "q"), km = m2(k, R, 64, "k"), vm = m2(vtw ? k : v, R, 64, "v"), gm = m2(gate ? g : q, R, 64, "g");
  if (qk8) {   // [R][128] e4m3, box (128 bytes, 64 rows), 128B swizzle
    qm = make_map<2>(q.data_ptr(), {(uint64_t)C, (uint64_t)R}, {(uint64_t)C}, {128, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "q8", CU_TENSOR_MAP_DATA_TYPE_UINT8, 1);
    km = make_map<2>(k.data_ptr(), {(uint64_t)C, (uint64_t)R}, {(uint64_t)C}, {128, 64}, CU_TENSOR_MAP_SWIZZLE_128B, "k8", CU_TENSOR_MAP_DATA_TYPE_UINT8, 1);
    vm = km;
    gm = qm;
  }
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(tri_front_sm90<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, fr::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(tri_front_sm90<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, fr::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(tri_front_sm90<3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, fr::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(tri_front_sm90<3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, fr::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(tri_front_sm90<3, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, fr::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(tri_front_sm90<3, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, fr::SMEM));
    attr = true;
  }
  const int ntiles = (int)(R / fr::BM);
  auto kern = qk8 ? (vtp == 2 ? tri_front_sm90<3, 2, true> : tri_front_sm90<3, 1, true>)
             : vtw ? (vtp == 2 ? tri_front_sm90<3, 2> : tri_front_sm90<3, 1>) : gate ? tri_front_sm90<4> : tri_front_sm90<3>;
  kern<<<std::min(ntiles, num_sms(x.device().index())), fr::THREADS, fr::SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (int)L, (int)Sp, ntiles, (float)eps, (float)(1.0 / scale), (int)trans, (int)h16, xm, wm, wbm, lw.data_ptr<float>(), lb.data_ptr<float>(), mp,
      qm, km, vm, gm, bias.data_ptr(), vtw ? reinterpret_cast<unsigned char*>(vt.data_ptr()) : nullptr, vtw ? vinv->data_ptr<float>() : nullptr,
      vtw ? ovf->data_ptr<int>() : nullptr, qk8 ? qkinv->data_ptr<float>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, k, v, g, bias, vt};
}
}  // namespace
std::vector<torch::Tensor> tri_front(torch::Tensor x, torch::Tensor lnw, torch::Tensor lnb, double eps, torch::Tensor w4, torch::Tensor wb16,
                                     torch::Tensor mask, int64_t B, int64_t L, double scale, bool trans, bool h16, bool gate, bool pad) {
  auto r = tri_front_impl(x, lnw, lnb, eps, w4, wb16, mask, B, L, scale, trans, h16, gate, pad, c10::nullopt, c10::nullopt);
  r.resize(5);
  return r;
}
// out = x + drop o ((sigmoid(g [+ gb]) o o) . Wo^T [+ bo]); g, o, x [R, 128] bf16, wo [128, 128] bf16; drop [B, L, 128] bf16 or empty;
// `out`: a contiguous bf16 [R, 128] to write into (a chunk's rows of a batch's output), else a new tensor; bo / gb: fp32 [128] or none
// (RoseTTAFold3's out-projection / gate biases, in fp32 before the one rounding of each).  With `wg` ([128, 128] bf16, Wg) and the
// LayerNorm (`lnw` / `lnb` fp32 [128], `eps`): g = LN(x) . Wg^T is projected here (fp32, never stored) and `g` is not read (may be empty)
torch::Tensor tri_tail(torch::Tensor g, torch::Tensor o, torch::Tensor x, torch::Tensor wo, torch::Tensor drop, int64_t L, bool trans,
                       c10::optional<torch::Tensor> out_into, c10::optional<torch::Tensor> bo, c10::optional<torch::Tensor> gb,
                       c10::optional<torch::Tensor> wg, c10::optional<torch::Tensor> lnw, c10::optional<torch::Tensor> lnb, double eps) {
  for (const auto* b : {&bo, &gb, &lnw, &lnb})
    if (b->has_value())
      TORCH_CHECK((*b)->is_cuda() && (*b)->scalar_type() == torch::kFloat32 && (*b)->is_contiguous() && (*b)->numel() == C,
                  "bo / gb / lnw / lnb: fp32 [128]");
  const bool gln = wg.has_value();
  TORCH_CHECK(!gln || (lnw.has_value() && lnb.has_value() && wg->is_cuda() && wg->scalar_type() == torch::kBFloat16 && wg->is_contiguous() &&
                       wg->numel() == C * C), "wg [128, 128] bf16 with lnw / lnb");
  for (const auto* t : {&o, &x}) TORCH_CHECK(t->is_cuda() && t->scalar_type() == torch::kBFloat16 && t->is_contiguous() && t->numel() == x.numel(), "o / x: [R, 128] bf16");
  if (!gln) TORCH_CHECK(g.is_cuda() && g.scalar_type() == torch::kBFloat16 && g.is_contiguous() && g.numel() == x.numel(), "g: [R, 128] bf16");
  const long R = x.numel() / C;
  TORCH_CHECK(R % tl::BM == 0 && L % 64 == 0, "rows % 128, L % 64");
  TORCH_CHECK(wo.scalar_type() == torch::kBFloat16 && wo.is_contiguous() && wo.numel() == C * C, "wo [128, 128] bf16");
  const bool dr = drop.defined() && drop.numel() > 0;
  if (dr) TORCH_CHECK(drop.scalar_type() == torch::kBFloat16 && drop.is_contiguous() && drop.numel() * L == R * C, "drop: [B, L, 128] bf16");
  if (out_into.has_value())
    TORCH_CHECK(out_into->is_cuda() && out_into->scalar_type() == torch::kBFloat16 && out_into->is_contiguous() && out_into->numel() == R * C,
                "out: contiguous bf16 [R, 128]");
  auto out = out_into.has_value() ? out_into->view({R, C}) : torch::empty({R, C}, x.options());
  auto m2 = [&](const torch::Tensor& t, uint64_t rows, uint32_t br, const char* what) {
    return make_map<2>(t.data_ptr(), {(uint64_t)C, rows}, {(uint64_t)C}, {64, br}, CU_TENSOR_MAP_SWIZZLE_128B, what); };
  auto pm = [&](const torch::Tensor& t, uint64_t rows, uint32_t br, const char* what, bool tp) {
    if (!tp) return make_map<2>(t.data_ptr(), {(uint64_t)C, rows}, {(uint64_t)C}, {64, br}, CU_TENSOR_MAP_SWIZZLE_128B, what);
    return make_map<4>(t.data_ptr(), {(uint64_t)C, (uint64_t)L, (uint64_t)L, (uint64_t)(rows / ((uint64_t)L * L))},
                       {(uint64_t)L * C, (uint64_t)C, (uint64_t)L * L * C}, {64, br > 64 ? 64u : br, 1, 1}, CU_TENSOR_MAP_SWIZZLE_128B, what); };
  const int tr = !trans ? 0 : (gln && !dr) ? 2 : 1;        // see tri_tail_sm90
  CUtensorMap gm = m2(gln ? o : g, R, 128, "g"), om = pm(o, R, 128, "o", tr == 2), xm = pm(x, R, 128, "x", tr == 1), wm = m2(wo, C, 128, "wo"),
              ym = pm(out, R, 64, "out", tr == 1), wgm = m2(gln ? *wg : wo, C, 128, "wg");
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(tri_tail_sm90<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, tl::Cfg<false>::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(tri_tail_sm90<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, tl::Cfg<true>::SMEM));
    attr = true;
  }
  const int ntiles = (int)(R / tl::BM);
  const int jb = (int)(L / 64), grid = std::max(jb, std::min(ntiles, num_sms(x.device().index())) / jb * jb);   // a multiple of the j blocks
  (gln ? tri_tail_sm90<true> : tri_tail_sm90<false>)<<<grid, tl::THREADS, gln ? tl::Cfg<true>::SMEM : tl::Cfg<false>::SMEM,
                                                       at::cuda::getCurrentCUDAStream()>>>(
      (int)L, ntiles, dr ? reinterpret_cast<const __nv_bfloat16*>(drop.data_ptr<at::BFloat16>()) : nullptr, tr,
      bo.has_value() ? bo->data_ptr<float>() : nullptr, gb.has_value() ? gb->data_ptr<float>() : nullptr, gm, om, xm, wm, ym, wgm,
      gln ? lnw->data_ptr<float>() : nullptr, gln ? lnb->data_ptr<float>() : nullptr, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// dy, g, o [R, 128] bf16 (rows (b, i, j)), wo [128, 128] bf16, drop [B, L, 128] bf16 or empty

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tri_tail", &tri_tail, "sm90 TriangleAttention tail (any L % 64 == 0): x + drop o ((sigmoid(g [+ gb]) o o) . Wo^T [+ bo])", py::arg("g"),
        py::arg("o"), py::arg("x"), py::arg("wo"), py::arg("drop"), py::arg("L"), py::arg("trans") = false, py::arg("out") = py::none(),
        py::arg("bo") = py::none(), py::arg("gb") = py::none(), py::arg("wg") = py::none(), py::arg("lnw") = py::none(),
        py::arg("lnb") = py::none(), py::arg("eps") = 1e-5);
  m.def("tri_front", &tri_front, "sm90 TriangleAttention front (any L % 64 == 0): LN + q|k|v|g projections + head-major (masked) bias / scale; pad: bias rows of Lp columns, -inf past L",
        py::arg("x"), py::arg("lnw"), py::arg("lnb"), py::arg("eps"), py::arg("w4"), py::arg("wb16"), py::arg("mask"), py::arg("B"),
        py::arg("L"), py::arg("scale"), py::arg("trans") = false, py::arg("h16") = false, py::arg("gate") = true, py::arg("pad") = false);
}
