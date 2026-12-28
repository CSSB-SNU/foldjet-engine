// D = 64 forward with RESIDENT weights (sm_90a): one CTA per SM, RWG consumer warpgroups. transition_fwd_d64.cu streams the (3 n D) x D weights
// (96 KB at n = 4) through a two-slot ring once per row tile, i.e. 96 KB of L2 reads for 8 (or 16) KB of rows: at large M that traffic, not the
// products, sets its time. Here a CTA loads them once and every warpgroup runs its own chain of 64-row tiles over the shared copy, with its own
// ring of row tiles and no synchronisation with the others. SAVE also writes what the backward reads: xn, rstd and c1 = mean rstd.
// What bounds it after that is the SwiGLU's special-function work (ex2 + rcp per hidden unit): see sigmoid_pair.
// Resident weights for a 64-channel transition: the idea is colabfold-cuda's (trans64_90K in af3/src/trans90.cuh, commit 147b299c); no code of
// it is used.
#define LNFRAG 1
#define D64_HELPERS_ONLY
#include "transition_fwd_d64.cu"

constexpr int RWG = 3;     // consumer warpgroups (168 registers a thread; four at 128 registers measured slower)
constexpr int RBUF = 3;    // row tiles in flight per warpgroup: one computed, one stored / refilled, one loaded ahead
constexpr int XBUF = 2;    // SAVE: xn staging tiles per warpgroup
constexpr int R_X = NCH * F_SLOT, R_XB = 64 * 128;             // the weight slots come first: slot j = [Wa_j; Wb_j] (16 KB), Ws^T_j (8 KB)
constexpr int R_XN = R_X + RWG * RBUF * R_XB;
template <bool SAVE> constexpr int R_BAR = R_XN + (SAVE ? RWG * XBUF * R_XB : 0);
template <bool SAVE> constexpr int R_BYTES = R_BAR<SAVE> + 8 * (1 + RWG * RBUF);
static_assert(R_BYTES<true> + 1024 <= 231424, "shared memory budget");

// (s0, s1) = sigmoid of (a0, a1) with one reciprocal: 1 / p0 = p1 (1 / (p0 p1)), three products in place of one of the two rcp. fp32 throughout: the
// fp64 error is that of two reciprocals. The exponent is capped at 60 (a < -41.6: sigmoid < 1e-18) so that p0 p1 stays finite.
// (0.5 tanh.approx(a / 2) + 0.5, one operation, is faster still but up to 22 % less accurate where the gates are closed, a < -8: not used.)
TMN_DEVI void sigmoid_pair(float a0, float a1, float& s0, float& s1) {
  const float p0 = __fadd_rn(1.f, ex2f(fminf(__fmul_rn(-1.4426950408889634f, a0), 60.f)));
  const float p1 = __fadd_rn(1.f, ex2f(fminf(__fmul_rn(-1.4426950408889634f, a1), 60.f)));
  const float r = rcpf(p0 * p1);
  s0 = r * p1; s1 = r * p0;
}

template <bool SAVE>
__global__ void __launch_bounds__(128 * RWG, 1)
wide_d64_fwd_res_kernel(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap mwa, const __grid_constant__ CUtensorMap mwb,
                        const __grid_constant__ CUtensorMap mwst, const __grid_constant__ CUtensorMap mout, const __grid_constant__ CUtensorMap mxn,
                        const float* __restrict__ gamma, const float* __restrict__ beta, float* __restrict__ rstd, float* __restrict__ c1, int tiles,
                        float eps) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t su = smem_u32(sm);
  const int tid = threadIdx.x, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);        // warp-uniform for the barrier ids
  uint64_t* w_full = reinterpret_cast<uint64_t*>(sm + R_BAR<SAVE>);
  uint64_t* x_full = w_full + 1 + wg * RBUF;
  // tile i of this warpgroup: every CTA's warpgroup 0 comes first, so a short grid still spreads over the SMs
  const int first = blockIdx.x + wg * gridDim.x, step = RWG * gridDim.x;
  uint8_t* sx = sm + R_X + wg * RBUF * R_XB;
  uint8_t* sxn = sm + R_XN + wg * XBUF * R_XB;
  auto issue_x = [&](int i) {
    const int t = first + i * step;
    if (t >= tiles) return;
    mbar_arrive_expect_tx(x_full + i % RBUF, R_XB);
    tma_load_2d(sx + (i % RBUF) * R_XB, &mx, x_full + i % RBUF, 0, t * 64);
  };
  if (tid == 0) {
    tma_prefetch_desc(&mx); tma_prefetch_desc(&mwa); tma_prefetch_desc(&mwb); tma_prefetch_desc(&mwst); tma_prefetch_desc(&mout);
    if (SAVE) tma_prefetch_desc(&mxn);
    for (int b = 0; b < 1 + RWG * RBUF; ++b) mbar_init(w_full + b, 1);
    fence_barrier_init();
  }
  __syncthreads();
  if (wtid == 0) {
    for (int i = 0; i < RBUF; ++i) issue_x(i);
    if (tid == 0) {
      mbar_arrive_expect_tx(w_full, NCH * F_SLOT);
      for (int j = 0; j < NCH; ++j) {
        uint8_t* b = sm + j * F_SLOT;
        tma_load_2d(b, &mwa, w_full, 0, j * 64);
        tma_load_2d(b + 8192, &mwb, w_full, 0, j * 64);
        tma_load_2d(b + F_WST, &mwst, w_full, 0, j * 64);
      }
    }
  }
  const int q = lane & 3, mi = lane >> 3, mrow = 16 * warp + 8 * (mi & 1) + (lane & 7);
  for (int i = 0;; ++i) {
    const int t = first + i * step;
    if (t >= tiles) break;
    const int buf = i % RBUF;
    const uint32_t xu = su + R_X + (wg * RBUF + buf) * R_XB;
    mbar_wait(x_full + buf, (uint32_t)((i / RBUF) & 1));
    // ---- LayerNorm in the wgmma A-fragment layout (transition_fwd_d64.cu, LNFRAG): the four lanes of a quad hold one row ----
    uint32_t af[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) ldsm_x4(af[ks], xu + swz128((uint32_t)mrow, (uint32_t)(16 * (2 * ks + (mi >> 1)))));
#pragma unroll
    for (int R = 0; R < 2; ++R) {                              // R = 0: the row lane / 4 (registers 0, 2), R = 1: the row + 8 (1, 3)
      float s = 0.f, v = 0.f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) s += (bf16lo(af[ks][R]) + bf16hi(af[ks][R])) + (bf16lo(af[ks][R + 2]) + bf16hi(af[ks][R + 2]));
      s += __shfl_xor_sync(0xffffffffu, s, 1); s += __shfl_xor_sync(0xffffffffu, s, 2);
      const float mean = s * (1.f / D_);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        float d;
        d = bf16lo(af[ks][R]) - mean; v += d * d;
        d = bf16hi(af[ks][R]) - mean; v += d * d;
        d = bf16lo(af[ks][R + 2]) - mean; v += d * d;
        d = bf16hi(af[ks][R + 2]) - mean; v += d * d;
      }
      v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2);
      const float rs = rsqrtf(v * (1.f / D_) + eps);
      if (SAVE && q == 0) { const int row = t * 64 + 16 * warp + (lane >> 2) + 8 * R; rstd[row] = rs; c1[row] = mean * rs; }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 gg = *reinterpret_cast<const float2*>(gamma + 16 * ks + 8 * h + 2 * q);
          const float2 bb = *reinterpret_cast<const float2*>(beta + 16 * ks + 8 * h + 2 * q);
          const uint32_t u = af[ks][R + 2 * h];
          af[ks][R + 2 * h] = pack_bf16((bf16lo(u) - mean) * rs * gg.x + bb.x, (bf16hi(u) - mean) * rs * gg.y + bb.y);
        }
    }
    if (SAVE) {                                                // xn leaves through a staging tile; tile i - XBUF's store has been read (below)
      const uint32_t nu = su + R_XN + (wg * XBUF + i % XBUF) * R_XB;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) stsm_x4(nu + swz128((uint32_t)mrow, (uint32_t)(16 * (2 * ks + (mi >> 1)))), af[ks][0], af[ks][1], af[ks][2], af[ks][3]);
      fence_proxy_async();
      named_bar_sync(1 + wg, 128);
      if (wtid == 0) tma_store_2d(&mxn, sxn + (i % XBUF) * R_XB, 0, t * 64);   // joins the bulk group of tile i's output store
    }
    if (i == 0) mbar_wait(w_full, 0);
    // ---- the hidden chunks ----
    float acc[32];
#pragma unroll
    for (int e = 0; e < 32; ++e) acc[e] = 0.f;
#pragma unroll 1
    for (int j = 0; j < NCH; ++j) {
      const uint32_t slot = su + j * F_SLOT;
      float AB[64];
#pragma unroll
      for (int e = 0; e < 64; ++e) AB[e] = 0.f;
      fence_regs(AB); fence_regs(acc); wgmma_fence();
      const uint64_t bdk = dk128(slot, 0);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) mma128_rs_k(AB, af[ks], (uint32_t)bdk, (uint32_t)(bdk >> 32), (uint32_t)(ks * 32) >> 4, ks > 0);
      wgmma_commit();
      wgmma_wait<0>(); fence_regs(acc); fence_regs(AB);
      uint32_t fh[4][4];                                       // h = bf16(silu(a) b): column group g holds a, group g + 8 holds b
#pragma unroll
      for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float *a = AB + 4 * g + 2 * r, *b = a + 32;
          float s0, s1;
          sigmoid_pair(a[0], a[1], s0, s1);
          fh[g >> 1][((g & 1) ? 2 : 0) + r] = pack_bf16(a[0] * s0 * b[0], a[1] * s1 * b[1]);
        }
      fence_regs(acc); wgmma_fence();
      const uint64_t bd = dsc_(slot + F_WST, 8192, 1024);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) mma64_rs(acc, fh[ks], (uint32_t)bd, (uint32_t)(bd >> 32), (uint32_t)(ks * 2048) >> 4, 1);
      wgmma_commit();                                          // retires under the next chunk's expansion
    }
    wgmma_wait<0>(); fence_regs(acc);
    // ---- out = bf16(x + acc) in place over the x tile, one TMA store ----
#pragma unroll
    for (int gp = 0; gp < 4; ++gp) {
      const uint32_t ad = xu + swz128((uint32_t)mrow, (uint32_t)(16 * (2 * gp + (mi >> 1))));
      uint32_t xr[4];
      ldsm_x4(xr, ad);
      const float* a = acc + 8 * gp;
      stsm_x4(ad, pack_bf16(bf16lo(xr[0]) + a[0], bf16hi(xr[0]) + a[1]), pack_bf16(bf16lo(xr[1]) + a[2], bf16hi(xr[1]) + a[3]),
                  pack_bf16(bf16lo(xr[2]) + a[4], bf16hi(xr[2]) + a[5]), pack_bf16(bf16lo(xr[3]) + a[6], bf16hi(xr[3]) + a[7]));
    }
    fence_proxy_async();
    named_bar_sync(1 + wg, 128);
    if (wtid == 0) {
      tma_store_2d(&mout, sx + buf * R_XB, 0, t * 64);
      tma_store_commit();
      if (i > 0) { tma_store_wait_read<1>(); issue_x(i - 1 + RBUF); }   // tile i - 1 has left its x (and xn) buffer
    }
    if (SAVE) named_bar_sync(1 + wg, 128);                     // the next tile writes the xn buffer of tile i - 1
  }
  if (wtid == 0) tma_store_wait_all();
}
