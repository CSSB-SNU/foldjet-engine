// opm_dgrad_st2.cuh -- opm_dgrad_kernel with the dz tile staged by cp.async instead of register round trips, included by opm_epilogue.cu inside its
// anonymous namespace (bf16 build).
//
// Measured on the shipped kernel (H100, cz 384, L 192): the dz staging (global read, / n, bf16, swizzled smem store, dz/n global store) is ~30 % of its
// time, and it is bound by instructions / serialisation, not by read latency (an L2 prefetch of the next tile changed nothing).  The shipped staging
// walks a thread's rows in batches of 8 (load 8, convert 8, store 8), so a thread sees four load latencies in a row, and every one of the 48 threads of
// a row divides by the mask count on its own.  Here:
//   * the 128 reciprocals 1 / n are computed once (one thread per pair) into shared memory;
//   * every 16-byte piece of the tile is issued as one cp.async straight into its swizzled place in A (no registers, all of them in flight at once),
//     and the first Wo^T chunk is requested behind them;
//   * one in-place pass over the thread's own pieces then does the work: raw dz from shared memory, the dbo partial (raw or divided), / n, bf16,
//     back into A and out to dz/n.
// A thread keeps the shipped kernel's z slot and visits its rows in the same order, and the reciprocal is the same IEEE division: the same bits.
__global__ __launch_bounds__(DG_THREADS) void opm_dgrad_st2_kernel(
    const __nv_bfloat16* __restrict__ DZ, const float* __restrict__ NORM, const __nv_bfloat16* __restrict__ WOT,
    __nv_bfloat16* __restrict__ DZP, float* __restrict__ DBO, int NI, int NJ, long M, int AFTER, const __grid_constant__ CUtensorMap DO_MAP) {
  extern __shared__ char smem[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem + ((1024u - (sbase & 1023u)) & 1023u));
  constexpr int WBUF = dg_wbuf(KZ, false);
  constexpr int WSZ = (KZ / 64) * CHUNK * 64;
  __nv_bfloat16* sW = sA + (KZ / 64) * DG_NP * 64;
  __nv_bfloat16* sO = sW + WBUF * WSZ;
  const int tid = threadIdx.x, lane = tid & 31;
  const int wgi = tid >> 7, wl = (tid >> 5) & 3;
  const int i0 = blockIdx.y * DG_BI, j0 = blockIdx.x * DG_BJ;
  constexpr int SLOTS = KZ / 8, RPP = DG_THREADS / SLOTS;
  static_assert(RPP >= 1, "a dz row must fit in one pass");
  float* sinv = reinterpret_cast<float*>(sO) + 2048;         // after the dbo scratch (<= 2048 floats), inside the 16 KiB output tile
  static_assert(RPP * KZ <= 2048, "the dbo scratch must leave room for the reciprocals");
  auto load_w = [&](int ck, __nv_bfloat16* dst) {
    for (int q = tid; q < CHUNK * KZ / 8; q += DG_THREADS) {
      const int kc = q % (KZ / 8), n = q / (KZ / 8);
      __pipeline_memcpy_async(dst + wg::off_n(CHUNK, kc >> 3, n, kc & 7), WOT + (size_t)(ck * CHUNK + n) * CZ + kc * 8, 16);
    }
    __pipeline_commit();
  };

  const bool stager = tid < RPP * SLOTS;
  const int z8 = (tid % SLOTS) * 8, r0 = tid / SLOTS;
  if (stager) {
#pragma unroll 4
    for (int p = r0; p < DG_NP; p += RPP) {
      const int il = p / DG_BJ, jl = p - il * DG_BJ;
      __pipeline_memcpy_async(sA + wg::off(z8 >> 6, p, (z8 >> 3) & 7), DZ + (size_t)((i0 + il) * NJ + (j0 + jl)) * CZ + z8, 16);
    }
  }
  __pipeline_commit();
  if (tid < DG_NP) {
    const int il = tid / DG_BJ, jl = tid - il * DG_BJ;
    sinv[tid] = 1.0f / NORM[(i0 + il) * NJ + (j0 + jl)];
  }
  if (WBUF == 2) load_w(0, sW);
  __pipeline_wait_prior(WBUF == 2 ? 1 : 0);                      // the dz pieces (the weight chunk, if requested, may still be in flight)
  __syncthreads();                                                 // reciprocals visible; every thread's own pieces have landed

  float bo[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) bo[t] = 0.f;
  if (stager) {
#pragma unroll 2
    for (int p = r0; p < DG_NP; p += RPP) {
      const int il = p / DG_BJ, jl = p - il * DG_BJ;
      __nv_bfloat16* ps = sA + wg::off(z8 >> 6, p, (z8 >> 3) & 7);
      uint4 val = *reinterpret_cast<const uint4*>(ps);
      const float inv = sinv[p];
      __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&val);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        float2 f = __bfloat1622float2(h[t]);
        if (!AFTER) { bo[2 * t] += f.x; bo[2 * t + 1] += f.y; }
        f.x *= inv; f.y *= inv;
        if (AFTER) { bo[2 * t] += f.x; bo[2 * t + 1] += f.y; }
        h[t] = __float22bfloat162_rn(f);
      }
      *reinterpret_cast<uint4*>(ps) = val;
      *reinterpret_cast<uint4*>(DZP + (size_t)((i0 + il) * NJ + (j0 + jl)) * CZ + z8) = val;
    }
  }
  {
    float* sbo = reinterpret_cast<float*>(sO);
    if (stager) {
      *reinterpret_cast<float4*>(sbo + r0 * CZ + z8) = make_float4(bo[0], bo[1], bo[2], bo[3]);
      *reinterpret_cast<float4*>(sbo + r0 * CZ + z8 + 4) = make_float4(bo[4], bo[5], bo[6], bo[7]);
    }
    __syncthreads();
    for (int z = tid; z < CZ; z += DG_THREADS) {
      float s = 0.f;
#pragma unroll
      for (int g = 0; g < RPP; ++g) s += sbo[g * CZ + z];
      DBO[(size_t)(blockIdx.y * gridDim.x + blockIdx.x) * CZ + z] = s;
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int ck = 0; ck < NCH / CHUNK; ++ck) {
    __nv_bfloat16* swc = sW;
    float acc[32];
    if (WBUF == 2) {
      if (ck + 1 < NCH / CHUNK) load_w(ck + 1, sW + ((ck + 1) & 1) * WSZ); else __pipeline_commit();
      swc = sW + (ck & 1) * WSZ;
      __pipeline_wait_prior(1);
    } else {
      load_w(ck, sW);
      __pipeline_wait_prior(0);
    }
    __syncthreads();
    wg::fence();
#pragma unroll
    for (int ks = 0; ks < KZ / 16; ++ks) {
      const int blk = ks >> 2, kk = (ks & 3) * 2;
      wg::mma_m64n64k16(wg::desc(sA + wg::off(blk, wgi * 64, kk)), wg::desc(swc + wg::off_n(CHUNK, blk, 0, kk)), acc, ks == 0 ? 0 : 1);
    }
    wg::commit();
    wg::wait();
    if (tid == 0) tma::wait_read();
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < CHUNK / 8; ++nt) {
      const int n = nt * 8 + (lane & 3) * 2, p = wgi * 64 + wl * 16 + (lane >> 2);
      *reinterpret_cast<__nv_bfloat162*>(sO + dg_box(p, n)) = __float22bfloat162_rn(make_float2(acc[nt * 4 + 0], acc[nt * 4 + 1]));
      *reinterpret_cast<__nv_bfloat162*>(sO + dg_box(p + 8, n)) = __float22bfloat162_rn(make_float2(acc[nt * 4 + 2], acc[nt * 4 + 3]));
    }
    wg::proxy_fence();
    __syncthreads();
    if (tid == 0) {
      tma::store_4d(&DO_MAP, static_cast<uint32_t>(__cvta_generic_to_shared(sO)), 0, j0 * CH / 64, ck * (CHUNK / CH), i0);
      tma::commit();
    }
  }
  if (tid == 0) tma::wait_all();
}
