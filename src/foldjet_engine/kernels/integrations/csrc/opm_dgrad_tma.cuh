// opm_dgrad_tma.cuh -- opm_dgrad_st2_kernel with the Wo^T chunk loaded by TMA behind an mbarrier, included by opm_epilogue.cu inside its anonymous
// namespace (bf16 build, KZ 384 / 512).
//
// In the staged kernel every thread issues its share of each Wo^T chunk as 16-byte cp.async with its own swizzled address (16 chunks of 48 / 64 KiB
// per tile).  Here one thread issues KZ / 64 boxes per chunk and the 128-byte swizzle is the tensor map's; the ring depth is unchanged (two chunks at
// KZ 384, one at KZ 512, where the load overlaps the output store).  Measured on H100, L 64..640: 0.77-0.86 of the staged kernel's time.
// Same k16 steps, same rounding, same dbo grouping: the same bits.  (Issuing the next chunk's wgmma ahead of the output store was also measured: slower.)
template <int K>
__global__ __launch_bounds__(DG_THREADS, 1) void opm_dgrad_tma_kernel(
    const __nv_bfloat16* __restrict__ DZ, const float* __restrict__ NORM, __nv_bfloat16* __restrict__ DZP, float* __restrict__ DBO, int NI, int NJ,
    int AFTER, const __grid_constant__ CUtensorMap DO_MAP, const __grid_constant__ CUtensorMap W_MAP) {
  if constexpr (K == 384 || K == 512) {
    extern __shared__ char smem[];
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem + ((1024u - (sbase & 1023u)) & 1023u));
    constexpr int WBUF = K == 384 ? 2 : 1;
    constexpr int WSZ = (K / 64) * CHUNK * 64, N = NCH / CHUNK;
    __nv_bfloat16* sW = sA + (K / 64) * DG_NP * 64;
    __nv_bfloat16* sO = sW + WBUF * WSZ;
    uint64_t* bars = reinterpret_cast<uint64_t*>(sO + DG_NP * CHUNK);
    const int tid = threadIdx.x, lane = tid & 31;
    const int wgi = tid >> 7, wl = (tid >> 5) & 3;
    const int i0 = blockIdx.y * DG_BI, j0 = blockIdx.x * DG_BJ;
    constexpr int SLOTS = K / 8, RPP = DG_THREADS / SLOTS;
    static_assert(RPP * K <= 2048, "the dbo scratch must leave room for the reciprocals");
    float* sinv = reinterpret_cast<float*>(sO) + 2048;
    auto load_w = [&](int ck) {
      if (tid == 0) {
        uint64_t* b = bars + (ck % WBUF);
        __nv_bfloat16* dst = sW + (ck % WBUF) * WSZ;
        csrc_sm90::tma::expect_tx(b, WSZ * 2);
#pragma unroll
        for (int blk = 0; blk < K / 64; ++blk)
          csrc_sm90::tma::load_2d(&W_MAP, csrc_sm90::tma::sa(dst + blk * CHUNK * 64), b, blk * 64, ck * CHUNK);
      }
    };
    if (tid == 0) {
      for (int b = 0; b < WBUF; ++b) csrc_sm90::tma::bar_init(bars + b, 1);
      csrc_sm90::tma::bar_init_fence();
    }
    __syncthreads();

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
    load_w(0);
    __pipeline_wait_prior(0);
    __syncthreads();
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
    wg::proxy_fence();
    __syncthreads();

#pragma unroll 1
    for (int ck = 0; ck < N; ++ck) {
      if (WBUF == 2 && ck + 1 < N) load_w(ck + 1);      // that buffer's last reader finished before the previous iteration's barriers
      csrc_sm90::tma::wait(bars + (ck % WBUF), (ck / WBUF) & 1);
      const __nv_bfloat16* swc = sW + (ck % WBUF) * WSZ;
      float acc[32];
      wg::fence();
#pragma unroll
      for (int ks = 0; ks < K / 16; ++ks) {
        const int blk = ks >> 2, kk = (ks & 3) * 2;
        wg::mma_m64n64k16(wg::desc(sA + wg::off(blk, wgi * 64, kk)), wg::desc(swc + wg::off_n(CHUNK, blk, 0, kk)), acc, ks == 0 ? 0 : 1);
      }
      wg::commit();
      wg::wait();
      if (tid == 0) tma::wait_read();
      __syncthreads();
      if (WBUF == 1 && ck + 1 < N) load_w(ck + 1);      // overlaps the output tile below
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
}
constexpr int dg_tma_smem(int kz) {
  return 1024 + ((kz / 64) * DG_NP * 64 + (kz == 384 ? 2 : 1) * (kz / 64) * CHUNK * 64 + DG_NP * CHUNK) * 2 + 64;
}
