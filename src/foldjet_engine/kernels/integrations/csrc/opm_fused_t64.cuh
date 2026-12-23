// Native 64-granular fused outer product mean (inference), included by opm_epilogue.cu inside namespace opm_fused.
//
// The 128-token kernel (opm_fused_kernel) works on a tile of 16 i x 8 j = 128 pairs, four c passes of 8 c each; a length that is an odd multiple
// of 64 leaves the persistent grid a fraction of a wave short.  This kernel is designed for 64: its tile is 8 i x 8 j = 64 pairs, valid at every
// multiple of 64 (N / 8 tiles per side), and the c loop is cut into TWO passes of 16 c so that a pass still presents 128 GEMM rows
// (8 i x 16 c: the A box is [BK][16 c][8 i]) to the two consumer warpgroups: the tensor-core mainloop (m64n256 per warpgroup, B tile 8 j x 32 e) is the
// same instruction mix at the same operand reuse as the 128 kernel, while the pairs per work item, the Opair buffer rows and the epilogue are 64.
// A pass's projection is eight 64-wide k chunks (c block cb = c8 index within the pass, e / 8) against the same permuted weight, in the same
// (c8 block, e / 8, c % 8 pair) order as the 128 kernel: every output element is accumulated in exactly the order of the 128 kernel (bit-identical).
// Opair: 8 chunks x [64 pairs][64 k] bf16 (64 KiB, the 128 kernel's size).  The projection is m64n64 per warpgroup (o half) over the 64 pairs.
template <int TS, int TW, int CL>   // ring stages, weight stages, CTAs per cluster (1 or 2: the pair shares B and W by TMA multicast)
__global__ __launch_bounds__(384, 1) void opm_fused_t64_kernel(
    const __grid_constant__ CUtensorMap AMAP, const __grid_constant__ CUtensorMap BMAP, const __grid_constant__ CUtensorMap WMAP,
    const __grid_constant__ CUtensorMap BMAPH, const __grid_constant__ CUtensorMap WMAPH,
    const unsigned* __restrict__ BITS, int BW, const float* __restrict__ BIAS, const __nv_bfloat16* __restrict__ RESIDUAL,
    __nv_bfloat16* __restrict__ Z, int L, int nk, int AFTER, float dmin, float doff) {
  using namespace opm_pro_tma;
  constexpr int T_OP_OFF = TS * STAGE_BYTES, T_W_OFF = T_OP_OFF + OP_BYTES, T_BAR_OFF = T_W_OFF + TW * W_BYTES;
  extern __shared__ char smem_raw[];
  char* smem = smem_raw + ((1024u - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & 1023u)) & 1023u);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + T_BAR_OFF);
  uint64_t* empty = full + TS;
  uint64_t* wfull = empty + TS;
  uint64_t* wempty = wfull + TW;
  uint64_t* cfull = wempty + TW;    // [2]: the mask counts of a tile are in sInv (32 arrivals of producer warp 2)
  uint64_t* cempty = cfull + 2;     // [2]: the epilogue of the tile that used the buffer has read it (8 consumer warps)
  float* sInvAll = reinterpret_cast<float*>(smem + T_BAR_OFF + 512);   // [2][64]
  const int tid = threadIdx.x, wgi = tid >> 7, warp = tid >> 5, lane = tid & 31;
  const uint32_t rank = CL == 2 ? csrc_sm90::tma::cluster_rank() : 0;
  const int gm = CL == 2 ? L / 16 : L / 8, gn = L / 8, ntiles = gm * gn;   // CL 2: a cluster works on 8 i x 2 tiles x 8 j and shares the B / W tiles
  const int t0 = CL == 2 ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, tstep = CL == 2 ? (int)(gridDim.x >> 1) : (int)gridDim.x;
  constexpr int RAS = CL == 2 ? 16 : 32;                                              // i blocks per raster group (A / B panels stay in L2)
  constexpr int CHB = 64 * 128;                                        // bytes of one Opair chunk [64 pairs][64 k]

  if (tid == 0) {
    for (int s = 0; s < TS; ++s) { init(full + s, 1); init(empty + s, 8 * CL); }
    for (int s = 0; s < TW; ++s) { init(wfull + s, 1); init(wempty + s, 8 * CL); }
    for (int s = 0; s < 2; ++s) { init(cfull + s, 32); init(cempty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (CL == 2) csrc_sm90::tma::cluster_sync(); else __syncthreads();

  auto tile_mn = [&](int t, int& m, int& n) {
    const int per = RAS * gn, grp = t / per, first = grp * RAS;
    const int gsz = min(RAS, gm - first), r = t - grp * per;
    m = first + r % gsz;
    n = r / gsz;
  };

  if (wgi == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (warp == 0 && lane == 0) {          // A / B producer
      int it = 0;
      for (int t = t0; t < ntiles; t += tstep) {
        int m, n; tile_mn(t, m, n);
        if (CL == 2) m = 2 * m + (int)rank;
        for (int q = 0; q < 2; ++q) {
          for (int kb = 0; kb < nk; ++kb, ++it) {
            const int slot = it % TS;
            if (CL == 2) csrc_sm90::tma::wait_cluster(empty + slot, ((it / TS) & 1) ^ 1); else wait(empty + slot, ((it / TS) & 1) ^ 1);
            expect(full + slot, STAGE_BYTES);
            char* base = smem + RING_OFF + slot * STAGE_BYTES;
            ld3(&AMAP, base, full + slot, kb * BK, q * 16, m * 8);
            if (CL == 2) csrc_sm90::tma::load_2d_mc(&BMAPH, csrc_sm90::tma::sa(base + A_BYTES + rank * (BN / 2) * BK * 2), full + slot, kb * BK, n * BN + (int)rank * (BN / 2), 3);
            else ld2(&BMAP, base + A_BYTES, full + slot, kb * BK, n * BN);
          }
        }
      }
    } else if (warp == 2) {                 // mask counts of every tile, a tile ahead of the consumers
      int ti2 = 0;
      for (int t = t0; t < ntiles; t += tstep, ++ti2) {
        int m, n; tile_mn(t, m, n);
        if (CL == 2) m = 2 * m + (int)rank;
        const int b = ti2 & 1;
        wait(cempty + b, ((ti2 >> 1) & 1) ^ 1);
        for (int idx = lane; idx < 64; idx += 32) {
          const int il = idx >> 3, jl = idx & 7;
          const uint4* bi = reinterpret_cast<const uint4*>(BITS + (size_t)(m * 8 + il) * BW);
          const uint4* bj = reinterpret_cast<const uint4*>(BITS + (size_t)(n * 8 + jl) * BW);
          int cnt = 0;
#pragma unroll 4
          for (int k = 0; k < BW / 4; ++k) {
            const uint4 x = __ldg(bi + k), y = __ldg(bj + k);
            cnt += __popc(x.x & y.x) + __popc(x.y & y.y) + __popc(x.z & y.z) + __popc(x.w & y.w);
          }
          sInvAll[b * 64 + idx] = 1.0f / (fmaxf(float(cnt), dmin) + doff);
        }
        arrive(cfull + b);
      }
    } else if (warp == 1 && lane == 0) {   // projection weight producer: a pass's 128 KiB slice, WSTAGES stages of [128 o][64 k]
      int wit = 0;
      for (int t = t0; t < ntiles; t += tstep) {
        for (int q = 0; q < 2; ++q) {
          for (int kc = 0; kc < 8; ++kc, ++wit) {
            const int slot = wit % TW;
            if (CL == 2) csrc_sm90::tma::wait_cluster(wempty + slot, ((wit / TW) & 1) ^ 1); else wait(wempty + slot, ((wit / TW) & 1) ^ 1);
            expect(wfull + slot, W_BYTES);
            if (CL == 2) csrc_sm90::tma::load_2d_mc(&WMAPH, csrc_sm90::tma::sa(smem + T_W_OFF + slot * W_BYTES + rank * 8192), wfull + slot, q * 512 + kc * WK, (int)rank * 64, 3);
            else ld2(&WMAP, smem + T_W_OFF + slot * W_BYTES, wfull + slot, q * 512 + kc * WK, 0);
          }
        }
      }
    }
    if (CL == 2) { __syncwarp(); csrc_sm90::tma::cluster_sync(); }   // no CTA leaves while its peer can still write into it
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = wgi - 1;                  // consumer warpgroup: GEMM rows [64 cw, 64 cw + 64) = i in [4 cw, 4 cw + 4); o in [64 cw, 64 cw + 64)
  const int w4 = warp & 3;
  const int ctid = tid - 128;
  float bias_r[2];
  bias_r[0] = BIAS[cw * 64 + w4 * 16 + (lane >> 2)];
  bias_r[1] = BIAS[cw * 64 + w4 * 16 + (lane >> 2) + 8];
  int it = 0, wit = 0, ti = 0;
  float acc[128];
  float acc2[32];
  for (int t = t0; t < ntiles; t += tstep, ++ti) {
    int m, n; tile_mn(t, m, n);
        if (CL == 2) m = 2 * m + (int)rank;
    float* sInv = sInvAll + (ti & 1) * 64;
#pragma unroll 1
    for (int q = 0; q < 2; ++q) {
      int prev = -1;
#pragma unroll 1
      for (int kb = 0; kb < nk; ++kb, ++it) {
        const int slot = it % TS;
        wait(full + slot, (it / TS) & 1);
        const char* base = smem + RING_OFF + slot * STAGE_BYTES;
        wg::fence();
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks)
          mma_m64n256k16_ss(desc_k(base + cw * (64 * BK * 2) + ks * 32), desc_k(base + A_BYTES + ks * 32), acc, (kb | ks) != 0);
        wg::commit();
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (prev >= 0) {
          __syncwarp();
          if (lane == 0) { arrive(empty + prev); if (CL == 2) csrc_sm90::tma::arrive_remote(empty + prev, rank ^ 1); }
        }
        prev = slot;
      }
      wg::wait();
      __syncwarp();
      if (lane == 0) { arrive(empty + prev); if (CL == 2) csrc_sm90::tma::arrive_remote(empty + prev, rank ^ 1); }
      // ---- accumulator -> Opair[cb * 4 + e / 8][pair = 8 i + j][c % 8, e % 8]: warp w4 holds one i (rows i * 16 + c: row half h = c / 8)
      {
        const int i = cw * 4 + w4, c8 = lane >> 2, e_lo2 = (lane & 3) * 2;
        char* op = smem + T_OP_OFF;
#pragma unroll
        for (int tt = 0; tt < 32; ++tt) {
          const int jl = tt >> 2, kc = tt & 3;
          const int p = i * 8 + jl;
#pragma unroll
          for (int h = 0; h < 2; ++h)
            *reinterpret_cast<__nv_bfloat162*>(op + (h * 4 + kc) * CHB + p * 128 + ((c8 ^ jl) << 4) + e_lo2 * 2) =
                __floats2bfloat162_rn(acc[4 * tt + 2 * h], acc[4 * tt + 2 * h + 1]);
        }
      }
      wg::proxy_fence();
      asm volatile("bar.sync 2, 256;\n" ::: "memory");
      // ---- projection of pass q: z^T += W_q Opair^T, eight 64-k chunks in the 128 kernel's order
      int wprev = -1;
#pragma unroll 1
      for (int kc = 0; kc < 8; ++kc, ++wit) {
        const int slot = wit % TW;
        wait(wfull + slot, (wit / TW) & 1);
        const char* wb = smem + T_W_OFF + slot * W_BYTES + cw * 8192;
        const char* ob = smem + T_OP_OFF + kc * CHB;
        wg::fence();
#pragma unroll
        for (int ks = 0; ks < WK / 16; ++ks)
          wg::mma_m64n64k16(wg::desc(wb + ks * 32), wg::desc(ob + ks * 32), acc2, (q | kc | ks) != 0);
        wg::commit();
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (wprev >= 0) {
          __syncwarp();
          if (lane == 0) { arrive(wempty + wprev); if (CL == 2) csrc_sm90::tma::arrive_remote(wempty + wprev, rank ^ 1); }
        }
        wprev = slot;
      }
      wg::wait();
      __syncwarp();
      if (lane == 0) { arrive(wempty + wprev); if (CL == 2) csrc_sm90::tma::arrive_remote(wempty + wprev, rank ^ 1); }
    }
    asm volatile("bar.sync 2, 256;\n" ::: "memory");
    wait(cfull + (ti & 1), (ti >> 1) & 1);   // the tile's mask counts (producer warp 2)
    {
      __nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(smem + T_OP_OFF);   // [64 pairs][136]
#pragma unroll
      for (int t2 = 0; t2 < 8; ++t2) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int o = cw * 64 + w4 * 16 + (lane >> 2) + h * 8;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int p = t2 * 8 + (lane & 3) * 2 + u;
            const float a = acc2[4 * t2 + 2 * h + u], iv = sInv[p], b = bias_r[h];
            st[p * 136 + o] = __float2bfloat16_rn(AFTER ? (a + b) * iv : fmaf(a, iv, b));
          }
        }
      }
    }
    asm volatile("bar.sync 2, 256;\n" ::: "memory");
    if (lane == 0) arrive(cempty + (ti & 1));   // sInv[ti & 1] is free for the tile after next
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int idx = v * 256 + ctid, p = idx >> 4, ch = idx & 15;
      uint4 val = *reinterpret_cast<const uint4*>(smem + T_OP_OFF + p * 272 + ch * 16);
      const size_t zi = (((size_t)(m * 8 + (p >> 3)) * L + (n * 8 + (p & 7))) * 128) + ch * 8;
      if (RESIDUAL != nullptr) {
        const uint4 r = *reinterpret_cast<const uint4*>(RESIDUAL + zi);
        __nv_bfloat162* a2p = reinterpret_cast<__nv_bfloat162*>(&val);
        const __nv_bfloat162* r2p = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
        for (int q2 = 0; q2 < 4; ++q2) a2p[q2] = __hadd2(a2p[q2], r2p[q2]);
      }
      *reinterpret_cast<uint4*>(Z + zi) = val;
    }
  }
  if (CL == 2) csrc_sm90::tma::cluster_sync();
}
