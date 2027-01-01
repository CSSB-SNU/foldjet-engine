// attn_core.cuh -- pair-bias attention core of tok.cu (mma.sync m16n8k16 bf16, fp32 accumulation, head dim 64), forward and backward.
#pragma once
// ------------------------------------------------------------------------------------------------ attention core (mma.sync)
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g)); }
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(n)); }
DEVI void cp_wait_dyn(int n) {
  switch (n) {
    case 0: cp_wait<0>(); break; case 1: cp_wait<1>(); break; case 2: cp_wait<2>(); break; case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break; case 5: cp_wait<5>(); break; case 6: cp_wait<6>(); break; default: cp_wait<7>(); break;
  }
}
DEVI void ldsm4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI void ldsm4t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t pack2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI float2 unpack2(uint32_t u) { return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)); }
DEVI float ex2(float a) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
// [rows][64] bf16 tile, 128-B rows, 16-B chunks XOR-swizzled by row
DEVI uint32_t swz(int row, int col) { return row * 128 + ((((col >> 3) ^ (row & 7))) << 4) + ((col & 7) << 1); }
// 64 x 64 tile from global (row stride ld elements) -> swizzled smem, 128 threads
template <int NT = 128>
DEVI void load_tile(uint32_t s, const bf16* g, int ld) {
#pragma unroll
  for (int i = 0; i < 512 / NT; i++) {
    int id = threadIdx.x + NT * i, r = id >> 3, ch = id & 7;
    cp16(s + swz(r, ch * 8), g + (size_t)r * ld + ch * 8);
  }
}
// A fragment (16 x 16, row-major [m][k] tile) rows r0.., cols k0..
DEVI void lda(uint32_t* a, uint32_t s, int r0, int k0) {
  int l = threadIdx.x & 31;
  ldsm4(a[0], a[1], a[2], a[3], s + swz(r0 + (l & 7) + ((l >> 3) & 1) * 8, k0 + (l >> 4) * 8));
}
// B fragments of two n8 tiles from a [n][k] tile (k contiguous): n0..n0+15, k0..k0+15 -> (b[0], b[1]) tile n0, (b[2], b[3]) tile n0+8
DEVI void ldb_nk(uint32_t* b, uint32_t s, int n0, int k0) {
  int l = threadIdx.x & 31;
  ldsm4(b[0], b[1], b[2], b[3], s + swz(n0 + (l & 7) + (l >> 4) * 8, k0 + ((l >> 3) & 1) * 8));
}
// B fragments of two n8 tiles from a [k][n] tile (n contiguous): k0..k0+15, n0..n0+15
DEVI void ldb_kn(uint32_t* b, uint32_t s, int k0, int n0) {
  int l = threadIdx.x & 31;
  ldsm4t(b[0], b[1], b[2], b[3], s + swz(k0 + (l & 7) + ((l >> 3) & 1) * 8, n0 + (l >> 4) * 8));
}

// BT: the pair-bias element type, bf16 (inference) or float (training: fp32 logits into the softmax).
template <class BT> struct BiasPair { using type = uint32_t; };
template <> struct BiasPair<float> { using type = float2; };
DEVI float2 bias2(uint32_t v) { return unpack2(v); }
DEVI float2 bias2(float2 v) { return v; }

// grid (N / 64, H, B), 128 threads: 64 query rows (16 per warp) against all N keys, online softmax over 64-key blocks.
// QK [M, 2D] (qn | kn), P [M, 4D] (v at 2D, g at 3D), bias [B, H, N, N]. Writes OG = sigmoid(g) O (bf16 [M, D]); with SAVE also
// O (bf16) and lse [B, H, N] (log2 units of the scaled logits).
// KS = 2: 8 warps, warp w takes query rows (w & 3) * 16 and the key blocks j with j % 2 == w / 4; the two halves merge (m, l, acc) in smem.
template <int NB, bool SAVE, int KS, class BT>
__global__ void __launch_bounds__(128 * KS) k_attn_fwd(const bf16* __restrict__ QK, const bf16* __restrict__ P, const BT* __restrict__ bias,
                                                  bf16* __restrict__ O, bf16* __restrict__ OG, float* __restrict__ lse, int H, float sl2) {
  constexpr int N = NB * 64;
  const int qt = blockIdx.x, h = blockIdx.y, b = blockIdx.z, D = H * 64;
  static_assert(NB % KS == 0, "key split");
  const int w = (threadIdx.x >> 5) & 3, kh = threadIdx.x >> 7, l = threadIdx.x & 31;
  extern __shared__ __align__(1024) uint8_t sm[];
#ifdef RFD4_SM86
  constexpr int STAGES = NB < 2 ? NB : 2;
  const uint32_t sQ = smem_u32(sm), sK = sQ + 8192, sV = sK + STAGES * 8192;
  const size_t rb = (size_t)b * N;
  load_tile<128 * KS>(sQ, QK + (rb + qt * 64) * 2 * D + h * 64, 2 * D);
  load_tile<128 * KS>(sK, QK + rb * 2 * D + D + h * 64, 2 * D);
  load_tile<128 * KS>(sV, P + rb * 4 * D + 2 * D + h * 64, 4 * D);
  cp_commit();
  if constexpr (NB > 1) {
    load_tile<128 * KS>(sK + 8192, QK + (rb + 64) * 2 * D + D + h * 64, 2 * D);
    load_tile<128 * KS>(sV + 8192, P + (rb + 64) * 4 * D + 2 * D + h * 64, 4 * D);
    cp_commit();
  }
#else
  const uint32_t sQ = smem_u32(sm), sK = sQ + 8192, sV = sK + NB * 8192;
  const size_t rb = (size_t)b * N;
  load_tile<128 * KS>(sQ, QK + (rb + qt * 64) * 2 * D + h * 64, 2 * D);
#pragma unroll
  for (int j = 0; j < NB; j++) {
    load_tile<128 * KS>(sK + j * 8192, QK + (rb + j * 64) * 2 * D + D + h * 64, 2 * D);
    load_tile<128 * KS>(sV + j * 8192, P + (rb + j * 64) * 4 * D + 2 * D + h * 64, 4 * D);
    cp_commit();
  }
#endif
  const int q0 = qt * 64 + w * 16 + (l >> 2);            // this thread's rows q0, q0 + 8
  const BT* brow = bias + (((size_t)b * H + h) * N + q0) * N + (l & 3) * 2;
  float mx[2] = {-1e30f, -1e30f}, ls[2] = {0.f, 0.f}, acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t qf[4][4];
#pragma unroll
  for (int it = 0; it < NB / KS; it++) {
    const int j = it * KS + kh;
#ifdef RFD4_SM86
    const int st = j & 1;
#else
    const int st = j;
#endif
    using BP = typename BiasPair<BT>::type;
    BP bb[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      bb[nt][0] = __ldg(reinterpret_cast<const BP*>(brow + j * 64 + nt * 8));
      bb[nt][1] = __ldg(reinterpret_cast<const BP*>(brow + 8 * N + j * 64 + nt * 8));
    }
#ifdef RFD4_SM86
    if (j + 1 < NB) cp_wait<1>(); else cp_wait<0>();
#else
    cp_wait_dyn(NB - KS * (it + 1));
#endif
    __syncthreads();
    if (it == 0) {
#pragma unroll
      for (int kk = 0; kk < 4; kk++) lda(qf[kk], sQ, w * 16, kk * 16);
    }
    float s[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t bf[4];
        ldb_nk(bf, sK + st * 8192, np * 16, kk * 16);
        mma(s[2 * np], qf[kk], bf[0], bf[1]);
        mma(s[2 * np + 1], qf[kk], bf[2], bf[3]);
      }
    float bm[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      float2 b0 = bias2(bb[nt][0]), b1 = bias2(bb[nt][1]);
      s[nt][0] = s[nt][0] * sl2 + b0.x * LOG2E; s[nt][1] = s[nt][1] * sl2 + b0.y * LOG2E;
      s[nt][2] = s[nt][2] * sl2 + b1.x * LOG2E; s[nt][3] = s[nt][3] * sl2 + b1.y * LOG2E;
      bm[0] = fmaxf(bm[0], fmaxf(s[nt][0], s[nt][1])); bm[1] = fmaxf(bm[1], fmaxf(s[nt][2], s[nt][3]));
    }
    float al[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      bm[r] = fmaxf(bm[r], __shfl_xor_sync(0xffffffffu, bm[r], 1));
      bm[r] = fmaxf(bm[r], __shfl_xor_sync(0xffffffffu, bm[r], 2));
      float mn = fmaxf(mx[r], bm[r]);
      al[r] = ex2(mx[r] - mn);
      mx[r] = mn;
      ls[r] *= al[r];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) { acc[i][0] *= al[0]; acc[i][1] *= al[0]; acc[i][2] *= al[1]; acc[i][3] *= al[1]; }
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = ex2(s[nt][0] - mx[0]); s[nt][1] = ex2(s[nt][1] - mx[0]);
      s[nt][2] = ex2(s[nt][2] - mx[1]); s[nt][3] = ex2(s[nt][3] - mx[1]);
      ls[0] += s[nt][0] + s[nt][1]; ls[1] += s[nt][2] + s[nt][3];
    }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t a[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                       pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
      for (int dp = 0; dp < 4; dp++) {
        uint32_t bf[4];
        ldb_kn(bf, sV + st * 8192, kk * 16, dp * 16);
        mma(acc[2 * dp], a, bf[0], bf[1]);
        mma(acc[2 * dp + 1], a, bf[2], bf[3]);
      }
    }
#ifdef RFD4_SM86
    if (j + 2 < NB) {
      __syncthreads();
      load_tile<128 * KS>(sK + st * 8192, QK + (rb + (j + 2) * 64) * 2 * D + D + h * 64, 2 * D);
      load_tile<128 * KS>(sV + st * 8192, P + (rb + (j + 2) * 64) * 4 * D + 2 * D + h * 64, 4 * D);
      cp_commit();
    }
#endif
  }
  if (KS == 2) {          // merge the key halves: the upper warps hand (m, l, acc) to the lower ones
    float* mg = reinterpret_cast<float*>(sm + 8192 + 2 * NB * 8192) + (w * 32 + l) * 36;
    if (kh) {
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) mg[i * 4 + k] = acc[i][k];
      mg[32] = mx[0]; mg[33] = mx[1]; mg[34] = ls[0]; mg[35] = ls[1];
    }
    __syncthreads();
    if (kh) return;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const float mo = mg[32 + r], mn = fmaxf(mx[r], mo), a0 = ex2(mx[r] - mn), a1 = ex2(mo - mn);
      mx[r] = mn;
      ls[r] = ls[r] * a0 + mg[34 + r] * a1;
#pragma unroll
      for (int i = 0; i < 8; i++) { acc[i][2 * r] = acc[i][2 * r] * a0 + mg[i * 4 + 2 * r] * a1; acc[i][2 * r + 1] = acc[i][2 * r + 1] * a0 + mg[i * 4 + 2 * r + 1] * a1; }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 1);
    ls[r] += __shfl_xor_sync(0xffffffffu, ls[r], 2);
  }
  const float inv[2] = {1.f / ls[0], 1.f / ls[1]};
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const size_t row = rb + q0 + r * 8;
    const bf16* gp = P + row * 4 * D + 3 * D + h * 64 + (l & 3) * 2;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      float o0 = acc[nt][2 * r] * inv[r], o1 = acc[nt][2 * r + 1] * inv[r];
      float2 g = unpack2(__ldg(reinterpret_cast<const unsigned int*>(gp + nt * 8)));
      const size_t off = row * D + h * 64 + nt * 8 + (l & 3) * 2;
      if (SAVE) *reinterpret_cast<uint32_t*>(O + off) = pack2(o0, o1);
      *reinterpret_cast<uint32_t*>(OG + off) = pack2(o0 * sigm(g.x), o1 * sigm(g.y));
    }
    if (SAVE && (l & 3) == 0) lse[((size_t)b * H + h) * N + q0 + r * 8] = mx[r] + __log2f(ls[r]);
  }
}

// grid (N / 64, H, B), 128 threads: 64 keys (16 per warp) against all N queries (64-query blocks, 2-stage cp.async ring).
// dK (fp32 [M, D]) and dV (bf16 into dP[:, 2D:3D]) complete per CTA; dQ as NB fp32 partials dqp[kt] [M, D]; dbias [B, H, N, N] DT
// (fp32, or bf16 = the bf16 dS tile, also for an fp32 bias).
// QS > 1: the queries are split over QS CTAs per key tile (blocks i = qs, qs + QS, ...); dK / dV leave as QS fp32 partials.
template <int NB, int QS, class BT, class DT = BT>
__global__ void __launch_bounds__(128) k_attn_bwd(const bf16* __restrict__ QK, const bf16* __restrict__ P, const bf16* __restrict__ dO,
                                                  const BT* __restrict__ bias, const float* __restrict__ lse, const float* __restrict__ Dd,
                                                  DT* __restrict__ dbias, float* __restrict__ dqp, float* __restrict__ dkf, float* __restrict__ dvf,
                                                  int H, float sl2, float scale) {
  constexpr int N = NB * 64, NI = NB / QS;
  static_assert(NB % QS == 0, "query split");
  const int kt = blockIdx.x, h = blockIdx.y, b = blockIdx.z / QS, qs = blockIdx.z % QS, D = H * 64, M = (gridDim.z / QS) * N;
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  extern __shared__ __align__(1024) uint8_t sm[];
  // K | V | 2 x (Q | dO | bias) | dS | 2 x (lse | Dd)
  constexpr bool B32 = sizeof(BT) == 4;                 // fp32 bias tile: plain row-major [q][key] floats (16 KB)
  constexpr int STAGE = 16384 + 4096 * sizeof(BT);
  const uint32_t sK = smem_u32(sm), sV = sK + 8192, sR = sV + 8192, sS = sR + 2 * STAGE;
  float* sL = reinterpret_cast<float*>(sm + 16384 + 2 * STAGE + 8192);
  const size_t rb = (size_t)b * N, bh = (size_t)b * H + h;
  load_tile(sK, QK + (rb + kt * 64) * 2 * D + D + h * 64, 2 * D);
  load_tile(sV, P + (rb + kt * 64) * 4 * D + 2 * D + h * 64, 4 * D);
  auto issue = [&](int it) {
    const int i = qs + it * QS;
    const uint32_t st = sR + (it & 1) * STAGE;
    load_tile(st, QK + (rb + i * 64) * 2 * D + h * 64, 2 * D);
    load_tile(st + 8192, dO + (rb + i * 64) * D + h * 64, D);
    if constexpr (B32) {
      for (int c = threadIdx.x; c < 1024; c += 128) cp16(st + 16384 + c * 16, bias + (bh * N + i * 64 + (c >> 4)) * N + kt * 64 + (c & 15) * 4);
    } else {
      load_tile(st + 16384, bias + (bh * N + i * 64) * N + kt * 64, N);
    }
    if (threadIdx.x < 32) {
      const int t = threadIdx.x;      // 16 chunks of lse, 16 of Dd
      const float* src = (t < 16 ? lse : Dd) + bh * N + i * 64 + (t & 15) * 4;
      cp16(smem_u32(sL + (it & 1) * 128 + (t >> 4) * 64 + (t & 15) * 4), src);
    }
  };
  issue(0);
  cp_commit();
  float dk[8][4], dv[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int k = 0; k < 4; k++) dk[i][k] = dv[i][k] = 0.f;
  uint32_t kf[4][4], vf[4][4];
  const int kr = w * 16 + (l >> 2);              // this thread's keys kr, kr + 8 (within the tile)
  for (int it = 0; it < NI; it++) {
    const int i = qs + it * QS;
    if (it + 1 < NI) { issue(it + 1); cp_commit(); cp_wait<1>(); } else cp_wait<0>();
    __syncthreads();
    if (it == 0) {
#pragma unroll
      for (int kk = 0; kk < 4; kk++) { lda(kf[kk], sK, w * 16, kk * 16); lda(vf[kk], sV, w * 16, kk * 16); }
    }
    const uint32_t sQ = sR + (it & 1) * STAGE, sO = sQ + 8192, sB = sQ + 16384;
    const float* L = sL + (it & 1) * 128;
    float s[8][4], dp[8][4];
#pragma unroll
    for (int t = 0; t < 8; t++)
#pragma unroll
      for (int k = 0; k < 4; k++) s[t][k] = dp[t][k] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t bf[4];
        ldb_nk(bf, sQ, np * 16, kk * 16);
        mma(s[2 * np], kf[kk], bf[0], bf[1]);
        mma(s[2 * np + 1], kf[kk], bf[2], bf[3]);
        ldb_nk(bf, sO, np * 16, kk * 16);
        mma(dp[2 * np], vf[kk], bf[0], bf[1]);
        mma(dp[2 * np + 1], vf[kk], bf[2], bf[3]);
      }
    // P^T and dS^T (rows = keys kr / kr + 8, cols = queries qc / qc + 1)
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      const int qc = nt * 8 + (l & 3) * 2;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int q = qc + (k & 1), key = kr + (k >> 1) * 8;
        float bv;
        if constexpr (B32) bv = reinterpret_cast<const float*>(sm + (sB - sK))[q * 64 + key];
        else bv = __bfloat162float(*reinterpret_cast<const bf16*>(sm + (sB - sK) + swz(q, key)));
        const float p = ex2(s[nt][k] * sl2 + bv * LOG2E - L[q]);
        s[nt][k] = p;
        dp[nt][k] = p * (dp[nt][k] - L[64 + q]);
      }
    }
    // dV += P^T dO, dK += dS^T Q (A from registers, k = queries)
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t ap[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]), pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                        pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
      uint32_t ad[4] = {pack2(dp[2 * kk][0], dp[2 * kk][1]), pack2(dp[2 * kk][2], dp[2 * kk][3]), pack2(dp[2 * kk + 1][0], dp[2 * kk + 1][1]),
                        pack2(dp[2 * kk + 1][2], dp[2 * kk + 1][3])};
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t bf[4];
        ldb_kn(bf, sO, kk * 16, np * 16);
        mma(dv[2 * np], ap, bf[0], bf[1]);
        mma(dv[2 * np + 1], ap, bf[2], bf[3]);
        ldb_kn(bf, sQ, kk * 16, np * 16);
        mma(dk[2 * np], ad, bf[0], bf[1]);
        mma(dk[2 * np + 1], ad, bf[2], bf[3]);
      }
    }
    // dS -> smem as [q][key] (bf16): the dbias tile and the A operand of dQ
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      const int qc = nt * 8 + (l & 3) * 2;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int q = qc + (k & 1), key = kr + (k >> 1) * 8;
        *reinterpret_cast<bf16*>(sm + (sS - sK) + swz(q, key)) = __float2bfloat16(dp[nt][k]);
        if constexpr (sizeof(DT) == 4) dbias[(bh * N + i * 64 + q) * N + kt * 64 + key] = dp[nt][k];   // (one key per lane: the warp coalesces)
      }
    }
    __syncthreads();
    // dQ partial for queries w * 16 .. +15 of this block: dS [16 q x 64 keys] K [64 keys x 64 dims]
    {
      float dq[8][4];
#pragma unroll
      for (int t = 0; t < 8; t++) dq[t][0] = dq[t][1] = dq[t][2] = dq[t][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        uint32_t a[4];
        lda(a, sS, w * 16, kk * 16);
#pragma unroll
        for (int np = 0; np < 4; np++) {
          uint32_t bf[4];
          ldb_kn(bf, sK, kk * 16, np * 16);
          mma(dq[2 * np], a, bf[0], bf[1]);
          mma(dq[2 * np + 1], a, bf[2], bf[3]);
        }
      }
#pragma unroll
      for (int r = 0; r < 2; r++) {
        const size_t row = rb + i * 64 + w * 16 + (l >> 2) + r * 8;
        float* dst = dqp + ((size_t)kt * M + row) * D + h * 64 + (l & 3) * 2;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) *reinterpret_cast<float2*>(dst + nt * 8) = make_float2(dq[nt][2 * r] * scale, dq[nt][2 * r + 1] * scale);
      }
    }
    // dbias tile store (coalesced 16-B chunks); the fp32 form was written from the registers above
    if constexpr (sizeof(DT) == 2) {
#pragma unroll
      for (int c = 0; c < 4; c++) {
        const int id = threadIdx.x + 128 * c, r = id >> 3, ch = id & 7;
        *reinterpret_cast<uint4*>(dbias + (bh * N + i * 64 + r) * N + kt * 64 + ch * 8) = *reinterpret_cast<const uint4*>(sm + (sS - sK) + swz(r, ch * 8));
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const size_t row = rb + kt * 64 + kr + r * 8;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      const int col = h * 64 + nt * 8 + (l & 3) * 2;
      *reinterpret_cast<float2*>(dkf + ((size_t)qs * M + row) * D + col) = make_float2(dk[nt][2 * r] * scale, dk[nt][2 * r + 1] * scale);
      *reinterpret_cast<float2*>(dvf + ((size_t)qs * M + row) * D + col) = make_float2(dv[nt][2 * r], dv[nt][2 * r + 1]);
    }
  }
}

