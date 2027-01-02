// attn_dqb.cu -- the backward's dQ pass WITH dbias (K2'), bf16 operands, fp32 accumulation.
//
// The CTA's G = 3 consumer warpgroups are G SAMPLES of the same 64 queries and head against the one bias tile. Per key block, warpgroup w
// (sample a0 + w):  S = q K^T + bias - LSE (log2), P = 2^S, dP = dO V^T, dS = P (dP - D), dQ += dS K / sqrt(head width), and dS (fp32) goes
// into dbias = the sum over the A samples of dS. A CTA walks its ngi sample groups one after the other.
//
// dbias: the CTA owns the rows [64 queries, L keys] of its head in its chunk buffer, so nothing needs an atomic. A key block's 64 x 64 partial
// sum is loaded into shared memory (nothing to load in the first group), the three warpgroups add their dS to it in place, one after the
// other, and it is stored back: plain L2 traffic in 128-byte rows. (TMA reduce-adds of the three-sample sums: L2 atomics, the kernel's largest
// cost.) The warpgroups hand the tile on through mbarriers and never meet, so their tensor, ALU and shared-memory phases interleave.
//
// Loads: every warpgroup has its own ring of [K V] slots and a group's q / dO tiles travel through it as one more slot, so the pipeline never
// drains between groups.
#include "tmn_kernels.cuh"
#include "attn_qkb.cuh"
using namespace tmn; using namespace tmn::sm90;

#ifndef BWD_BF16
#define BWD_BF16 0               // 1: dQ is written as bf16 (the caller passes a bf16 tensor)
#endif
#ifndef STK
#define STK 3                    // [K V] slots per warpgroup
#endif
#ifndef STB
#define STB 3                    // bias tiles
#endif
#ifndef NX
#define NX 3                     // dbias tiles
#endif
#ifndef DHP
#define DHP 48                   // head width: 32, 48 or 64
#endif
#ifndef ROW_WIDTH
#define ROW_WIDTH 768            // attention channels: heads x head width
#endif
#ifndef QWID
#define QWID DHP
#endif
constexpr int G = 3, BN = 64, QB = 64, DH = DHP, QW = QWID, DM = ROW_WIDTH;
#ifndef PDLT
#define PDLT 0                   // 1: each CTA lets the next grid (attn_dkv -DPDLW=1, a programmatic dependent launch) launch at its start: dK / dV
#endif                           // CTAs fill the SMs this pass leaves idle in its last wave (cf 9c4de55c #1217 idea, scheduling only)
#ifndef RSPLIT
#define RSPLIT 1                 // setmaxnreg split: the producer is a whole warpgroup that gives its registers to the consumers (0: three
#endif                           // producer warps, every thread keeps the launch allocation: C7512 + spills in the backward kernels)
#ifndef PRODREG
#define PRODREG 32               // RSPLIT: registers of the producer warpgroup after setmaxnreg.dec (a TMA issuer needs few)
#endif
constexpr int PTHR = RSPLIT ? 128 : 96;   // producer threads (setmaxnreg is per warpgroup): warp 0 loads, warp 1 stores dbias, warp 2 loads it
constexpr int LAUNCH_REGS = (65536 / (128 * G + PTHR)) / 8 * 8;   // what ptxas reports as Used for this launch bound (one CTA per SM)
constexpr int CONS_RAW = ((128 * G + PTHR) * LAUNCH_REGS - PTHR * PRODREG) / (128 * G) / 8 * 8;
constexpr int CONS_REGS = CONS_RAW > 232 ? 232 : CONS_RAW;
static_assert(DH == 32 || DH == 48 || DH == 64, "head width 32 / 48 / 64");
constexpr float LOG2E = 1.4426950408889634f;
constexpr float RSQD = DH == 32 ? 0.17677669529663687f : DH == 48 ? 0.14433756729740643f : 0.125f;   // 1 / sqrt(DH)

TMN_DEVI uint64_t dsw(uint32_t addr) { return smem_desc(addr, 16, 1024, 1); }          // K-major, 128-B swizzle
TMN_DEVI uint64_t dmn(uint32_t base, int ks) { return smem_desc(base + ks * 2048, 16, 1024, 1); }   // MN-major, k-step = 16 rows
TMN_DEVI uint32_t sw128(int row, int byte) { return row * 128 + ((((byte >> 4) ^ (row & 7))) << 4) + (byte & 15); }
TMN_DEVI float ex2(float a) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }

TMN_DEVI void mma_s_rs(float* d, const uint32_t (&a)[4], uint64_t b, int accumulate) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(accumulate));
}
TMN_DEVI void mma_o(float (&d)[DH / 2], const uint32_t (&a)[4], uint64_t b) {
#if DHP == 48
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 1; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#elif DHP == 32
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 1; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#else
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 1; }"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#endif
}
TMN_DEVI float2 bf2f(uint32_t u) { return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)); }
TMN_DEVI bool mbar_test(uint64_t* bar, uint32_t phase) {              // non-blocking
  uint32_t ok;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(phase) : "memory");
  return ok != 0;
}
TMN_DEVI void tma_load_2d_el(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  constexpr uint64_t policy = 0x14F0000000000000ull;  // L2::evict_last: keep bias and dbias partial sums resident in L2
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(policy) : "memory");
}
TMN_DEVI void bulk_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
TMN_DEVI void bulk_store_2d_el(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  constexpr uint64_t policy = 0x14F0000000000000ull;  // L2::evict_last: dbias partial sum is reloaded by the next group
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3}], [%1], %4;"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "l"(policy) : "memory");
}
TMN_DEVI void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
TMN_DEVI void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
TMN_DEVI void bulk_wait_all_() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
template <int N> TMN_DEVI void bulk_wait_group_() { asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory"); }

// smem: per warpgroup a ring of STK slots [K | V] or, at the head of a group, [q | dO] (8 KB tiles, 64 rows x 128 B); STB bias tiles; NX fp32
// dbias tiles [2 halves of 32 keys][64 rows x 128 B, 128-B swizzle]; per bias tile the three samples' mask words; the barriers.
constexpr int TILE = 64 * 128, SLOT = 2 * TILE, SX = 2 * TILE;
constexpr int MKB = BN * 4;                                          // one sample's additive key mask of a key block, fp32
constexpr int OFF_B = G * STK * SLOT, OFF_X = OFF_B + STB * TILE, OFF_M = OFF_X + NX * SX, OFF_BAR = OFF_M + STB * G * MKB;
constexpr int NBAR = 2 * G * STK + 2 * STB + (G + 2) * NX;

template <bool HASM, bool PAD_A>
__global__ void __launch_bounds__(128 * G + PTHR, 1)
attn_dqb_kernel(const __grid_constant__ CUtensorMap mq, const __grid_constant__ CUtensorMap mk,
                const __grid_constant__ CUtensorMap mv, const __grid_constant__ CUtensorMap mdo,
                const __grid_constant__ CUtensorMap mbias, const float* __restrict__ KM, const float* __restrict__ LSE,
                const float* __restrict__ DD, float* __restrict__ DQ, const __grid_constant__ CUtensorMap mdb,
                int A, int L, int H, int mt, int ngi QKB_PARAM) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + OFF_BAR);   // [warpgroup][slot]
  uint64_t* empty = full + G * STK;                             // [warpgroup][slot]
  uint64_t* bfull = empty + G * STK;                            // bias tiles
  uint64_t* bempty = bfull + STB;
  // dbias tile t: xbar[0] partial sum loaded -> warpgroup 0 adds -> xbar[1] -> warpgroup 1 -> xbar[2] -> warpgroup 2 -> xbar[3] ->
  // the storer's bulk store has landed -> xbar[4] -> the dbias loader
  uint64_t* xbar = bempty + STB;

  const int tid = threadIdx.x;
  // role split, warp-uniform by construction (shfl): ptxas budgets the registers of each side by its setmaxnreg value only if the
  // producer branch ends the path (dec .. return) and the consumer path starts at the inc
  const bool is_prod = __shfl_sync(0xffffffffu, tid >> 7, 0) >= G;
  int bid = blockIdx.x;
  const int m_tile = bid % mt; bid /= mt;
  const int head = bid % H, chunk = bid / H;           // chunk: this CTA's partial dbias buffer; it walks its ngi groups in order
  const int m0 = m_tile * QB, qcol = head * DH;
  const int dbrow0 = (chunk * H + head) * L + m0;       // row of this tile in the [C H L, L] chunk buffers
  const int wg = tid >> 7;
  const int nblocks = L / BN, per = nblocks + 1, total = ngi * per;
  const int nx = nblocks < NX ? nblocks : NX;           // dbias tiles in use: a tile is free once its store has landed, so a block's partial
                                                        // sum of the previous group (nblocks >= nx tiles ago) is in memory when it is loaded

  if (tid == 0) {
    for (int s = 0; s < G * STK; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }
    for (int s = 0; s < STB; ++s) { mbar_init(&bfull[s], 1); mbar_init(&bempty[s], 4 * G); }
    for (int t = 0; t < (G + 2) * NX; ++t) mbar_init(&xbar[t], t < NX || t >= (G + 1) * NX ? 1 : 4);
    fence_barrier_init();
  }
  __syncthreads();
  if (PDLT) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  if (is_prod) {
    if (RSPLIT) setmaxnreg_dec<PRODREG>();
    const int ptid = tid - 128 * G;
    if (ptid == 0) {                                         // K/V/q/dO loader: non-blocking poll across the G warpgroup rings
      tma_prefetch_desc(&mq); tma_prefetch_desc(&mk); tma_prefetch_desc(&mv); tma_prefetch_desc(&mdo);
      int nit[G] = {0, 0, 0};
      for (int left = G * total; left > 0;) {
        for (int w = 0; w < G; ++w) {
          const int it = nit[w], s = w * STK + it % STK;
          if (it == total || !mbar_test(&empty[s], ((it / STK) & 1) ^ 1)) continue;
          const int gi = it / per, e = it - gi * per, a = (chunk * ngi + gi) * G + w;
          if constexpr (PAD_A) {
            if (a >= A) {
              mbar_arrive(&full[s]);
              nit[w] = it + 1; --left;
              continue;
            }
          }
          uint8_t* slot = sm + s * SLOT;
          mbar_arrive_expect_tx(&full[s], 2 * BN * QW * 2);
          if (e == 0) {
            tma_load_2d(slot, &mq, &full[s], qcol, a * L + m0);
            tma_load_2d(slot + TILE, &mdo, &full[s], qcol, a * L + m0);
          } else {
            const int row = a * L + (e - 1) * BN;
            tma_load_2d(slot, &mk, &full[s], qcol, row);
            tma_load_2d(slot + TILE, &mv, &full[s], qcol, row);
          }
          nit[w] = it + 1; --left;
        }
      }
    } else if (ptid == (RSPLIT ? 96 : 1)) {                  // dedicated bias + key-mask loader (warp 3 when RSPLIT=1)
      tma_prefetch_desc(&mbias);
      const int btotal = ngi * nblocks;
      for (int nb = 0; nb < btotal; ++nb) {
        const int s = nb % STB;
        mbar_wait(&bempty[s], ((nb / STB) & 1) ^ 1);
        const int gbase = (chunk * ngi + nb / nblocks) * G;
        int km_bytes = HASM ? G * MKB : 0;
        if constexpr (HASM && PAD_A) {
          km_bytes = 0;
          for (int w = 0; w < G; ++w)
            if (gbase + w < A) km_bytes += MKB;
        }
        mbar_arrive_expect_tx(&bfull[s], TILE + km_bytes);
        tma_load_2d_el(sm + OFF_B + s * TILE, &mbias, &bfull[s], (nb % nblocks) * BN, head * L + m0);
        if constexpr (HASM) {                                // and the live samples' mask words of the key block
          for (int w = 0; w < G; ++w)
            if (!PAD_A || gbase + w < A)
              bulk_load(sm + OFF_M + (s * G + w) * MKB, KM + (size_t)(gbase + w) * L + (nb % nblocks) * BN, MKB, &bfull[s]);
        }
      }
    } else if (ptid == 32) {                                 // the storer: the summed dbias tiles -> the chunk buffer
      tma_prefetch_desc(&mdb);
      const int last_group_start = (ngi - 1) * nblocks;
      for (int bc = 0; bc < ngi * nblocks; ++bc) {
        const int t = bc % nx, n = bc % nblocks;
        mbar_wait(&xbar[G * NX + t], (bc / nx) & 1);
        for (int half = 0; half < 2; ++half) {
          const uint32_t src = smem_u32(sm + OFF_X + t * SX + half * TILE);
          if (bc < last_group_start) bulk_store_2d_el(&mdb, src, n * BN + 32 * half, dbrow0);
          else bulk_store_2d(&mdb, src, n * BN + 32 * half, dbrow0);
        }
        bulk_commit();
        tma_store_wait_read<0>();                            // SMEM slot t is safe for the dbias loader to refill
        if (bc + nx < ngi * nblocks) {                       // ensure tile (bc - (nblocks - nx)) has landed in L2/global before reload
          if (nblocks >= nx + 2) bulk_wait_group_<2>();
          else if (nblocks == nx + 1) bulk_wait_group_<1>();
          else bulk_wait_all_();
        }
        mbar_arrive(&xbar[(G + 1) * NX + t]);
      }
      bulk_wait_all_();
    } else if (ptid == 64) {                                 // the dbias loader: the partial sum of the previous groups
      for (int bc = 0; bc < ngi * nblocks; ++bc) {
        const int t = bc % nx, n = bc % nblocks;
        mbar_wait(&xbar[(G + 1) * NX + t], ((bc / nx) & 1) ^ 1);
        if (bc < nblocks) { mbar_arrive(&xbar[t]); continue; }   // the first group starts the sum
        mbar_arrive_expect_tx(&xbar[t], SX);
        for (int half = 0; half < 2; ++half)
          tma_load_2d_el(sm + OFF_X + t * SX + half * TILE, &mdb, &xbar[t], n * BN + 32 * half, dbrow0);
      }
    }
    __syncwarp();
    return;
  }

  if (RSPLIT) setmaxnreg_inc<CONS_REGS>();

  const int lane = tid & 31, warp = (tid >> 5) & 3;
  // accumulator row r (0..7) of a warp holds the query row 2 r, or 2 r - 7 from r = 4 on: a thread's four neighbours in an instruction then
  // reach eight different 16-byte banks of a 128-B-swizzled dbias tile, whose loads and stores are free of bank conflicts
  auto qrow = [](int r) { return ((r & 3) << 1) | (r >> 2); };
  const int r0 = warp * 16 + qrow(lane >> 2), cb = 2 * (lane & 3), rl = qrow(lane & 7);
  const uint32_t sbase = smem_u32(sm), sring = sbase + wg * STK * SLOT;
  const uint64_t dK0 = dsw(sring), dM0 = dmn(sring, 0);
  auto release = [&](int it_, uint32_t dep) {                       // this warp has left slot it_ of its warpgroup's ring
    __syncwarp();
    if (lane == 0 && it_ + STK < total) {
      mbar_arrive_dep(&empty[wg * STK + it_ % STK], zero_dep(dep));
    }
  };
  int it = 0, bc = 0, xt = 0, xph = 0;                              // slots, blocks; the dbias ring's tile and phase
  for (int gi = 0; gi < ngi; ++gi) {
  const int a = (chunk * ngi + gi) * G + wg;
  if constexpr (PAD_A) {
    if (a >= A) {                                                   // padded sample slot (A % 3 != 0): keep rings & xbar in lockstep
      {
        const int s = it % STK;
        mbar_wait(&full[wg * STK + s], (it / STK) & 1);
        release(it, 0u);
        ++it;
      }
      for (int n = 0; n < nblocks; ++n, ++it, ++bc) {
        const int sb = bc % STB;
        mbar_wait(&bfull[sb], (bc / STB) & 1);
        __syncwarp();
        if (lane == 0 && bc + STB < ngi * nblocks) mbar_arrive(&bempty[sb]);
        const int s = it % STK;
        mbar_wait(&full[wg * STK + s], (it / STK) & 1);
        release(it, 0u);
        const int t = xt;
        int nph = xph;
        if (++xt == nx) { xt = 0; nph = xph ^ 1; }
        mbar_wait(&xbar[wg * NX + t], xph);
        xph = nph;
        __syncwarp();
        if (lane == 0) mbar_arrive(&xbar[(wg + 1) * NX + t]);
      }
      continue;
    }
  }
  float acc[DH / 2];
#pragma unroll
  for (int i = 0; i < DH / 2; ++i) acc[i] = 0.f;
#if QKB
  QkbRows<DH> qx;
  static_assert(DH <= 48, "64-wide heads: no registers left for the epilogue (4 to 8 bytes spill), the caller keeps qknorm_bwd for dQ");
  if (DH == 48) qkb_load_x<DH, DM>(qx, 0, (size_t)a * L + m0, head, warp, lane, qrow(lane >> 2), qkb);   // (32-wide heads: held through the loop they spill 20 bytes)
#endif
  float lse[2], dd[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t ri = ((size_t)a * H + head) * L + m0 + r0 + 8 * h;
    lse[h] = LSE[ri]; dd[h] = DD[ri];
  }
  float mk[16];
  uint32_t bm[2][2][4];
  auto fetch_mask = [&](int b) {                                    // block b's mask words -> registers
    const uint32_t mp = sbase + OFF_M + (b % STB * G + wg) * MKB + cb * 4;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 t = lds64f(mp + j * 32);
      mk[2 * j] = t.x; mk[2 * j + 1] = t.y;
    }
  };
  auto fetch_bias = [&](int b) {                                    // block b's bias fragments -> registers
    const int sb = b % STB;
    mbar_wait(&bfull[sb], (b / STB) & 1);
    const uint32_t sbn = sbase + OFF_B + sb * TILE;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int half = 0; half < 2; ++half)
        ldsm_x4(bm[h][half], sbn + sw128(16 * warp + 8 * h + rl, 8 * (4 * half + (lane >> 3)) * 2));
  };
  auto release_bias = [&](int b) {
    uint32_t dep = bm[0][0][0] ^ bm[0][1][0] ^ bm[1][0][0] ^ bm[1][1][0];
    if (HASM)
#pragma unroll
      for (int j = 0; j < 8; ++j) dep ^= __float_as_uint(mk[2 * j]);
    fence_proxy_async();                                            // generic reads of the tile before its release
    __syncwarp();
    if (lane == 0 && b + STB < ngi * nblocks) mbar_arrive_dep(&bempty[b % STB], zero_dep(dep));
  };
  uint32_t qr[DH / 16][4], dor[DH / 16][4];
  {                                                                 // the head slot: this sample's q and dO tiles -> registers
    const int s = it % STK;
    mbar_wait(&full[wg * STK + s], (it / STK) & 1);
    uint32_t dep = 0;
#pragma unroll
    for (int ks = 0; ks < DH / 16; ++ks) {
      const int rr = warp * 16 + 8 * ((lane >> 3) & 1) + rl, bb = (16 * ks + 8 * (lane >> 4)) * 2;
      ldsm_x4(qr[ks], sring + s * SLOT + sw128(rr, bb));
      ldsm_x4(dor[ks], sring + s * SLOT + TILE + sw128(rr, bb));
      dep ^= qr[ks][0] ^ qr[ks][1] ^ qr[ks][2] ^ qr[ks][3] ^ dor[ks][0] ^ dor[ks][1] ^ dor[ks][2] ^ dor[ks][3];
    }
    fence_proxy_async();                                            // the q / dO read is generic: order before the release
    release(it, dep);
    ++it;
  }
  fetch_bias(bc);

  float sc[32], dp[32];
  uint32_t pa[BN / 16][4];
  for (int n = 0; n < nblocks; ++n, ++it, ++bc) {
    const int s = it % STK;
    if (HASM) fetch_mask(bc);
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 b = bf2f(bm[h][j >> 2][j & 3]);
        float m0v = -lse[h], m1v = -lse[h];
        if (HASM) { m0v += mk[2 * j]; m1v += mk[2 * j + 1]; }
        sc[4 * j + 2 * h] = b.x + m0v;
        sc[4 * j + 2 * h + 1] = b.y + m1v;
      }
    release_bias(bc);
    mbar_wait(&full[wg * STK + s], (it / STK) & 1);
    def_acc(dp, n);
    wgmma_fence();
#pragma unroll
    for (int ks = 0; ks < DH / 16; ++ks) mma_s_rs(sc, qr[ks], dK0 + ((s * SLOT + ks * 32) >> 4), 1);
    wgmma_commit();
#pragma unroll
    for (int ks = 0; ks < DH / 16; ++ks) mma_s_rs(dp, dor[ks], dK0 + ((s * SLOT + TILE + ks * 32) >> 4), ks != 0);
    wgmma_commit();
    wgmma_wait<1>();                                                // the exponentials run while the dO V^T product is in flight
#pragma unroll
    for (int i = 0; i < 32; ++i) { fence_reg(sc[i]); sc[i] = ex2(sc[i]); }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < 32; ++i) { fence_reg(sc[i]); fence_reg(dp[i]); }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float s0 = sc[4 * j + 2 * h] * (dp[4 * j + 2 * h] - dd[h]), s1 = sc[4 * j + 2 * h + 1] * (dp[4 * j + 2 * h + 1] - dd[h]);
        sc[4 * j + 2 * h] = s0; sc[4 * j + 2 * h + 1] = s1;         // sc now holds dS (fp32)
        pa[j >> 1][2 * (j & 1) + h] = pack_bf16(s0, s1);
      }
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < DH / 2; ++i) fence_reg(acc[i]);
#pragma unroll
    for (int ks = 0; ks < BN / 16; ++ks) mma_o(acc, pa[ks], dM0 + ((s * SLOT + ks * 2048) >> 4));
    wgmma_commit();
    if (n + 1 < nblocks) fetch_bias(bc + 1);                       // loads while the dbias step runs
    {                                                               // dbias += dS, while dQ's product is in flight
      const int t = xt;
      const uint32_t xb = sbase + OFF_X + t * SX;
      uint32_t xa[4];
      int nph = xph;
#pragma unroll
      for (int j = 0; j < 4; ++j) xa[j] = xb + sw128(r0, (j * 8 + cb) * 4);
      if (++xt == nx) { xt = 0; nph = xph ^ 1; }
      mbar_wait(&xbar[wg * NX + t], xph);
      xph = nph;
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t p = xa[j & 3] + (j >> 2) * TILE + h * 1024;
          float x = sc[4 * j + 2 * h], y = sc[4 * j + 2 * h + 1];
          if (wg > 0 || gi > 0) { const float2 f = lds64f(p); x += f.x; y += f.y; }
          sts64f(p, x, y);
        }
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(&xbar[(wg + 1) * NX + t]);
    }
    wgmma_wait<0>();
    release(it, 0u);
  }
#pragma unroll
  for (int i = 0; i < DH / 2; ++i) fence_reg(acc[i]);
#if QKB
  if (DH != 48) qkb_load_x<DH, DM>(qx, 0, (size_t)a * L + m0, head, warp, lane, qrow(lane >> 2), qkb);
  qkb_load_rr<DH, DM>(qx.rr, 0, (size_t)a * L + m0, head, warp, qrow(lane >> 2), qkb);   // (held through the loop they spill 4 bytes)
  qkb_store<DH, DM>(acc, qx, RSQD, 0, (size_t)a * L + m0, head, warp, lane, qrow(lane >> 2), qkb);   // dQ -> the QK-norm backward -> dqkvg
#else
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float* orow = DQ + ((size_t)a * L + m0 + r0 + 8 * h) * DM + qcol;
#pragma unroll
    for (int j = 0; j < DH / 8; ++j) {
      if constexpr (BWD_BF16) {
        auto* brow = reinterpret_cast<__nv_bfloat16*>(DQ) + ((size_t)a * L + m0 + r0 + 8 * h) * DM + qcol;
        *reinterpret_cast<__nv_bfloat162*>(brow + j * 8 + cb) =
            __floats2bfloat162_rn(acc[4 * j + 2 * h] * RSQD, acc[4 * j + 2 * h + 1] * RSQD);
      } else {
        *reinterpret_cast<float2*>(orow + j * 8 + cb) = make_float2(acc[4 * j + 2 * h] * RSQD, acc[4 * j + 2 * h + 1] * RSQD);
      }
    }
  }
#endif
  }  // groups
  __syncwarp();
}

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "attn_qkb_host.cuh"

namespace {
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiled encoder() {
  static EncodeTiled fn = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) == cudaSuccess && p, "no TMA");
    return reinterpret_cast<EncodeTiled>(p);
  }();
  return fn;
}
CUtensorMap tile_map(void* ptr, uint64_t rows, uint64_t cols, uint64_t stride, uint32_t bi, uint32_t bo) {
  CUtensorMap map{};
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {stride * 2};
  const cuuint32_t box[2] = {bi, bo}, elem[2] = {1, 1};
  TORCH_CHECK(encoder()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, elem,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "encode failed");
  return map;
}
}  // namespace

// as attn_dq.cu, plus DB fp32 [C, H, L, L]: C partial sums of dbias in natural units, natural layout. Every element is WRITTEN (the caller
// need not zero it); dbias is their sum. Each CTA walks A / 3 / C sample groups in order, so every partial sum is bitwise repeatable
void attn_dqb(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor dO, torch::Tensor bias,
              c10::optional<torch::Tensor> kmask, torch::Tensor LSE, torch::Tensor Dd, torch::Tensor DQ, torch::Tensor DB) {
  const int H = bias.size(0), L = bias.size(1);
  const int A = q.size(0) / L;
  for (auto* t : {&q, &k, &v, &dO})   // k / v: any row stride (column views of qkvg)
    TORCH_CHECK(((t == &k || t == &v) ? t->stride(1) == 1 : t->is_contiguous()) && t->scalar_type() == torch::kBFloat16 && t->size(1) == DM && t->size(0) == A * L, "qkv layout");
  TORCH_CHECK(bias.is_contiguous() && bias.scalar_type() == torch::kBFloat16 && bias.size(2) == L && H * DH == DM, "bias layout");
  TORCH_CHECK(QKB || DQ.is_contiguous() && DQ.scalar_type() == (BWD_BF16 ? torch::kBFloat16 : torch::kFloat32), "dq layout");
  TORCH_CHECK(DB.is_contiguous() && DB.scalar_type() == torch::kFloat32, "dbias layout");
  TORCH_CHECK(L % QB == 0 && L % BN == 0 && A >= 1, "shape");
  const int ngroups = (A + G - 1) / G, C = DB.numel() / ((int64_t)H * L * L);
  TORCH_CHECK(C >= 1 && (int64_t)C * H * L * L == DB.numel() && ngroups % C == 0, "dbias chunk buffers [C, H, L, L], C | ceil(A / 3)");
  const int ngi = ngroups / C;
  const size_t smem = 1024 + OFF_BAR + NBAR * 8;
  static_assert(1024 + OFF_BAR + NBAR * 8 <= SMEM_LIMIT, "shared memory");
  const bool hasm = kmask.has_value() && kmask->defined();
  const bool pad_a = (A % G) != 0;
  TORCH_CHECK(!hasm || reinterpret_cast<uintptr_t>(kmask->data_ptr()) % 16 == 0, "key mask alignment (bulk copies)");
  auto kern = hasm ? (pad_a ? attn_dqb_kernel<true, true> : attn_dqb_kernel<true, false>)
                   : (pad_a ? attn_dqb_kernel<false, true> : attn_dqb_kernel<false, false>);
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  const int mt = L / QB;
  auto mq = tile_map(q.data_ptr(), (uint64_t)A * L, DM, DM, QW, QB);
  auto mk = tile_map(k.data_ptr(), (uint64_t)A * L, DM, k.stride(0), QW, BN);
  auto mv = tile_map(v.data_ptr(), (uint64_t)A * L, DM, v.stride(0), QW, BN);
  auto mdo = tile_map(dO.data_ptr(), (uint64_t)A * L, DM, DM, QW, QB);
  auto mb = tile_map(bias.data_ptr(), (uint64_t)H * L, L, L, BN, QB);
  CUtensorMap mdb{};                                                // DB [C H L, L] fp32, boxes of 64 rows x 32 keys
  {
    const cuuint64_t dims[2] = {(cuuint64_t)L, (cuuint64_t)C * H * L}, strides[1] = {(cuuint64_t)L * 4};
    const cuuint32_t box[2] = {32, QB}, elem[2] = {1, 1};
    TORCH_CHECK(encoder()(&mdb, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, DB.data_ptr(), dims, strides, box, elem,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "encode failed");
  }
  kern<<<C * H * mt, 128 * G + PTHR, smem, at::cuda::getCurrentCUDAStream()>>>(
      mq, mk, mv, mdo, mb, hasm ? kmask->data_ptr<float>() : nullptr, LSE.data_ptr<float>(), Dd.data_ptr<float>(),
      static_cast<float*>(DQ.data_ptr()), mdb, A, L, H, mt, ngi QKB_ARG);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("attn_dqb", &attn_dqb); QKB_DEF(m); }
