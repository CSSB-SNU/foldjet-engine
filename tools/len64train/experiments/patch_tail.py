import sys
p = sys.argv[1]; s = open(p).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:70], s.count(old))
    s = s.replace(old, new)

rep("#ifndef T64_KVSKIP\n", "#ifndef T64_KVTAIL\n#define T64_KVTAIL 1      // S % 128 == 64: the 64-key tail key tile as 4-row tasks (both warpgroups, 2 rows each, the same 64 keys) in a second launch, instead of a half-empty 128-key tile\n#endif\n#ifndef T64_KVSKIP\n")
rep("constexpr int SMEM = 1024 + NS * STG + KR * 2 * KT * 2 + 256;\nstatic_assert(SMEM <= 232448, \"smem\");\n",
    "constexpr int SMEM = 1024 + NS * STG + KR * 2 * KT * 2 + 256;\nstatic_assert(SMEM <= 232448, \"smem\");\n"
    "constexpr int KRT = 4, NST = 3;                           // the tail launch: 4 pair rows a task, a ring of 3 stages\n"
    "constexpr int STGT = BTQ * 2 + KRT * (2 * QT * 2 + 2 * BQ * 4);\n"
    "constexpr int SMEMT = 1024 + NST * STGT + KRT * 2 * KT * 2 + 256;\nstatic_assert(SMEMT <= 232448, \"smem (tail)\");\n")
rep("__global__ void __launch_bounds__(kv::THREADS, 1) triattn_bwd_kv_sm90(\n    int N, int H, int S, int ntasks, float scl, float scale,",
    "template <bool TL>   // TL: the tail launch (S % 128 == 64): tasks = (b, h, 4 pair rows) of the last 64 keys, warpgroup w taking the rows 2 w, 2 w + 1\n__global__ void __launch_bounds__(kv::THREADS, 1) triattn_bwd_kv_sm90(\n    int N, int H, int S, int ntasks, int ktiles, float scl, float scale,")
rep("  using namespace kv;\n  const int KTILES = (S + BK - 1) / BK, QS = S / BQ, NG = (N + KR - 1) / KR;\n",
    "  using namespace kv;\n  constexpr int KRA = TL ? KRT : KR;          // pair rows resident in a task\n  constexpr int NS = TL ? NST : kv::NS, STG = TL ? STGT : kv::STG;\n"
    "  const int KTILES = ktiles, QS = S / BQ, NG = (N + KRA - 1) / KRA;\n")
rep("sKV = sS + NS * STG, bar0 = sKV + KR * 2 * KT * 2;", "sKV = sS + NS * STG, bar0 = sKV + KRA * 2 * KT * 2;")
rep("""    kt = t % KTILES; int r = t / KTILES; h = r % H; r /= H; g = r % NG; b = r / NG;
  };""","""    if (TL) { kt = (S + BK - 1) / BK - 1; h = t % H; int r = t / H; g = r % NG; b = r / NG; return; }
    kt = t % KTILES; int r = t / KTILES; h = r % H; r /= H; g = r % NG; b = r / NG;
  };""")
rep("        expect_tx(kvf, KR * 2 * KT * 2);\n        for (int r = 0; r < KR; ++r) {\n          load_2d(&kmap, sK(r), kvf, h * D, row0(b, g * KR + r) + kt * BK);\n          load_2d(&vmap, sV(r), kvf, h * D, row0(b, g * KR + r) + kt * BK);",
    "        expect_tx(kvf, KRA * 2 * KT * 2);\n        for (int r = 0; r < KRA; ++r) {\n          load_2d(&kmap, sK(r), kvf, h * D, row0(b, g * KRA + r) + kt * BK);\n          load_2d(&vmap, sV(r), kvf, h * D, row0(b, g * KRA + r) + kt * BK);")
rep("          expect_tx(sf(st), STG);\n          for (int hh = 0; hh < 2; ++hh) load_2d(&bmap,",
    "          expect_tx(sf(st), TL ? STG - BTQ : STG);   // (tail: only the first key half of the bias tile: both warpgroups read it)\n          for (int hh = 0; hh < (TL ? 1 : 2); ++hh) load_2d(&bmap,")
rep("          for (int r = 0; r < KR; ++r) {\n            const int n = min(g * KR + r, N - 1), rw = row0(b, n) + s * BQ;",
    "          for (int r = 0; r < KRA; ++r) {\n            const int n = min(g * KRA + r, N - 1), rw = row0(b, n) + s * BQ;")
rep("  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;   // ldmatrix: this lane's key row",
    "  const int rb = TL ? 2 * w : 0;                   // the first of this warpgroup's pair-row slots of the stage / K / V tiles\n  const int lrow = (TL ? 0 : 64 * w) + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;   // ldmatrix: this lane's key row")
rep("    const uint32_t bt = sBias(st) + w * BQ * 128;        // this warpgroup's key half of the bias tile",
    "    const uint32_t bt = sBias(st) + (TL ? 0 : w) * BQ * 128;        // this warpgroup's key half of the bias tile (tail: both the first)")
rep("    const uint32_t qo = sQr(st, r) - sQr(0, 0);", "    const uint32_t qo = sQr(st, rb + r) - sQr(0, 0);")
rep("    const uint32_t mo = sQr(mst, r) - sQr(0, 0);", "    const uint32_t mo = sQr(mst, rb + r) - sQr(0, 0);")
rep("    const uint32_t lb = sLr(st, r);", "    const uint32_t lb = sLr(st, rb + r);")
rep("        ldsm_x4(sK(r) + off, ka[r][ks]);\n        ldsm_x4(sV(r) + off, va[r][ks]);", "        ldsm_x4(sK(rb + r) + off, ka[r][ks]);\n        ldsm_x4(sV(rb + r) + off, va[r][ks]);")
rep("    if (T64_KVSKIP && kt * BK + 64 * w >= S) {", "    if (!TL && T64_KVSKIP && kt * BK + 64 * w >= S) {")
rep("    const int ndead = (!T64_KVSKIP && kt * BK + 64 * w >= S) ? (1 << 30) : 0;", "    const int ndead = (!TL && !T64_KVSKIP && kt * BK + 64 * w >= S) ? (1 << 30) : 0;")
rep("      const int n = g * KR + r + ndead;", "      const int n = g * KRA + rb + r + ndead;")
rep("      const long rbase = (long)row0(b, n) + kt * BK + 64 * w + 16 * wi + g8;", "      const long rbase = (long)row0(b, n) + kt * BK + (TL ? 0 : 64 * w) + 16 * wi + g8;")
# host
rep("""  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_kv_sm90, cudaFuncAttributeMaxDynamicSharedMemorySize, kv::SMEM)); attr = true; }
  const long ntasks = B * H * ((N + kv::KR - 1) / kv::KR) * ((S + kv::BK - 1) / kv::BK);
  const int grid = (int)std::min<long>(ntasks, num_sms(q.device().index()));
  triattn_bwd_kv_sm90<<<grid, kv::THREADS, kv::SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (int)N, (int)H, (int)S, (int)ntasks, (float)(scale * 1.4426950408889634), (float)scale, qm, dm, km, vm, bm,
      lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dk), bf16p(dv), (long)dk.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
""","""  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_kv_sm90<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kv::SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(triattn_bwd_kv_sm90<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kv::SMEMT));
    attr = true;
  }
  // S % 128 == 64: the last key tile (64 keys) is a launch of its own, 4 pair rows a task (the dead half of a 128-key tile is not computed)
  const bool tail = T64_KVTAIL && !T64_KVSKIP && (S % kv::BK) == 64;
  const long ktiles = tail ? S / kv::BK : (S + kv::BK - 1) / kv::BK;
  const long ntasks = B * H * ((N + kv::KR - 1) / kv::KR) * ktiles;
  const int sms = num_sms(q.device().index());
  const float scl = (float)(scale * 1.4426950408889634);
  if (ntasks > 0)
    triattn_bwd_kv_sm90<false><<<(int)std::min<long>(ntasks, sms), kv::THREADS, kv::SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (int)N, (int)H, (int)S, (int)ntasks, (int)ktiles, scl, (float)scale, qm, dm, km, vm, bm,
        lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dk), bf16p(dv), (long)dk.stride(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (tail) {
    const long nt = B * H * ((N + kv::KRT - 1) / kv::KRT);
    triattn_bwd_kv_sm90<true><<<(int)std::min<long>(nt, sms), kv::THREADS, kv::SMEMT, at::cuda::getCurrentCUDAStream()>>>(
        (int)N, (int)H, (int)S, (int)nt, (int)ktiles, scl, (float)scale, qm, dm, km, vm, bm,
        lse.data_ptr<float>(), delta.data_ptr<float>(), bf16p(dk), bf16p(dv), (long)dk.stride(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
""")
open(p, "w").write(s); print("ok")
