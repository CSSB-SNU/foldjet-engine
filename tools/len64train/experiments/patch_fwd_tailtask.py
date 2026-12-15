import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:60], s.count(old))
    s = s.replace(old, new)

rep("#define TA_NKV (TA_FB ? 3 : 4)   // forward: K | V ring stages (one per (key tile, row)); 3 with the fp32 bias tiles (shared memory)",
    "#define TA_NKV (TA_FB ? 3 : T64_NKV)   // forward: K | V ring stages (one per (key tile, row)); 3 with the fp32 bias tiles (shared memory)")
rep("#ifndef TA_NKV\n", "#ifndef T64_NKV\n#define T64_NKV 6          // len64: 6 stages: a 4-row tail task keeps 1.5 key tiles in flight (4 reproduces the 2-row ring)\n#endif\n#ifndef T64_TAIL\n#define T64_TAIL 1         // len64: the last 64 queries of an S % 128 == 64 run as 4-row tasks on both warpgroups (0: the half-empty query tile)\n#endif\n#ifndef TA_NKV\n")
rep("    int N, int H, int S, int ntasks, float scl,          // scl = scale * log2(e)\n",
    "    int N, int H, int S, int ntasks, int ntail, float scl,   // ntail: the 64-query tail tasks (64 q x 4 rows) at the end of the task list (S % 128 == 64)\n                                                         // scl = scale * log2(e)\n")
rep("    const __grid_constant__ CUtensorMap bmap,            // sbias [B*H*S][S] bf16, box (64, 128), 128B swizzle\n",
    "    const __grid_constant__ CUtensorMap bmap,            // sbias [B*H*S][S] bf16, box (64, 128), 128B swizzle\n    const __grid_constant__ CUtensorMap qmap64,          // q, box (32, 64): the tail tasks' Q tiles\n    const __grid_constant__ CUtensorMap bmap64,          // sbias, box (64, 64): the tail tasks' bias rows\n")
rep("  const int QTILES = (S + BM - 1) / BM, NK = (S + BN - 1) / BN, NG = (N + R - 1) / R;\n",
    "  const int NK = (S + BN - 1) / BN, NG = (N + R - 1) / R, NG4 = (N + 3) / 4;\n  const int QTILES = ntail > 0 ? S / BM : (S + BM - 1) / BM;\n")
rep("""  auto decode = [&](int t, int& b, int& h, int& qt, int& g) {
    qt = t % QTILES; int r = t / QTILES;""",
"""  auto decode = [&](int t, int& b, int& h, int& qt, int& g, bool& tl) {
    tl = t >= ntasks - ntail;   // the tail tasks are the last ntail ids of the list (one launch, one schedule)
    if (tl) { int tt = t - (ntasks - ntail); h = tt % H; tt /= H; g = tt % NG4; b = tt / NG4; qt = QTILES; return; }   // 4 rows x the last 64 queries
    qt = t % QTILES; int r = t / QTILES;""")
# producer
rep("""        int b, h, qt, g; decode(LISTM ? FIX[1 + t] : t, b, h, qt, g);
        wait(qe, (lt & 1) ^ 1);
        if (SCHED) *slot = t;
        expect_tx(qf, R * QT * 2);
        for (int r = 0; r < R; ++r) load_2d(&qmap, sQ + r * QT * 2, qf, h * D, row0(b, g * R + r) + qt * BM);
""","""        int b, h, qt, g; bool tl; decode(LISTM ? FIX[1 + t] : t, b, h, qt, g, tl);
        wait(qe, (lt & 1) ^ 1);
        if (SCHED) *slot = t;
        expect_tx(qf, R * QT * 2);
        if (!tl) { for (int r = 0; r < R; ++r) load_2d(&qmap, sQ + r * QT * 2, qf, h * D, row0(b, g * R + r) + qt * BM); }
        else   // tile r holds row 2 w2 + r of warpgroup w2 in its queries 64 w2 ..
          for (int r = 0; r < R; ++r)
            for (int w2 = 0; w2 < 2; ++w2) load_2d(&qmap64, sQ + (r * QT + w2 * 64 * D) * 2, qf, h * D, row0(b, 4 * g + 2 * w2 + r) + qt * BM);
""")
rep("""          expect_tx(bfu(bs), BTB);
#if TA_FB""","""          expect_tx(bfu(bs), tl ? BTB / 2 : BTB);
#if TA_FB""")
rep("""          for (int hh = 0; hh < 2; ++hh) load_2d(&bmap, sB + (bs * BT + hh * BM * 64) * 2, bfu(bs), j * BN + hh * 64, (b * H + h) * S + qt * BM);
#endif
          if (++bs == NB) { bs = 0; bph ^= 1; }
          for (int r = 0; r < R; ++r) {
            wait(kve(st), kph ^ 1);
            expect_tx(kvf(st), 2 * KVT * 2);
            const int rw = row0(b, g * R + r) + j * BN;""","""          for (int hh = 0; hh < 2; ++hh) {
            if (tl) load_2d(&bmap64, sB + (bs * BT + hh * BM * 64) * 2, bfu(bs), j * BN + hh * 64, (b * H + h) * S + qt * BM);   // 64 bias rows: both warpgroups read them (bskew)
            else load_2d(&bmap, sB + (bs * BT + hh * BM * 64) * 2, bfu(bs), j * BN + hh * 64, (b * H + h) * S + qt * BM);
          }
#endif
          if (++bs == NB) { bs = 0; bph ^= 1; }
          for (int r = 0; r < (tl ? 4 : R); ++r) {   // a tail task streams 4 rows per key tile
            wait(kve(st), kph ^ 1);
            expect_tx(kvf(st), 2 * KVT * 2);
            const int rw = row0(b, tl ? 4 * g + r : g * R + r) + j * BN;""")
# consumer
rep("  const uint32_t qlane = sQ + lrow * D * 2, blane = sB + lrow * 128;\n",
    "  const uint32_t qlane = sQ + lrow * D * 2, blane = sB + lrow * 128;\n  uint32_t bskew = 0;                              // a tail task: 64 bias rows, read by both warpgroups (warpgroup 1 steps back 64 rows)\n")
rep("    const uint32_t btile = blane + bs * BT * 2;\n", "    const uint32_t btile = blane - bskew + bs * BT * 2;\n")
rep("""    int b, h, qt, g; decode(LISTM ? FIX[1 + t] : t, b, h, qt, g);
    // Q fragments""","""    int b, h, qt, g; bool tl; decode(LISTM ? FIX[1 + t] : t, b, h, qt, g, tl);
    if (tl && w == 1) xst = (xst + 2) % NKV;          // a tail task: warpgroup 1 owns the stages 2, 3 of each key tile (see skip2)
    bskew = tl ? (uint32_t)(w * 64 * 128) : 0u;
    const int qrb = tl ? 16 * wi : qrow;              // the warp's first query row in the tile / the rows' first pair row
    const int rbw = tl ? 4 * g + 2 * w : g * R;
    // Q fragments""")
rep("    qv0 = qt * BM + qrow + g8 < S; qv1 = qt * BM + qrow + g8 + 8 < S;\n    if (T64_SKIPQ && qt * BM + 64 * w >= S) {",
    "    qv0 = qt * BM + qrb + g8 < S; qv1 = qt * BM + qrb + g8 + 8 < S;\n    if (T64_SKIPQ && !tl && qt * BM + 64 * w >= S) {")
rep("""      G(0, 0);
#if TA_PP
      if (!(w == 1 && left == 1)) named_arrive(2 - w, 256);
      --left;
#endif
      wg_wait<0>();
      fence_regs(s);
      X(0, 0);""","""      if (tl && w == 1) skip2();                    // (a tail task, warpgroup 1: its first stage is the third of the tile)
      G(0, 0);
#if TA_PP
      if (!(w == 1 && left == 1)) named_arrive(2 - w, 256);
      --left;
#endif
      wg_wait<0>();
      fence_regs(s);
      X(0, 0);""")
rep("""          const int n = min(g * R + r, N - 1);
#pragma unroll
          for (int half = 0; half < 2; ++half)
            gpre[r][half] = (qt * BM + qrow + g8 + 8 * half < S) ? __ldg(reinterpret_cast<const uint4*>(GATE + ((size_t)row0(b, n) + qt * BM + qrow + g8 + 8 * half) * ldg""",
"""          const int n = min(rbw + r, N - 1);
#pragma unroll
          for (int half = 0; half < 2; ++half)
            gpre[r][half] = (qt * BM + qrb + g8 + 8 * half < S) ? __ldg(reinterpret_cast<const uint4*>(GATE + ((size_t)row0(b, n) + qt * BM + qrb + g8 + 8 * half) * ldg""")
rep("""      step(j, 1);
      if (j + 1 < NK) step(j + 1, 0);
    }""","""      step(j, 1);
      if (tl && (w == 0 || j + 1 < NK)) skip2();   // (warpgroup 0: the other warpgroup's two stages of this tile; warpgroup 1: warpgroup 0's of the next)
      if (j + 1 < NK) {
        step(j + 1, 0);
        if (tl) xst = (xst + 2) % NKV;             // (the release of the tile's second row passed: jump over the other warpgroup's stages)
      }
    }""")
rep("""    release();
    // ---- epilogue""","""    release();
    if (tl && w == 0) xst = (xst + 2) % NKV;       // (a tail task: past the other warpgroup's two stages of the last tile)
    // ---- epilogue""")
rep("      const int n = g * R + r;\n      if (n >= N) continue;", "      const int n = rbw + r;\n      if (n >= N) continue;")
rep("      const int q0 = qt * BM + qrow + g8;\n", "      const int q0 = qt * BM + qrb + g8;\n")
# skip2 helper before main loop
rep("  int lt = 0;\n  for (int t = blockIdx.x;; t += SCHED", """  // a tail task (64 q x 4 rows) streams 4 K | V stages per key tile; warpgroup w uses the stages 2 w, 2 w + 1 and passes the other two without reading
  // them: it waits for the fill, then arrives on the stage's release barrier (which counts every consumer warp)
  auto skip2 = [&]() {
    for (int i = 0; i < 2; ++i) {
      wait(kvf(gst), gph);
      __syncwarp();
      if (lane == 0) arrive(kve(gst));
      if (++gst == NKV) { gst = 0; gph ^= 1; }
    }
  };
  static_assert(NKV >= 4 || TA_FB, "the 4-row tail task: a ring of at least four stages");
  int lt = 0;
  for (int t = blockIdx.x;; t += SCHED""")
# host
rep("  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)Sp, (uint64_t)(B * H * S)}, {(uint64_t)Sp}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, \"sbias\");\n",
    "  CUtensorMap bm = make_map<2>(sbias.data_ptr(), {(uint64_t)Sp, (uint64_t)(B * H * S)}, {(uint64_t)Sp}, {64, 128}, CU_TENSOR_MAP_SWIZZLE_128B, \"sbias\");\n  CUtensorMap qm64 = make_map<2>(q.data_ptr(), {(uint64_t)(H * D), rows}, {(uint64_t)ld}, {32, 64}, CU_TENSOR_MAP_SWIZZLE_64B, \"q64\");\n  CUtensorMap bm64 = make_map<2>(sbias.data_ptr(), {(uint64_t)Sp, (uint64_t)(B * H * S)}, {(uint64_t)Sp}, {64, 64}, CU_TENSOR_MAP_SWIZZLE_128B, \"sbias64\");\n")
rep("  const long ntasks = B * H * ((N + R - 1) / R) * ((S + BM - 1) / BM);\n",
    "  // len64: S % 128 == 64: the last 64 queries are a task of 4 rows (both warpgroups, 2 rows each) instead of a half-empty query tile of 2 rows\n  const bool tail = T64_TAIL && (S % BM) == 64 && !TA_FB && !TA_PP;\n  const long ntail = tail ? B * H * ((N + 3) / 4) : 0;\n  const long ntasks = B * H * ((N + R - 1) / R) * (tail ? S / BM : (S + BM - 1) / BM) + ntail;   // (the tail tasks are the last ntail ids of the same launch)\n")
rep("(int)N, (int)H, (int)S, (int)ntasks, (float)(scale * 1.4426950408889634), qm, km, vm, bm,", "(int)N, (int)H, (int)S, (int)ntasks, (int)ntail, (float)(scale * 1.4426950408889634), qm, km, vm, bm, qm64, bm64,")
open(p, "w").write(s)
print("ok")
