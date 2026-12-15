import sys
p = sys.argv[1]; s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
rep("""    int live = 0;   // len64: a task whose tail tile has no second half keeps the ping-pong out of it (warpgroup 1 is idle there)
    for (int t = (int)blockIdx.x; t < ntasks; t += (int)gridDim.x) live += (!T64_KVSKIP || (t % KTILES) * BK + 64 < S);
    (void)mytasks;
    pp_left = live * (QS * KR - 1);
  }
  bool ppon = true;
  if (w == 1 && pp_left > 0) named_arrive(1, 256);
#define PPS() do { if (ppon) named_sync(1 + w, 256); } while (0)
#define PPA() do { if (ppon) { if (!(w == 1 && pp_left == 1)) named_arrive(2 - w, 256); --pp_left; } } while (0)
""","""#if T64_KVSKIP
    int live = 0;   // len64: a task whose tail tile has no second half keeps the ping-pong out of it (warpgroup 1 is idle there)
    for (int t = (int)blockIdx.x; t < ntasks; t += (int)gridDim.x) live += ((t % KTILES) * BK + 64 < S);
    pp_left = live * (QS * KR - 1);
#else
    pp_left = mytasks * (QS * KR - 1);       // every task keeps the ping-pong (the dead keys' warpgroup runs the tail tile too)
#endif
  }
#if T64_KVSKIP
  bool ppon = true;
#endif
  if (w == 1 && pp_left > 0) named_arrive(1, 256);
#if T64_KVSKIP
#define PPS() do { if (ppon) named_sync(1 + w, 256); } while (0)
#define PPA() do { if (ppon) { if (!(w == 1 && pp_left == 1)) named_arrive(2 - w, 256); --pp_left; } } while (0)
#else
#define PPS() named_sync(1 + w, 256)
#define PPA() do { if (!(w == 1 && pp_left == 1)) named_arrive(2 - w, 256); --pp_left; } while (0)
#endif
""")
rep("""#if TB_PP
    ppon = !T64_KVSKIP || kt * BK + 64 < S;
#endif
""","""#if TB_PP && T64_KVSKIP
    ppon = kt * BK + 64 < S;
#endif
""")
rep("        if (!T64_KVSKIP && kt * BK + 64 * w + 16 * wi + g8 + 8 * hf >= S) continue;   // a key past S: not stored\n",
    "#if !T64_KVSKIP && !T64_E2\n        if (kt * BK + 64 * w + 16 * wi + g8 + 8 * hf >= S) continue;   // a key past S: not stored\n#endif\n")
open(p, "w").write(s); print("ok")
