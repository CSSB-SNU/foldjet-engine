import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:70], s.count(old))
    s = s.replace(old, new)
rep("namespace {\nconstexpr int D = 32;\n}  // namespace\n",
    "namespace {\nconstexpr int D = 32;\n}  // namespace\n#ifndef T64_KVSKIP\n#define T64_KVSKIP 1      // the tail key tile (64 keys): 1 = the warpgroup of the dead keys only does the rings' bookkeeping; 0 = it runs the tile like a full one (the dead keys' bias is -inf: p = 0; their stores are guarded)\n#endif\n")
rep("    for (int t = (int)blockIdx.x; t < ntasks; t += (int)gridDim.x) live += ((t % KTILES) * BK + 64 < S);",
    "    for (int t = (int)blockIdx.x; t < ntasks; t += (int)gridDim.x) live += (!T64_KVSKIP || (t % KTILES) * BK + 64 < S);")
rep("    ppon = kt * BK + 64 < S;", "    ppon = !T64_KVSKIP || kt * BK + 64 < S;")
rep("    if (kt * BK + 64 * w >= S) {", "    if (T64_KVSKIP && kt * BK + 64 * w >= S) {")
rep("""      const long rbase = (long)row0(b, n) + kt * BK + 64 * w + 16 * wi + g8;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t ink[4], inv[4];""","""      const long rbase = (long)row0(b, n) + kt * BK + 64 * w + 16 * wi + g8;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if (!T64_KVSKIP && kt * BK + 64 * w + 16 * wi + g8 + 8 * hf >= S) continue;   // a key past S: not stored
        uint32_t ink[4], inv[4];""")
open(p, "w").write(s)
print("ok")
