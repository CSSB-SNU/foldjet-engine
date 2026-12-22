# Version history: `foldjet_engine.modules.rfd4`

Each entry: `- **N** (date): text`.

## RFD4Trunk, RFD4AttentionBlock, RFD4PairUpdate

### triton

- **4** (2026-12-09, RFD4Trunk): without autograd the conditioning Linears of all blocks run as two matrix products (all blocks read the
  same cond; each conditioning RMSNorm weight is folded into its Linears), the stacked weights cached (`param_forms`). RTX 5090, compiled
  blocks in a CUDA graph, ms: N 128 4.46 -> 4.07, 192 7.40 -> 6.97, 256 12.40 -> 12.13, 384 26.43 -> 26.15, 512 47.52 -> 47.25. Released
  weights, 5 real calls, rms error / upstream bf16: s mean 0.793 -> 0.807, z 0.883 -> 0.890 (worst call 0.91 -> 0.96). A capture reuses
  the stack only if an eager call made it after the last `clear_weight_caches` (otherwise every replay restacks).

- **3** (2026-12-09, RFD4PairUpdate and RFD4Trunk): PairTransition takes its row statistics in one small kernel instead of once per
  column tile of the expand GEMM; launch table retuned (inference keys). RTX 5090, kernel alone 0.584 -> 0.474 ms at N 256, the trunk
  13.9 -> 13.0 ms (N 384 28.1 -> 26.8, N 512 50.3 -> 47.9, N 192 unchanged); same accuracy (rms vs fp64 2.0e-3). Also correct on the
  H100 for every candidate config.

- **2** (2026-12-09, RFD4PairUpdate and RFD4Trunk): the folded-LayerNorm forward of PairTransition takes its row statistics in a loop of
  their own. Inside the pipelined GEMM loop Triton 3.7.1 returned wrong, run-to-run varying rows on the H100 (rms error 1.8-3.3e-2
  instead of 1.7e-3; RTX 5090 unaffected, same time there).

- **1** (2026-12-09): first version: the RTX 5090 pieces of `benchmarks/rfd4_proteina_5090` (pair bias + attention core, PairTransition,
  TriangleMultiplication) as one module under the upstream parameter names.

### cuda:h100_sm90

- **3** (2026-12-22, RFD4Trunk and RFD4AttentionBlock; RFD4PairUpdate **2**): the glue the native sampler's graphed trunk pass ran as ATen
  elementwise / cast launches is gone (a profile of one design, 60 steps / 180 passes, H100, N 128: ATen 20.4 % of kernel time, the token
  blocks' fp32 -> bf16 weight casts `k_cast` another 10.5 %). Per design, CUDA-graph timing, median of 10 warm reps (cold + 2nd dropped),
  same process, arms alternating, ms (`old` -> change):
  (1) pair update without autograd: `linear_x(layer_norm_in(s m))` as `rfd4_seqfeat.ln_linear_eval` (row kernel + GEMM, the bf16 weight a cached
  form) and the write `(z + pi pj) m m` as `rfd4_pair_write` (it was seven broadcast / cast launches, ~80 us of 145 per update): N 128
  591.9 -> 512.9 (**1.154x**), N 256 1456.2 -> 1211.8 (1.202x). (2) without autograd the bf16 weights of the token block and of its
  conditioning (`bf16_flat(static=True)`, the norm weights' stack) are `param_forms` a captured graph reads from its eager warm-up (a capture
  recorded the 29 cast launches of a pass and every replay ran them): N 128 591.9 -> 533.9 (**1.109x**), N 256 1.046x. Both: N 128 1.295x,
  N 256 1.263x. (3) on top of (1) + (2): the masked-row skip plan and the live row blocks are made once per trunk pass instead of per TriMul /
  PairTransition (`h100_b200style_mskip.shared_plan`, `rfd4_pair_transition.shared_live`; bit-identical): 1.030x (N 256 1.011x); the
  PairTransition's bf16 W2 and folded W' / (u, v) cached forms: 1.012x (1.004x); `rfd4_step_glue` (pair input norm + modulation, the recycle's
  norm and `z_init + z_cycle(z)` into the graph's buffer, native sampler only): 1.031x (N 256 1.052x); together **1.086x** (N 256 1.067x),
  all of it N 128 1.406x, N 256 1.348x against `old`. Accuracy: rms / max error to fp64 of `ln_linear_eval`, the pair update and the new
  step-glue outputs not above PyTorch's bf16 recipe (tests/gpu/test_rfd4_seqfeat.py, test_rfd4_trunk.py, test_rfd4_step_glue.py); the
  sampled coordinates of a design differ from the old tree's by 0.04 A on average (max 0.23 A; the same seed, bf16 roundings).
  Addendum (2026-12-22, kernels only; no module output changes, so no version bump): `rfd4_step_glue.step_pre` / `step_post` replace the ~40 ATen
  launches of the sampler step outside the trunk graph (time embedding, packing of the three feature buffers, pair distance features, Euler
  update): the path 83.0 -> 28.1 us per step (2.96x) at N 192, 92.1 -> 42.5 us (2.17x) at N 256 (CUDA-graph replay, same process, alternating,
  9 reps); whole design 1.008x / 1.002x; rms / max error to fp64 not above the PyTorch statements (tests/gpu/test_rfd4_step_glue.py).

- **1** (2026-12-09): first version: the H100 kernels of `benchmarks/rfd4_proteina` (token block, conditioning Linears, shared pair bias,
  PairTransition, TriangleMultiplication with the single-to-pair write).

2026-12-09 (no version change: new shapes only): `cuda:h100_sm90` takes N in steps of 64 without autograd (training: 128, as before).
2026-12-13 (no version change: the release configuration is unchanged): `RFD4TrunkConfig.bidir_trimul` (the rfd4-proteina-psk
architecture variant) runs one BidirectionalTriangleMultiplication per pair update; `cuda:h100_sm90` writes its single-to-pair product
with `kernels/rfd4_pair_write` (one forward and one backward kernel instead of the broadcast elementwise passes: B4 N256 D384 ~1.9 ms ->
0.37 ms per pair update, fp64 errors at or below PyTorch bf16).
