# Version history: `foldjet_engine.modules.rfd4`

Each entry: `- **N** (date): text`.

## RFD4Trunk, RFD4AttentionBlock, RFD4PairUpdate

### triton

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

- **1** (2026-12-09): first version: the H100 kernels of `benchmarks/rfd4_proteina` (token block, conditioning Linears, shared pair bias,
  PairTransition, TriangleMultiplication with the single-to-pair write).

2026-12-09 (no version change: new shapes only): `cuda:h100_sm90` takes N in steps of 64 without autograd (training: 128, as before).
