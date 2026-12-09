# Version history: `foldjet_engine.modules.rfd4`

Each entry: `- **N** (date): text`.

## RFD4Trunk, RFD4AttentionBlock, RFD4PairUpdate

### triton

- **1** (2026-12-09): first version: the RTX 5090 pieces of `benchmarks/rfd4_proteina_5090` (pair bias + attention core, PairTransition,
  TriangleMultiplication) as one module under the upstream parameter names.

### cuda:h100_sm90

- **1** (2026-12-09): first version: the H100 kernels of `benchmarks/rfd4_proteina` (token block, conditioning Linears, shared pair bias,
  PairTransition, TriangleMultiplication with the single-to-pair write).
