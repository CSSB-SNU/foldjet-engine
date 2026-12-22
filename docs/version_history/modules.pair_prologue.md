# Version history: `foldjet_engine.modules.pair_prologue`

Each entry: `- **N** (date): text`.

## PairPrologueCast

### version

- **1** (2026-12-23): first version (Genie 3's latent block: the fp32 pair stream plus the two per-token projections of the single stream, fused with the
  bf16 cast the first TriangleMultiplicationAF2 reads).

### cuda:h100_sm90

- **1** (2026-12-23): first version; both outputs bit-identical to the unfused `chain + (left_i + right_j)` and its `.to(bfloat16)`.
