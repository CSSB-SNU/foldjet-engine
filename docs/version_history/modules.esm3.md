# Version history: `foldjet_engine.modules.esm3`

Each entry: `- **N** (date): text`.

## RotaryQK / SwiGLUGate

### version

- **1** (2026-12-21): the two elementwise parts of the ESM3 trunk block as engine modules: the rotary embedding of query and key (one launch for both) and
  the SwiGLU gate; `cuda` = `kernels/esm3_trunk` (sm80 / sm90 / sm100), bit-identical to the torch reference.

## GeometricAttentionCore

### version

- **1** (2026-12-21): the attention core of ESM3's geometric attention (the `V` rotation / distance heads over the 3-vectors, fp32) as an engine module;
  `pytorch` = the reference in head chunks, `cuda` = `kernels/esm3_trunk` (one launch, online softmax, no `[L, L]` scores; L <= 1228), equal to the
  reference to fp32 rounding.

## QKNormRotary / AddLayerNorm

### version

- **1** (2026-12-21): two fused row ops of the ESM3 trunk block. `QKNormRotary`: the q / k LayerNorms and their rotary embedding straight from the packed
  qkv projection (no copy of a column block for the LayerNorm, one launch for both); `AddLayerNorm`: the scaled residual add and the LayerNorm after
  it, both results returned. `pytorch` = the statements (fp32 statistics), `cuda` = `kernels/esm3_trunk/esm3_fused.cu` (sm80 / sm90 / sm100, bf16 or
  fp32 activations, one warp per row); equal to float64 within the reference's own error (only the order of the fp32 row sums differs).

## SwiGLUGate

### backend_versions

- **cuda = 2** (2026-12-21): fp32 activations (the fp32 VQ-VAE networks) on the `cuda` backend; the bf16 results are unchanged.
