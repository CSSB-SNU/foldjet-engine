# Version history: `foldjet_engine.modules.esm_if1`

Each entry: `- **N** (date): text`.

## ESMIF1 / ESMIF1DecoderStep

### version

- **1** (2026-12-21): ESM-IF1 (GVP-Transformer, `esm_if1_gvp4_t16_142M_UR50`) as engine modules with the released parameter names. `ESMIF1` is the
  teacher-forced model (`pytorch` only); `ESMIF1DecoderStep` is the single-position decoding step of its decoder as a `BackendModule` (backends
  `pytorch`, `cuda`). Neither class has a requirements row (not judged modules); the step is checked against the `pytorch` backend by `tests/gpu/test_esm_if1_fused_step.py`.

### cuda

- **1** (2026-12-21): the step on the `kernels/esm_if1_step` kernels (sm80 / sm90 / sm100): the residual add + LayerNorm + cast of every norm in one
  launch and the cache write + one-query self-attention of a layer in one launch; the GEMMs stay cuBLAS, the cross-attention stays SDPA.
