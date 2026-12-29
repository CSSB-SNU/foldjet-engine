# Version history: `foldjet_engine.modules.esm_if1`

Each entry: `- **N** (date): text`.

## ESMIF1 / ESMIF1DecoderStep

### version

- **2** (2026-12-22): `ESMIF1` (the encoder, both backends): the vector projection of every GVP is one GEMM over all rows (`gvp.FOLD_VECTOR_ROWS`); torch handled `nn.Linear` on the
  transposed 5-D view of the edge vectors as a batched GEMM with the weight broadcast to every edge (4.4 ms per call, four calls, 52 % of the encoder for a 256-residue backbone). Same
  math, fp32 sums in another order (error against float64 not worse: `tests/gpu/test_esm_if1_fused_step.py`).
- **1** (2026-12-21): ESM-IF1 (GVP-Transformer, `esm_if1_gvp4_t16_142M_UR50`) as engine modules with the released parameter names. `ESMIF1` is the
  teacher-forced model (`pytorch` only); `ESMIF1DecoderStep` is the single-position decoding step of its decoder as a `BackendModule` (backends
  `pytorch`, `cuda`). Neither class has a requirements row (not judged modules); the step is checked against the `pytorch` backend by `tests/gpu/test_esm_if1_fused_step.py`.

### cuda

- **1** (2026-12-21): the step on the `kernels/esm_if1_step` kernels (sm80 / sm90 / sm100): the residual add + LayerNorm + cast of every norm in one
  launch and the cache write + one-query self-attention of a layer in one launch; the GEMMs stay cuBLAS, the cross-attention stays SDPA (cuda = 2 below: one launch).

### backend_versions

- **cuda = 2** (2026-12-21): the cross-attention of the step (the R sample rows of a backbone over its encoder keys) in one launch (`kernels/esm_if1_step/cross_attention.cu`:
  fp32 scores and softmax, the key mask read in place, bitwise reproducible) instead of memory-efficient SDPA plus the three launches that turn its boolean mask into an
  additive one in every layer of every step; `ESMIF1.connect()` on a `cuda` card also selects the segmented-sum aggregation of the GVP messages
  (`kernels/esm_if1_step/segment_mean.cu`, a stable sort of the edges by destination) in place of the dense 0 / 1 incidence GEMM of the encoder. Error against float64 not worse than
  the paths replaced (`tests/gpu/test_esm_if1_fused_step.py`).
