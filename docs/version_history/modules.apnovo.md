# Version history: `foldjet_engine.modules.apnovo`

Each entry: `- **N** (date): text`.

## APNovoDenoiser

### version

- **1** (2026-12-21): first version as a `BackendModule` (backends `pytorch`, `cuda`). Before: a plain `nn.Module` whose prepared path was `torch.compile`d
  (Inductor-generated Triton compiled in the process at the first call). The class has no requirements row (its input is a `DenoiserInput`, not a
  tensor kwargs dict), as `ESMIF1`; its accuracy is measured against the float64 run of its own generic network (`tools/design_measure/apnovo_parity.py`)
  and `tests/gpu/test_apnovo_step.py`.

### cuda:h100_sm90

- **1** (2026-12-21): the prepared path on the `kernels/apnovo_step` kernels, no `torch.compile`: per block three modulation kernels (residual add +
  LayerNorm + sigmoid gate), one gated bf16 self- and one cross-attention kernel (or, from 512 rows B x L up, cuDNN's flash SDPA with the engine's
  head-split and gate kernels), one SwiGLU kernel; the two pair streams of the conditioning and their 8-head logits in one kernel each; the row
  LayerNorms of the embeddings. The GEMMs stay cuBLASLt (TF32, as before). Same math as the compiled path; rms / max against the float64 network
  within the compiled path's.
