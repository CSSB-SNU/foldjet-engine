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

### Training path (no version bump)

- (2026-12-21): `_ln` with autograd enabled and fp32 input is `F.layer_norm` (fused forward and backward kernels) instead of the explicit formula
  (`_TORCH_LN_GRAD`); `no_grad` (every sampler, parity and cuda-backend call) never reaches it, so no inference result or speed changes and neither `version` nor
  `backend_versions` moves. Used by `foldjet design train --model apnovo` (FoldJet `foldjet.design.apnovo.train`): same-process A/B of the captured training step
  at B = 16, L = 128, K = 32, 32 blocks (H100, `$HOME/apt-logs/apt_all-97688.out`): explicit formula 96.3 ms, `F.layer_norm` 71.6 ms (1.34x; with TF32 backward GEMMs
  1.52x over the first version of the step). Gradients against the float64 network: rms 4.0e-4 of the gradient norm, max 1.9e-3 of the largest gradient
  (the float32 / no-TF32 floor is 3.9e-4).
