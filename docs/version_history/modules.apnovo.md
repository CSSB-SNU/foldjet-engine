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
- (2026-12-21): training ops (`kernels/apnovo_step/train.cu`, `train_ops.py`, extension `apnovo_train_v1`, prebuild family `apnovo_train`; autograd on, fp32 CUDA only;
  `_TRAIN_FUSE`; `no_grad` never reaches them, so no inference result or speed changes and neither `version` nor `backend_versions` moves). Two changes kept
  (same-process alternating A/B of the captured training step against the step without them, B = 16, L = 128, K = 32, 32 blocks, H100, 7 warm repetitions after
  dropping cold and second; `tools/design_measure/apnovo_train_ab.py`, `$HOME/apb-logs/apbfinal-97803.out`):
  `Dense` with a column-sum kernel for the bias gradient and a contiguous weight gradient (the bias gradient was a poorly parallelised row reduction, the weight
  gradient a transposed view that autograd copied into `.grad`): 1.070x; the adaptive LayerNorm modulation `sigmoid(s) * LN(x) + b`: the conditioning
  LayerNorm of every one of the 160 adaptive LayerNorms is the same normalisation of the same tensor, so it runs once per step and its affine is folded into
  the scale / bias projections (`LN(c) @ Weff + beff`, one GEMM of width 2C, `fold_fwd` / `fold_bwd`), then one forward and one backward kernel for the
  modulation: 1.119x. Together 1.189x (61.5 ms -> 51.7 ms; peak memory 10.3 GB, unchanged). Measured and NOT kept (below 1.05x on top of the two, same A/B;
  the full experimental set is the commit before the removal): residual add fused into the next adaptive LayerNorm 1.004x, gated head merge + SwiGLU
  forward / backward kernels 1.041x together, fresh gradient tensors instead of zeroed accumulation buffers (trainer) 1.026x.
  Gradients against the float64 network (`apnovo_train_equiv.py`, 32 blocks, B = 2): rms 3.96e-4, max 1.85e-3 (the same rows without the ops: 3.95e-4 / 1.85e-3).
