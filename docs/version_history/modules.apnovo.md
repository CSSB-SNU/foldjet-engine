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
- **2** (2026-12-21): the self-attention of the blocks on the tensor cores (`attn_tc_k` in `kernels/apnovo_step/step.cu`; B x L up to 512 rows, self-attention
  lengths L = 128 .. 512 in steps of 32 per design; other shapes keep the CUDA-core `attn_k`). Profile first (torch profiler, CUDA-graph step, H100, L = 512, B = 1,
  K = 8): the CUDA-core self-attention was 2.10 ms of a 5.85 ms kernel time per step (32 launches of 66 us, about 4 TFLOP/s of the 0.27 GFLOP each), the GEMMs
  1.9 ms, the conditioning (pair-logit kernel, per-block modulation GEMM, motif-row keys) and the embeddings about 1.2 ms. The new kernel: one block per
  (design, head, 16 query rows); the K / V rows staged once as bfloat16 (rounded exactly as before); `Q K^T` as `mma.m16n8k16` bf16 with fp32 accumulation (the
  products of two bfloat16 are exact, so the logits are the same sums as before up to the accumulation order); the fp32 softmax weights split into two
  bfloat16 (hi + lo, 16 mantissa bits) so that `P V` keeps the fp32 weights of the reference at two mmas; online softmax, the keys split over 8 warps of the
  block (4 on the short ones) and merged through shared memory; the query fragments and the bias pairs of the warp's keys loaded before the staging. The bias
  keeps the key mask folded in (a row with no valid key stays uniform). Attention per call (graph-replayed, 8 heads, bias bf16): L = 512 62.4 -> 10.4 us,
  L = 384 29.6 -> 8.8 us, L = 256 16.9 -> 5.4 us, L = 128 7.0 -> 4.0 us (L = 64 stays on the CUDA-core kernel, 3.9 us there). Whole sampler (1000 steps, B = 1,
  K = 8, real weights, CUDA graph, same-process alternating A/B, 7 warm repetitions after dropping cold and 2nd, `tools/design_measure/meas2/apnovo_ab.py`, job
  98166): L = 512 5.400 s -> 3.726 s (**1.449x**), L = 384 4.057 -> 3.283 s (**1.236x**), L = 256 3.172 -> 2.814 s (**1.127x**); the Inductor path of the same tree
  (`--compile`, experiment only) in the same process: 4.363 / 4.025 / 3.261 s, so the cuda backend is 1.171x / 1.226x / 1.159x faster than it (it was 0.81x at
  L = 512 before). Four launch shapes were measured for the attention (4 warps, 8 warps, two row tiles per warp, 16 warps); 8 warps are the default from 256
  keys up (L = 512: 13.4 / 10.4 / 16.0 / 14.6 us); 4 warps at L = 128 .. 192 (and 320, 448, whose key count does not split over 8 warps). Side streams for
  the conditioning branches (pair logits || per-block modulation GEMM || motif-row keys) were measured at 1.009x / 1.011x (L = 512 / 384) and NOT kept.
  Accuracy against the float64 network (`tools/design_measure/meas2/apnovo_attn_acc.py`, the random-initialised parameters of `apnovo_parity.py`; real
  parameters amplify every arm alike, see the benchmark doc): L = 100 (unchanged kernel) coords rms 6.37e-4 / max 4.34e-3; L = 256 / 384 / 512 coords rms
  8.17e-4 / 8.29e-4 / 8.39e-4 (CUDA-core kernel 8.10e-4 / 8.28e-4 / 8.44e-4), max 7.76e-3 / 5.38e-3 / 6.01e-3 (6.79e-3 / 5.63e-3 / 6.40e-3), logits likewise; the
  `pytorch` backend 8.16e-4 / 8.26e-4 / 8.50e-4. `tests/gpu/test_apnovo_step.py`: every launch shape against a float64 attention at L = 64 .. 512, and the
  denoiser with both kernels inside a captured graph. cuda-only change: `backend_versions` 1 -> 2, `version` unchanged.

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
