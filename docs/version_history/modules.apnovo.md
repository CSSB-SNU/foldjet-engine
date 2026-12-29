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
- **3** (2026-12-22): the unindexed-motif side of the forward (its embedding, the 8-head pair logits of the motif rows and the keys / values of the cross-attention of
  every block) does not depend on the noised state, so it is built once per batch of designs (`APNovoDenoiser.bind_static`, called by FoldJet's `Run`) and the 1000
  steps only run the query side; the first graph step is bound to the cache by the identity and `_version` of the motif tensors (anything else recomputes). Outputs
  bit-identical (coordinates and logits max |diff| 0 at L = 256 and 512, `tools/design_measure/apnovo_static_equiv.py`). Same-process alternating A/B (B = 2, 7
  warm repetitions): L = 256 3.449 -> 3.279 ms/step (1.052x), L = 512 5.589 -> 5.365 (1.042x); B = 1 whole sampler (1000 steps, real weights): L = 256 2.811 -> 2.711 s,
  L = 384 3.28 -> 2.98, L = 512 3.69 -> 3.43. cuda-only change: `backend_versions` 2 -> 3, `version` unchanged.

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
- (2026-12-22): training path, four more changes, all autograd-on fp32 CUDA (`_TRAIN_FUSE`, `training_forward`; `no_grad` calls of the sampler never reach them, so no
  inference result changes). Same-process alternating A/B of the captured training step (B = 16, L = 128, K = 32, 32 blocks, random-initialised, H100, 7 rounds,
  medians; `tools/design_measure/apnovo_train_bench.py`), each on top of the previous: accumulated zero-filled gradients -> autograd's own gradient tensors 62.6 ->
  58.9 ms (1.064x); clip + AdamW + EMA as one pass over the parameters (`opt_tail`: deterministic two-stage norm, pointer arguments, graph-capture safe; the torch
  path was a norm, a scale, the fused AdamW and three foreach passes) 58.9 -> 56.2 ms together with the gradients above (1.116x of 62.6; 1.079x alone); the q / k / v /
  gate projections of one activation as ONE GEMM (`_Attn._project_fused`: concatenated weights, split gradients; the per-layer GEMMs filled half the SMs) 56.1 -> 51.1
  ms (1.098x); the attention forward + backward kernels (`attn_t_fwd_k` / `attn_t_bwd_k` in `train.cu`: one CTA per batch x head, the whole logit tile in shared memory,
  fp32 on the CUDA cores, the row log-sum-exp saved, the bias gradient written with the bias' strides; the pair logits made head-major once per forward) 52.3 -> 48.2
  ms (1.085x; per 32 blocks forward + backward 7.6 -> 3.5 ms; error against float64 3e-7 instead of 4e-4); the no-grad self-conditioning pass on the same training kernels
  (`training_forward`) 48.2 -> 45.4 ms (1.062x). Whole: 62.6 -> 45.4 ms (1.38x). Measured and NOT kept: torch SDPA (mem-efficient) for the training attention 1.016x,
  `preferred_blas_library("cublaslt")` for the training GEMMs 0.97x. Gradients against the float64 network (`apnovo_train_equiv.py`, 32 blocks, B = 2): rms 4.112e-4 /
  3.935e-4 (with self-conditioning), max 1.855e-3 / 1.854e-3 (the same rows with the fused ops off: 4.123e-4 / 3.954e-4, 1.854e-3); `tests/gpu/test_apnovo_train.py`
  covers the attention (permuted and head-major bias, strided projection views, a batch item without a valid key) and the optimiser tail against torch.
- (2026-12-22): training path, two more changes (same rules: autograd-on fp32 CUDA, `_TRAIN_FUSE`, no inference result or speed moves, neither `version` nor
  `backend_versions` changes; `apnovo_train_v1` gets new entry points, the prebuild plan lists the same artifacts with a new source hash only). Same-process alternating
  A/B of the captured step (B = 16, L = 128, K = 32, 32 blocks, random init, H100, 7 rounds x 100 steps, cold + second round dropped, median;
  `tools/design_measure/apnovo_train_bench.py --off <switch>`, logs `$HOME/kw-apn2/logs/kapn2_tb_*.log`), each against the step with only that switch off:
  one-launch weight preparation per block (`train_ops.block_prep`, switch `prep`: the projection concatenations `[q|k|v|gate]`, `[q|gate]`, `[k|v]` and the folded
  conditioning weights of the five adaptive LayerNorms in 3 forward + 2 backward launches instead of ~30; the backward scatters the gradients into each parameter's own
  contiguous gradient tensor, which autograd hands over without the 384 + 160 copies / adds) 43.20 -> 40.73 ms (1.061x); gated attention on the projection outputs
  (`train_ops.gated_attention`, switch `gattn`: attention and `* sigmoid(gate)` in one kernel pair straight on the `[q|k|v|gate]` / `[q|gate]` / `[k|v]` GEMM outputs; the
  backward writes dq, dk, dv, dgate into the columns of one gradient tensor, so the split, sigmoid, multiply and the cat of four gradients disappear; the gate and
  forward-output tiles are staged in shared memory) 42.07 -> 40.81 ms (1.031x). Whole: 45.62 -> 40.81 ms (1.118x; the previous 45.4 ms state measured 45.6 ms on this
  node). The column-sum kernel takes 64-row chunks for 1024+ rows (2048 x 2048: 7.06 -> 5.48 us; 2048 x 1024: 4.64 -> 4.35 us). Measured and NOT kept: SwiGLU forward /
  backward kernels (`silu(a) * b`, one kernel each, replacing silu, mul, silu_backward, two muls and a cat) 1.028x (below the 1.03x floor for a change that is not
  needed for the target; the commit before the removal has it). Gradients against the float64 network (`apnovo_train_equiv.py`, 32 blocks, B = 2): rms 4.116e-4 /
  3.940e-4 (with self-conditioning), max 1.855e-3 / 1.854e-3 (same rows with the fused ops off: 4.123e-4 / 3.941e-4, 1.854e-3): not worse than the path replaced.
  `tests/gpu/test_apnovo_train.py` adds `test_gated_attention` (self and cross layouts, bias / no bias, a batch item without a valid key, every gradient against float64
  autograd) and `test_block_prep` (cats with a zero bias part, folds, every gradient scattered back).
- (2026-12-22): `APNovoDenoiser.bind_static` returns the motif side it built; new `use_static(bound)` and `rebind_static(bound, source, x)` (in-place copy into an older side's memory, re-signed for `x`) replace FoldJet's use of the private `_static` / `_static_signature`. No output of an existing path changes (neither `version` nor `backend_versions`), no kernel source touched (prebuild plan unchanged). Tests: `tests/gpu/test_apnovo_step.py::test_rebind_static_in_place`, `::test_rebind_static_refuses_other_shapes_and_unbound`.
- (2026-12-24, q2rfd; neither `version` nor `backend_versions` bumped: outputs bit-identical, see the judge note): inference `cuda` backend, the blocks' conditioning modulation
  (`qhat @ W` for all 32 blocks, `[NB, B L, 3072]` fp32). It was one `baddbmm` with the broadcast bias as C: PyTorch first copied the bias into the whole
  629 MB (B = 8, L = 200) output (`direct_copy`), then the GEMM read and rewrote it (the profile of one captured step: 742 us GEMM + 384 us copies of 5.8 ms). Now
  (`model._MQ_MODE`, default 3) one `bmm` without bias (L = 200: 288 us) and the bias is added inside the three modulation kernels of each block
  (`kernels/apnovo_step/mq.cu`, own extension `apnovo_mq_v1`, `mod_ln_bias`: `mod_ln_k` line for line with `sc += bias[off ..]`, `bi += bias[off + C ..]` as fp32 adds of
  the same two values the cuBLAS epilogue added: same sums). Other modes kept for the record: 0 the old path, 1 per-block `addmm` into one buffer (1.04-1.08x), 2 per-block
  `addmm` just before its block (python only, 1.06-1.10x). Same-process alternating A/B of the captured sampler (`Run`, B = 8, K = 8, 50 steps, random init, H100, 9 warm
  reps, cold + 2nd dropped; `~/kw-q2rfd/apn_ab.py`, log `q2apab2_104521`), ms per step, mode 0 -> mode 3: L = 72 (70 real) 3.975 -> 3.577 (**1.111x**), L = 136 (130)
  5.304 -> 4.847 (**1.094x**), L = 200 (197) 6.084 -> 5.375 (**1.132x**); the whole sampled structures (coordinates, logits) equal bit for bit (max diff 0) in every mode.
  `tests/gpu/test_apnovo_step.py`: `test_modulation_with_folded_bias_is_the_biased_product`, `test_conditioning_modulation_modes_agree`.
