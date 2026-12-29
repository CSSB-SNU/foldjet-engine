# Version history: `foldjet_engine.modules.transition`

Moved out of the source comments of `src/foldjet_engine/modules/transition.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`. Entries recorded before the per-card keys existed are listed under the key with the card in brackets.

## TransitionAF2

### `version`

- **1** (2026-12-14, af2-pair-ops): new class, `Transition(model="af2")`. AlphaFold 2's transition is LayerNorm -> Linear(+bias) ->
  ReLU -> Linear(+bias) with the residual, not a SwiGLU: a separate class, not a flag on `Transition`. `n` is 4 in the evoformer and
  the extra-MSA stack, 2 in the template pair stack; AlphaFold 2's `mask` argument is expanded and never used, so the class takes
  none. `pytorch` only: the engine's Transition kernels fuse a SwiGLU over bias-free projections.

### `cuda:h100_sm90`

- **3** (2026-12-22, af2-nowg): `TransitionAF2`: the backward skips the parameter-gradient branch (the two dW GEMMs, the two bias column sums and
  their stream join) when no parameter requires grad -- a design run descends the input only. `dx` is bit-identical. L 256, d 128 n 4,
  fwd+bwd, CUDA graph: 336 -> 229 us. A call with a parameter requiring grad is unchanged.
- **2** (2026-12-14, af2-transition-colsum): `db_1` is summed inside the `A_GATE` epilogue as per-CTA partials (a `__shfl_xor`
  butterfly over the eight lanes of a column, the four warps through a `[4][NW]` shared scratch, one `[2 * grid][HID]` row per
  consumer warpgroup, a fixed-order reduce on the parameter-gradient stream), so `dpre` is written once and read once instead of
  three times; `colsum_kernel`, now `db_2` alone, reads 16 bytes a thread. The backward's values move by the one rounding the fused
  sum no longer takes (`db_1` is summed from the fp32 accumulator). The parameter-gradient branch was the step's critical path --
  `colsum` alone was 37-39 % of the backward's kernel time -- and is no longer. Against AlphaFold 2's jitted XLA at bf16 (H100, CUDA
  graph replay, forward / forward+backward, ms): L 215 d 128 n 4 0.169 / 0.395 vs 0.070 / 0.245 (was 0.373), d 64 n 2 0.106 / 0.208
  vs 0.031 / 0.117 (was 0.120); L 256 d 128 n 4 0.206 / 0.475 vs 0.095 / 0.318 (was 0.517, the one case that lost), d 64 n 2 0.110 /
  0.301 vs 0.040 / 0.144 (was 0.159). The step is now 1.49 - 2.09x AlphaFold 2's at every width and length.
- **1** (2026-12-14, af2-transition-kernel): new backend. `kernels/transition/cuda/af2_sm90a`: the generic Transition's persistent
  wgmma skeleton (`generic_sm90a/tr90.cuh`, untouched) with four AlphaFold 2 epilogues -- bias + ReLU, bias + residual, the ReLU mask
  read off the saved `h`, and the plain `d_xn` -- around the shared `ln_fwd` / `ln_bwd` row kernels; `dW_1` / `dW_2` by cuBLAS, `db_1` /
  `db_2` by fixed-order column sums (on a second stream next to the `d_xn` -> `ln_bwd` chain; the same values). bf16 activations,
  `d_hidden` a multiple of 64 up to 1024, hidden a multiple of 64, any row count. Against AlphaFold 2's jitted XLA at bf16 (H100, CUDA
  graph replay, forward / forward+backward): L 215 d 128 n 4 0.171 / 0.397 -> 0.070 / 0.373 ms, d 64 n 2 0.105 / 0.202 -> 0.031 / 0.120;
  L 256 d 128 n 4 0.201 / 0.465 -> 0.095 / 0.517, d 64 n 2 0.108 / 0.285 -> 0.040 / 0.159. Accuracy with the released multimer v3
  weights is at or below the `pytorch` reference's own bf16 error on every output and gradient (read by rms: the `d pair` max is the
  ReLU kink, 1.19e-1 here and 1.23e-1 in AlphaFold 2's own fp32 run).

### `triton:h100_sm90`

- **1** (2026-12-14, af2-transition-kernel): new backend. `kernels/transition/triton/af2`: the same five steps as portable Triton
  kernels (fixed 64x64x64 tiles, no tuning table), the two weight-gradient products cuBLAS; any width, bf16 / fp16 / fp32.

## Transition

### triton (2026-12-29)

- **2** (all cards without a key of their own; per-card triton keys +1): the Triton LayerNorm statistics (`layernorm_linear/triton/stats`, `te_style`, `adaln/triton` inference / training / ln_strided, `layernorm/triton/transpose`) sum x minus the first tile's mean (variance clamped at 0), single-tile rows exact two-pass (colabfold-cuda da15199c; GREEN vs fp64 on large-mean rows that were NaN or wrong; bits change on every row). H100 launch tables re-pretuned.

### version

- **2**: current value (no dated entry recorded).

### anthropic

- **3** (2026-11-13): the pair transition folds the residual in the kernel (the kits' block statement); the esm_t16 cell served wherever
  the driver loads its CUDA-13 cubin.

### anthropic:a100_sm80

- **4** (2026-11-13): the A100 kit stack; the pair_c256_n4 exclusion is capability 9.0 only (A100: the provider cell serves).

### cuda (H100, before the per-card keys) / cuda:h100_sm90

- **12** (2026-12-28): D 128: the forward's tiles are chained (the next tile's expand under this tile's epilogue) with a one-operation sigmoid
  (0.5 + 0.5 tanh(a / 2)), the backward on three specialised warpgroups from 16384 (n 4) / 65536 (n 2) rows; D 64: the forward's weights
  are resident in shared memory. Not bitwise the previous kernels; the fp64 error is the same.
- **11** (2026-12-16): inference only: where 128-row blocks leave a part-filled last wave on 132 SMs (192^2 rows), the D 256 forward (bf16
  and fp32) runs on 96-row tiles and the D 512 fp32 expand splits the hidden width over 2 work units per block (bf16 and the split are
  bit-identical; the D 256 fp32 error against float64 is the same). Training has no such route: it runs on 128-multiple buckets.
- **(no number)** (2026-11-10): kits; H100 d384 cuBLAS; fp32 eval f32io; fp32 fused fwd d256 / d512 + train; A100 capture forms + fp32
  (TF32) build.
- **5** (2026-11-13): the inference forward casts fp32-master weights once per parameter version (param_forms), not per call.
- **6** (2026-11-17): D 768 (n 2) inference above 768 rows runs the generic kernels, not the wide D768 training structure (1.4 - 1.9x
  faster at 1024 - 8192 rows; ~2.3 % of the outputs differ, the error against float64 is the same: judge max 3.50e-3, rms 4.37e-3).
- **7** (2026-11-18): TRAINING runs the generic kernels at D 768 (n 2) above 768 rows, D 384 above 16384, D 512 above 12288 rows (they
  save xn / a / b for the backward): D 768 step 1.2 - 1.85x, D 512 8 - 17 %, D 384 up to 12 % faster; the D 384 / 512 chunked inference
  writes in place (same bits) (the training arithmetic differs from the wide build; judge standard: engine rms vs float64 3.6 - 4.9e-3,
  PyTorch 5.0 - 6.9e-3).
- **8** (2026-11-21): fp32 with TF32 off (training and inference) runs on the engine's IEEE fp32 CUDA chain (kernels/ieee_f32 built for
  sm_90a, as the A100 / RTX 5090 7; was refused to Triton / PyTorch); TF32-allowed fp32 and bf16 unchanged.
- **9** (2026-11-23): inference with fp32 masters at D 128 / 256 reads the cast weight forms the warm-up made (no prepare launch per
  replay).

### cuda (A100, before the per-card keys) / cuda:a100_sm80

- **3** (2026-11-11): the fused D 64 / 128 builds again + the fused fp32 eval forward.
- **5** (2026-11-12): a call split past one launch's rows (OpenDDE refiner pair rows) runs balanced blocks written into one output (no
  join copy); the same bits.
- **6** (2026-11-12): the saved-activation training backward runs its weight-gradient GEMMs on a high-priority side stream and ln_bwd
  keeps two rows in flight (D 256-512); the same bits.
- **7** (2026-11-19): fp32 with TF32 off runs on the engine's IEEE fp32 CUDA chain (kernels/ieee_f32; was refused to Triton / PyTorch);
  TF32 and bf16 unchanged.
- **8** (2026-11-20): bf16 one-kernel forward (fused_fwd_sm80 / fused_sm80, D 64 / 128) keeps its f16 squeeze finite for |x| up to 1e6
  (residual and Ws carried x 2^-4; was inf at |x| >= 65504: AF3 5I28 msa_transition); results otherwise within 1 bf16 ulp of 7.
- **9** (2026-11-23): bf16 training on the wide chain (D >= 256: the saved-activation backward) takes the d_xn GEMM in bf16 (accumulated
  in fp32; was an fp32 output) into a bf16-reading ln_bwd and runs d_xn -> ln_bwd on the high-priority stream next to [dWa; dWb]; fp32
  TF32-allowed training at <= 4096 rows runs its two weight-gradient GEMMs and their scalings on side streams next to d_xn -> ln_bwd (the
  same values, the scaling no longer a pass inside ln_bwd's finalize launch), row 221 L 128 0.98 -> 1.03 of Triton.

### triton (A100) / triton:a100_sm80

- **2** (2026-11-11): TF32-tuned fp32 d768 keys.

### cuda:5090_sm120

- **2** (2026-11-13): the one-kernel D 64 / 128 backward on sm_120a (32-row PW stages), half tiles of the fused forward at few rows.
- **3** (2026-11-13): the main merge (the A100 changes 5 / 6 run on the sm_120a build too).
- **4** (2026-11-14): calls past 64 x 65535 rows (L 2048 pair, D >= 256 eval) take 128-row tiles (they failed with a grid y overflow:
  invalid configuration argument).
- **5**: the same IEEE fp32 chain (fp32 TF32-off training at 2048 / 4096 / 8192 rows and the 384-row no-grad calls fell to Triton).
- **6**: bf16 training on the one-kernel backward does not save xn (rebuilt by ln_apply from the saved (mean, rstd), -36 MiB at L 384;
  gradients bitwise unchanged).
- **7** (2026-11-19): the xn rebuild of 6 only up to 147456 rows (L 384 pair; fused_wide_sm80.SM120_XN_RECOMPUTE_MAX_ROWS): above it the
  ln_apply pass cost 4-10 % of the D 64 / 128 training step at L 512 .. 768 (tile / routing items of this version: see the commit message).
- **8** (2026-11-19): bf16 inference at D >= 256 and >= 32768 rows folds the LayerNorm into the dual GEMM (statistics kernel +
  gamma-folded weights, xn never written; kernels/transition/cuda/fused_wide_sm80._dual_ln), -80 us of the L 512 d 256 n 2 call, outputs
  differ from 7 within the accuracy standard.
- **9** (2026-11-20): fp32 inference (d 128, n 2, float32 TF32-allowed) squeezes in f16 accumulation with 32 rows a warp and up to two
  half tiles a CTA (kernels/transition/cuda/sm80/tr_fwd_sm80.cuh F32H, 0.97-1.03 -> 0.94-0.96 of anthropic; rms vs float64 5.9e-4,
  PyTorch TF32 3.4e-4).
- **10** (2026-11-20): the same bf16 one-kernel forward fix as cuda:a100_sm80 8 (inf at |x| >= 65504 in the D 64 / 128 f16 squeeze).
- **11** (2026-11-23): the same bf16 d_xn GEMM / ln_bwd / stream order and fp32 few-rows weight-gradient streams as cuda:a100_sm80 9
  (RTX 5090 train rows 215 / 217 / 33 / 34 L 384: 0.965-0.99 -> 1.00-1.03 of Triton); the folded-LayerNorm inference forward takes dual
  config 14 below 98304 rows (L 256 pair) and, from d 512, from 1e8 rows x hidden (kernels/transition/cuda/fused_wide_sm80._fold_tiles;
  same bits).

### cuda:b200_sm100

- **1** (2026-11-16): routed on the B200 (kernels/transition/cuda/route_sm100a: fused_sm100a, fused_wide_sm100a, fused_generic_sm100a,
  ported from the b200/ladder-final branch).
- **2** (2026-11-17): D 64 n 2 training on the generic kernels (route_sm100a.GENERIC: the wide build was YELLOW there).
- **3** (2026-11-17, round 3): fp32 inference at D 64 / 128 / 256 (D 256 up to 2^20 rows) on the one-launch tg_fused_h16 (fp16 operands
  as the H100 f32io forward; the TF32 tg_fused_f32 removed), D 64 n 2 training back on the wide build (tbwd_d64 -DDXN32: d_xn fp32 through
  the LayerNorm backward, GREEN), inference weight forms read by a graph capture as the warm-up made them (capture_reads_eager).
- **4** (2026-11-17, round 3 part 2): the small-M chains (tsx_ln -> tsx_expand -> tsx_squeeze, programmatic dependent launches) beyond
  D 384 bf16: fp32 on the TF32 tensor cores at D 384 / 768 n 2 and bf16 at D 768 n 2 (fused_small_sm100a; K-block rings, the expand's K
  split over a cluster), in inference and as the forward of the generic training step (packed [a | b] saved for GATE_AB).
- **5** (2026-11-17, round 3 part 4): fp32 inference on the fp16 tensor cores beyond D 256: the small-M chains at D 384 (2-16 row tiles) /
  D 768 (up to 8) as -DH16 builds (fp16 xn / weights / h, fp32 x / out) and D 512 in three launches (tsx_ln -DH16 -> tg_gemm -DH16 SWIGLU
  -> RESID), the H100 f32io / lnsg_f32 scheme; the fp16 h scale from a Cauchy-Schwarz bound (s_h = 1 for ordinary weights), which also
  lifts the D 256 2^20-row cap of tg_fused_h16.
- **6** (2026-11-17, round 3 part 5): the backward's weight gradients on one tg_dw launch (MN-major tcgen05 GEMM over the rows, kind::tf32
  with the 128-B-swizzle 32-B-atom layout for fp32, a deterministic row split whose slabs tg_wsum adds in order) instead of the two cuBLAS
  GEMMs, in the generic and the wide (D 256 / 384 / 512) backward; the generic GEMM / row launches as programmatic dependent launches;
  tg_colsum folded into tg_dw where the rows are not split; fp32 takes tg_dw only up to 2^22 x elements (cuBLAS above: measured faster).
- **7** (2026-11-17, round 3 part 7): fp32 TRAINING forward on the fp16 tensor cores at D 64 / 128 / 256 from 65 536 rows (tg_fused_h16
  with saves of xn / mean / rstd; the step's fp16 forms + scales and the backward's TF32 copies in one tg_prep16 launch; the H100's
  F32_TRAIN_SHAPES); fp32 inference: the fp16 chain from one row tile at D 384 and up to 12 tiles at D 768, the three-launch fp16 forward
  at D 768 above (YELLOW inside the engine standard).
- **20** (2026-11-17, round 3 part 8): bf16 D 384 inference from 8 row tiles (n 4) / 16 (n 2) on the generic kernels with the cuBLAS
  squeeze (also wherever the RESID squeeze's tiles leave SMs idle); fp32 D 256 training d_xn on cuBLAS; wide-build training at D >= 256
  from fp32 masters: the bf16 forms + Ws^T / [Wa; Wb]^T in one tg_prep launch, the dgamma | dbeta sum inside tg_dw / tg_wsum.
- **22** (2026-11-17, round 3 part 9, inference): inference cubins of the fused wide forwards (fused_wide_sm100a.FWD_INFER_FLAGS): D 64
  n 2 with the epilogue on its own warpgroup (same bits), D 128 n 2 with the LayerNorm and the epilogue split over two warpgroups (same
  bits), D 256 with the LayerNorm and the epilogue on two warpgroups and the x / weight boxes issued from one lane each (xn within the
  LayerNorm's summation order).
- **24** (2026-11-17, round 3 part 10, inference): the fp32 inference forward tg_fused_h16 (D 64 / 128 / 256): gamma | beta staged in
  shared memory by a bulk copy, the epilogue's residual read coalesced through the staging slab and y written by coalesced stores (the same
  bits); D 256: the LayerNorm reads its rows in the tcgen05 16x256b fragment order (4x fewer L1 wavefronts; xn within the LayerNorm's
  summation order), x tiles prefetched into L2. The training build (SAVE_BUILD) is unchanged.
- **25** (2026-11-17, round 3 part 9, training): fp32 training weight gradients on cuBLAS over 8 / 16 row slabs (one bmm each, the slabs
  and the dgamma | dbeta partials added in fixed order by one tg_wsum launch; tg_dw now only to 2^21 x elements); the backward's partial
  reductions (transition_bwd_reduce, tbwd_d64 / d384 reduce, tg_wsum, tsx_dw, transition_lnbwd_w_reduce) with their loads batched (same
  order, same bits).
- **26** (2026-11-18, round 3 part 11, inference): tg_fused_h16 D 256 inference: both 16-row groups' LayerNorm statistics before the wait
  for the xn buffer, the first tile's first group normalized by the idle SwiGLU warps (LNA) from an x tile TMA-staged in the second expand
  stage / squeeze ring (XS0); the same bits. Training build (SAVE_BUILD) unchanged.
- **27** (2026-11-18, round 3, training): the small-M chain cells (fp32 D 384 / 768, bf16 D 768, n 2, 1-6 row tiles) train with the
  one-launch backward tg_bwd_small (persistent grid, software grid barriers: split-K gate + elementwise gate, d_xn beside dW, the LayerNorm
  backward, dgamma | dbeta), the weights read MN-major (no transposed copies) and their per-step forms made in the forward chain's LayerNorm
  launch (no tg_prep); fp32 dy as it is (TF32-truncated by the MMAs, no split): YELLOW 1.37-1.60 x tol (was 1.00-1.08).
- **28** (2026-11-18, round 3 part 14, inference): bf16 D 768 n 2 inference at 1-6 row tiles (row 37 single stream) on the CTA-pair chain
  tsx_ln -> tsx_expand2 -> tsx_squeeze2 (cta_group::2, M = 128 pair products, 3-D multi-K-block TMA boxes; fp32 sums over the whole K
  instead of the K-split partials: output within one bf16 ulp of 26 / 27).
- **29** (2026-11-18, round 3, training part 3): tg_bwd_small: barrier arrivals as gpu-scope release atomics, the proxy fences only at the
  barrier whose data is TMA-loaded next, the gate elementwise with two vectors per load round (no re-reads of unused slabs), the LayerNorm
  phase on several warps per row at D 768 / <= 2 rows per CTA (dx bits change: row sums in part order), measured phase-2 / gate plans for
  bf16 [512-768, 768] (SB_PLAN_TUNED, SB_GATE_TUNED).
- **31** (2026-11-18, round 3, training part 4): the training forward (D 128) and the two-role backwards (D 64, D 128) launched as
  programmatic dependents (griddepcontrol.wait at the forward's entry and after the backward's prologue; same bits), the D 128 n 2 reduce
  too; D 128 n 4 backward with 8 weight-role replicas up to 128 row tiles (dW partial sums regrouped).
- **32** (2026-11-18, round 3 part 16, inference; merged into 34 with training 33): tsx_ln (the small-M / pair chains' LayerNorm, bf16 and
  the fp16 inference build) loads gamma / beta before griddepcontrol.wait instead of after the row statistics (one dependent DRAM round
  trip off the chain's first launch; bitwise identical): fine device time of row 37 master [1, 256 / 384 / 768, 768] -0.9 / -1.2 / -1.1 us.
- **33** (2026-11-18, round 3, training part 5): the two-role backwards' gates reordered (same bits): the D 128 / D 64 weight role
  computes h / dA / dB before waiting for the previous tile's dW products (only its stores wait), the D 128 input role computes the a | b
  part of the gate (s, l, u) before waiting for dh_j.
- **36** (2026-11-18, round 3 part 17, inference): the small-M chains' K-split partials exchanged chunk-major (tsx_expand / tsx_squeeze
  -DCHM: one 512-B contiguous st.async run per warp instruction; same bits, training too) and the fp32 inference fp16 chain's squeeze on a
  CTA pair (tsx_squeeze2 -DH16, no partial exchange) at the H16_PAIR_SQ cells.
- **38** (2026-11-18, round 3 part 18, inference): bf16 inference at D 768 n 2 7-12 row tiles, D 384 n 2 16 tiles and D 384 n 4 8-12
  tiles (rows 37 / 35 / 36 L 1024-2048) on the small-M chain (fused_small_sm100a.INFER_CELLS: tsx_ln -> K-split tsx_expand -> the squeeze
  on a CTA pair, tsx_squeeze2 bf16 NB 128 / 64) instead of the generic kernels with the cuBLAS squeeze.
- **40** (2026-11-18, round 3 part 19, inference): bf16 inference at D 768 n 2 13-16 row tiles and D 384 n 4 13-31 tiles (rows 37 / 36
  L 2048-3968, ragged rows too) on the small-M chain with the PERSISTENT pair expand (tsx_expand2p.cu: M = 256 pair products, resident
  weight panels, 72 pairs looping over 256-row blocks, double-buffered accumulators) and the cuBLAS squeeze onto the x copy the LayerNorm
  launch writes (fused_small_sm100a.PEX), instead of the generic kernels.
- **42** (2026-11-18, round 3 part 20, inference): the fp32 inference forward tg_fused_h16 (rows 27 / 29 float32): SwiGLU sigmoid as
  0.5 tanh.approx(z / 2) + 0.5 (one MUFU op a unit; HSIG 1, the bf16 kernels' form), and a CTA's last tile takes its residual from a TMA
  copy into the idle weight ring and writes y by TMA stores (RXT; the same bits); a reconverging __syncwarp before the final barrier.
  Random weights vs fp64: rms 3.652e-4 / 3.880e-4 at [16 384, 256] / [65 536, 128] n 2 (was 3.652e-4 / 3.879e-4); 4-10 % faster at every
  row count. The training build (SAVE_BUILD) keeps its sigmoid and epilogue.
- **43** (2026-11-18, S90, training): fp32 training: D >= 256 keeps a, b from the TF32 forward (GATE_AB; D 256 leaves the fp16 forward)
  and D 128 / 512 take d_xn from cuBLAS (fused_generic_sm100a._AB_F32_MIN_D, _DXN_CUBLAS_F32): D 512 n 2 step -22 to -31 %, D 256 -4 to
  -7 %, D 128 -2 to -4 %. bf16 two-role backward: tile-dependent weight-role replicas (D 128 n 2 15 / 16 above 128 / 2048 tiles, D 128 n 4
  10 from 3200 tiles, D 64 n 4 19): D 128 n 2 [262 144 .. 589 824] -5 to -9 %, n 4 [589 824] -3 %, D 64 n 4 -2 to -3 %; dx / y
  bit-identical, dW regrouped (GREEN). Grads bit-identical to 42 except D 256 >= 65 536 rows (forward on TF32 instead of fp16);
  deterministic.
- **45** (2026-11-18, S90 part 5, training): the D 64 two-role backward (rows 209 / 210 / 220): the DX input stage carries x (XSEP: no x
  reload behind the producer's in-order issue), n 2 on one gate warpgroup + two LayerNorm-backward epilogues on alternate tiles, a
  double-buffered d_xn accumulator and three tile buffers, D 64 n 2 weight-role replicas 34 from 129 tiles: [589 824, 64] n 2 step
  291 -> 242 us, [147 456] 88.1 -> 79.8, [65 536] 51.2 -> 49.2, n 4 [589 824] 387 -> 371; y / dx bit-identical, dW regrouped (GREEN),
  deterministic.
- **46** (2026-11-18, S90, inference): the D 128 n 2 inference pair forward (tr_fwd_sm100.cu) with 3 x stages and a 2-slot weight ring
  (NXS_ / NW_: the tile period is the x stage lifetime / stages), 4.59 -> 3.91 us a tile at [1 048 576, 128], bit-identical.
- **48** (2026-11-18, S90, inference): the D 256 inference forward (tfwd_d256.cu) prefetches the next tile's x into L2 a tile ahead (PF2;
  same bits, [589 824, 256] n 2 14.0 -> 13.6 us a tile, n 4 22.85 -> 22.60).
- **50** (2026-11-18, S90, inference): the D 256 inference forward (tfwd_d256.cu -DX2=1) with TWO xn buffers and no x buffer (the
  LayerNorm of tile i + 1 overlaps the expands of tile i; the residual is re-read from global memory, y written in 128-B row segments):
  [589 824, 256] n 2 13.5 -> 11.9 us a tile, n 4 24.6 -> 21.5; same bits.
- **52** (2026-11-18, S90, inference): the fp32 inference forward tg_fused_h16 at D 128 (row 27 float32, from 98 304 rows) with the y
  epilogue split over both warp groups, no staging (EP3: residual re-read from global in 128-B segments, y by row-segment stores):
  [262 144, 128] n 2 103.1 -> 91.2 us, [589 824] 223.2 -> 196.5; same bits.
- **53** (2026-11-18, S90 part 6, training; 51 in the log): the D 64 n 2 training forward with ROLES 1 (FWD_TRAIN_FLAGS): [589 824, 64]
  step 239.7 -> 227.3 us, y bit-identical; (45: the D 64 pair backward of part 5).
- **53** (S90 part 7, training): the D 256 training forward on the inference X2 build (two xn buffers, residual re-read, y from registers;
  the kernel now takes x / y as extra arguments, rstd / c1 stay the saved statistics): [98 304 / 147 456, 256] n 4 step 672 / 913 ->
  647 / 883 us, n 2 [147 456] 565 -> 532; one tile a CTA keeps the old build.
- **54** (2026-11-18, S90, inference): D 512 n 2 inference (row 33, 65 536 .. 524 288 rows) with the LayerNorm folded into the expand GEMM
  (raw x as the A operand, W gamma as B, a = rstd (x . Wp) - c1 u + v; one statistics + weight-fold launch: no xn round trip): row 33
  master -3 to -5 %.
- **56** (2026-11-18, S90, inference): the D 512 fold's statistics pass at 16 lanes a row and 8 blocks a SM (68 -> 47 us at row 33 L 512,
  88 % of the HBM peak).
- **58** (2026-11-18, S90, inference): the fused D 384 inference kernel (rows 31 / 32 from 65 536 rows) with the LayerNorm folded into the
  expand: raw x as the A operand (no apply pass), W gamma as B (prep launch), the row statistics in the SwiGLU warps and a K16 CORRECTION
  MMA per chunk ([-mean q] x [u v] bf16 hi / lo pairs) for the rank-1 terms; the SwiGLU epilogue is a = rstd acc: -3 to -9 % at 65 536
  rows and up.
- **60** (2026-11-18, S90, inference): the D 512 n 2 inference squeeze GEMM (tgemm_nd.cu -DPARTS) with the K loop per N part and a
  double-buffered 256-column accumulator: the epilogue of one part overlaps the MMAs of the next (the single whole-row accumulator left the
  tensor pipe idle ~68 us of 244 at row 33 L 512): squeeze 244 -> 235 us, row 33 master -2 to -2.5 %.
- **62** (2026-11-19, N1, inference): (1) the small-M D 384 chain (4 - 24 tiles of n 2 as far as the chain takes them (<= 16), 5 - 12 of
  n 4) with the LayerNorm folded into the expand (tsx_expand.cu -DFOLD: raw x as A, Wp = bf16(W gamma) as B and one K16 correction MMA,
  row statistics from the x tile in shared memory by the epilogue warps; Wp and the u / v images are a weight form made once per weights):
  no LayerNorm launch, device time -0.2 - -3 us (the 128-unit chunk, with its own weight ring beside the resident x tile, also covers the
  cells that used fused_small's chains: n 4 8 - 12 tiles keep its CTA-pair squeeze, n 2 13 - 16 tiles; a 7-tile n 4 and 13 - 15-tile n 2
  hole of 2 - 3 us is gone); the squeeze of 7 - 12 tiles of n 2 on the 64-column CTA pair (the old rule fell back to (32, 1) there: -0.2 -
  -0.8 us); (2) the fused D 384 inference kernel's fold prep (Wp, u / v images: a 4.5 us launch plus a zero fill in front of every call)
  cached as a weight form, so the fold now serves n 2 from 16 384 rows (was 65 536) and n 4 from 32 768: -4 - -7 %; (3) the D 512
  inference fold prep (Wp, u, v: 32 blocks of the statistics launch) cached as a weight form: the fold now serves n 2 and n 4 from 16 384
  rows (-1 - -4 % device time); (4) route_sm100a: the zero-row pad of a ragged row count only where a tuned build runs (it ran, 2 kernels /
  ~4 us in a graph, for the small-M chains and the generic kernels that need none: row 36 L 2976 26.5 -> 23.1 us).
- **66** (2026-11-19, N9, inference): the bf16 expand epilogue (tsx_expand.cu: the D 384 / D 768 small-M chains, the fold, the K-split
  cluster) on packed f32x2 pairs with the one-MUFU tanh sigmoid (0.5 tanh(a / 2) + 0.5, the TR_SIG 1 / SIGT 1 form of the other bf16
  kernels) in place of ex2 + rcp (4 MUFU ops a pair -> 2): row 36 / 37 chains -0.3 - -0.6 us device time; end-to-end error vs fp64
  unchanged to 3 digits (rms), fp32 / fp16 expands untouched.
- **67** (2026-11-22): fp32 with TF32 off (training and inference) runs on the engine's IEEE fp32 CUDA chain (kernels/ieee_f32 built for
  sm_100a, as the H100 8 / A100 7; was refused to Triton: the AF3 / Protenix diffusion-head conditioning transitions); TF32-allowed fp32
  and bf16 unchanged.

### triton:b200_sm100

- **1** (2026-11-17): fp32 with K > 128: x rounded to the TF32 grid in a launcher pass instead of inside the expand kernel
  (kernels/transition/triton/main.ROUND_X_IN_KERNEL_SM100), the TF32 weight forms cached by address (kernels/_tf32.tf32_cached by_address).
- **22** (2026-11-17, round 3 part 9, inference): fp32 inference with K > 128: the LayerNorm stores xn on the TF32 grid
  (layernorm/triton TF32_OUT, the same bits), no launcher rounding pass (one launch fewer).

- (2026-12-23, o5frozen): the D128 H100 backward without weight role when no parameter requires grad (`kernels/transition/cuda/fused_sm90a`
  `_bwd_frozen_launch`, `DW_REPL=0`); dx bit-equal, no judged case takes it: no `version` / `backend_versions` change.
