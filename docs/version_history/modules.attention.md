# Version history: `foldjet_engine.modules.attention`

Moved out of the source comments of `src/foldjet_engine/modules/attention.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`.

## AttentionPairBias

### version

- **(no number)** (2026-11-10): kits; sm_80 paths.
- **3**: inference packs read by captures.

### anthropic

- **2**: current value (no dated entry recorded).

### triton:a100_sm80 / triton:h100_sm90

- **2** (2026-11-11): the Triton core returns dbias head-major on the A100 / H100.

### cuda:a100_sm80

- **4** (2026-11-11): B > 1 served (one step per batch row, FoldJet 5I28 confidence head).
- **5** (2026-11-12): the composed fp32 path's pair backward is one TF32 tensor-core launch for the batch (pair_bias_gen_bwd_tc).
- **6** (2026-11-12): the generic sm_80 pair-bias backward (pair_bias_gen_bwd, bf16 pairs) 1.4-2.1x faster, the same values.
- **7** (2026-11-12): inference at L % 128 != 0 runs padded to a multiple of 128 (FoldJet OpenDDE n = 12: 2976).
- **8** (2026-11-13): inference skips what a padded key mask makes dead (bitwise the same outputs): the core's key tiles past each row's
  last attended key (kernels._key_len; H100 attn_inf / attn_tf32_inf, A100 the fused step's and the composed path's sm_80 core) and the
  pair-bias tiles whose keys are all masked (written as the mask value without reading the pair).
- **9** (2026-11-19; cuda:5090_sm120 4): the fp32 GEMMs of the fused update follow the caller's TF32 setting (IEEE fp32: the engine's own
  GEMM, kernels/ieee_f32).

### cuda:h100_sm90

- **10** (2026-12-29): training at L <= 384: the dQ and dK / dV backward passes as a programmatic dependent pair (cf #1217 idea; bitwise the same).

- **8** (2026-12-28): the row kernels fork the pair pass and share one launch (inference and training faster; two gradients differ in the last
  bits); fp32 training joins its side streams also when the caller runs on one of them (joins were skipped: failed captures or wrong gradients).
- **2** (2026-11-11): B > 1 served (one step per batch row, FoldJet 5I28 confidence head).
- **3** (2026-11-12): inference at L % 128 != 0 runs padded to a multiple of 128 (FoldJet OpenDDE n = 12: 2976).
- **4** (2026-11-12): bf16 inference at B > 1 runs the batch rows together, one launch per stage (5 launches per chunk of rows instead of
  5 per row; the per-row values bit for bit): engine 2.4.4 parity at L 128 for the confidence head's S = 5 / 8.
- **5** (2026-11-13): inference skips what a padded key mask makes dead (as cuda:a100_sm80 8).
- **6** (2026-11-20): the fp32 TF32 training backward's gate / dO / dd glue in one kernel (eight launches before; dd summed in order,
  agrees to fp32 rounding).
- **8** (2026-12-23, k1triattn): training at L % 128 != 0 on the H100 (design bucket 64: L 192 / 320 / ...): the call pads single / pair / mask to the next multiple of 128 with differentiable pad / cut ops (the pad keys masked) instead of being refused (the Triton fallback cost about 40 ms of copy / fill kernels on the Mosaic step); inference unchanged

### cuda:5090_sm120

- **2** (2026-11-12): the pair-bias backwards fit 99 KB on sm_120a (TF32 tensor-core kernel at 2 stages, d_pair 512 x 16 / 24 heads on
  the one-pass kernel with 8-element tiles).
- **3** (2026-11-13, main merge): the padded L % 128 inference and batched B > 1 paths above on the sm_120a build.
- **4** (2026-11-19): as cuda:a100_sm80 9 (fp32 GEMMs of the fused update follow the caller's TF32 setting).
- **6** (2026-12-16): bf16 inference of the composed path (d_pair >= 256, gate_bias, extra_pair_bias) at the odd multiples of 64 runs
  unpadded: the pair pass at L and 64-query cores (`attn_fwd_n64_sm120.cu`). L 192 / d_pair 384 / S 5: 0.325 -> 0.225 ms, length cliff
  1.17-1.27 -> <= 1.02.
- **7** (2026-12-16): the same for fp32 inference (the TF32 core with 64-query CTAs, `attn_fwd_tf32_n64_sm120.cu`); length cliff
  1.02-1.16 -> <= 1.01.

### cuda:b200_sm100

- **1** (2026-11-16): B200 (sm_100a): bf16 / master inference and training on the sm_100a path of attention_pair_bias_b200.py; fp32
  inference on the B200 TF32 gated core (attn_inf_tf32 built per head layout); fp32 training refused.
- **2** (2026-11-17): fp32 inference: the TF32 core reads the pair pass's key order itself (-DKPERM=1: no k / v gathers), the row-wise
  stages batched over B, the inference packs in one launch; fp32 L 128 served (was refused: slower than triton).
- **3** (2026-11-17, round 3): bf16 / master: no weight casts (fp32 masters into prep_dp), the pack and LayerNorm(single) in one launch
  (prep_ln), the pack / pair pass and the independent backward stages on side streams, a wide pair's backward in one launch
  (pair_bias_bwd_wide1, was one per 128 columns); fp32: the pair pass on the TF32 tensor cores (pair_bias32_tc: inference at L >= 256
  where it is faster, training always, natural key order: no gathers), the training glue in single launches (pack2_rna, gate32,
  gate32_bwd, the packs), dq / dk / dv written into their column blocks.
- **4** (2026-11-17, round 3 continued): extra_pair_bias and the L % 128 pad on the bias planes in one launch (planes_fix: no sort /
  gather / cast launches, no padded copy of the pair), fp32 inference on three streams (the packs + pair pass, LN + the q | k | g GEMM, the
  v^T GEMM), the key-split bf16 inference core from L 512 (attn_inf -DKSPLIT=1 + ksplit_combine), the pair backward leaves 8 SMs to the
  row passes beside it (d_pair 128; wide up to L 256), fp32 training dQ bitwise repeatable (attn_dqb_tf32 -DDQPART=1 -DDET=1).
- **5** (2026-11-17, round 3 part 3): a wide bf16 pair's pair -> bias pass on tcgen05 (sm100/pair_fwd.cu: X X^T and X Wf^T per 16
  columns, row statistics from the Gram diagonal, 192 KB of pair in flight per SM, Wf formed in the kernel so inference starts it with the
  step): d_pair 384 from L 384, 256 / 512 from L 512, inference and the training forward; the key-split inference core is the -DKSPLIT=1
  build of the shared sm100/attn_inf.cu (one source).
- **6** (2026-11-17, round 3 part 4): inference (bf16 and fp32): the weight packs through param_forms(capture_reads_eager): a capture
  reads the pack its eager warm-up made, no pack launch per replay (grad off); d_pair 128 inference at L 384-640: the pair pass leaves
  8 SMs so the q | k | v | g GEMM runs under it; the tcgen05 pair pass thresholds re-measured (d_pair 384 / 512 from L 384, 256 from
  L 1024); bf16 inference: the pair pass starts when LayerNorm(single) has ended (it ran starved beside the pass); training backward: dxa
  issued before dW q|k|v|g (the head of the tail).
- **7** (2026-11-17, round 3 part 4, second half): training, d_pair 128: the pair backward on tcgen05 (sm100/pair_bwd.cu: a Wf and X^T a
  on the tensor core, the row sums of squares in the epilogue, a store warp; it leaves 32 SMs to the row passes / GEMMs at <= 16 heads and
  L <= 512, else 8); the tcgen05 pair -> bias pass reads Wf before its first tiles' loads (start-up), and serves d_pair 512 at every L,
  d_pair 384 from L 256 at 16 heads (384 at 8), d_pair 256 from L 256 in training (768 in inference).
- **8** (2026-11-17, round 3 part 5): bf16 / master training: acc_reduce + finalize in one launch (finalize_red, <= 16 heads), the gate
  backward with every lane busy at 12 heads (gate_bwd2), bias^T made by the forward beside its core (bias_transpose64, <= 16 heads or
  L <= 256: no transpose launch in the backward), the d_pair 128 pair backward with a = a_hi + a_lo (PB_SPLIT, <= 16 heads: row 148 L 128
  grad:pair 1.25 -> 1.00 x tol).
- **9** (2026-11-17, round 3 part 6): bf16 inference at d_pair 128, L <= 256: LayerNorm(single), the q | k | v | g GEMM and the pair pass
  in ONE launch (inf_front), the core after it as a programmatic dependent; training at 24 heads L > 256: attn_dkv reads the bias as
  stored (-DBIASNT=1, no transpose launch); fp32 inference 8 heads x d_pair 384 from L 512: the pair pass on tcgen05 kind::tf32
  (pair_fwd32.cu); the fp32 core keeps its -DKPERM build after the token DiT's QPAIR change (it raised AttributeError).
- **20** (2026-11-17, v20): bf16 / master training at L <= 256: the main stream's own kernels (attn_fwd2, gate_rows, gate_bwd, attn_dkv,
  qkv_bwd, ln_bwd, finalize_red) launched as programmatic dependents (same values, bitwise); the tcgen05 pair backward leaves 96 SMs at
  L 128 (partial-row count changes: same sums, another fixed order); bf16 inference: the core and its key-split combine as programmatic
  dependents, the key split from L 384 (was 512). (Part 7's PDL pair backward measured level and reverted; its fp32 one-sample key split
  for the token DiT, ksplit_combine32, kept.)
- **21** (2026-11-17): pair_bias_fwd2, the PDL row kernels as B200 copies.
- **22**: its pair loads L2 evict_first in inference from L 512.
- **23** (2026-11-18): L 128 / 256 dqb_small / dkv_small (training), small_core (inference L 256, d_pair 256 L 128).
- **24** (2026-11-18): inf_front loads before waits, one tensor-map box per GEMM tile, overlapped roles (inf_fronto_k) at L 256 / 384 for
  12 / 24 heads.
- **25** (2026-11-18): training 16 x 32 at d_single 512: no dW copies (finalize_red_nc beside the dW GEMMs, the gradients views of their
  outputs).
- **26** (2026-11-18): inference small_core fused with to_out at L 128 (16 queries a CTA, st.async o exchange; 24 heads 2 a CTA),
  core-only small_core at L 384 / 512 / 640 (128-key chunks, no key split / combine) and 32 queries a CTA at L 256.
- **27** (2026-11-18): training L 128 / 256 attention backward in one launch (small_core_bwd: gate_bwd + dkv + dqb + qkv_bwd), the pair
  backward reserve 80 (L 128) / 48 (L 256), finalize_red split into its three parts per stream (16 heads, L <= 512).
- **28** (2026-11-18): training forward -- prep_ln one wave at d_single 512 (__launch_bounds__(256, 5)), the q | k | v | g GEMM captured
  before the side pair pass (L 256-768), pair_bias_fwd2 from L 256 at 16 heads.
- **29** (2026-11-18): 24-head training (d_pair 128, L 256-768) with finalize_red in its three parts per stream, the pair backward reserve
  16 at L 256.
