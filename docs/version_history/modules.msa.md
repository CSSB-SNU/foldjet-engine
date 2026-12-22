# Version history: `foldjet_engine.modules.msa`

Moved out of the source comments of `src/foldjet_engine/modules/msa.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`.

## OuterProductMean

### version

- **4**: current value (no dated entry recorded).

### all cuda / triton keys

- **(no number)** (2026-11-10): sm_80 paths.
- **(no number)** (2026-11-11): count_offset in the triton / sm_80 kernels (FoldJet R2).
- **(no number)** (2026-11-12): their sm_120a build (RTX 5090).
- **(no version change)** (2026-11-13): inference past L 2048 forms the outer product per chunk of rows, sm80.epilogue_rows: bitwise the
  same outputs.

### triton

- **2**: current value (no dated entry recorded).

### cuda:a100_sm80

- **4** (2026-11-19): the dead-token liveness in one small kernel (torch amax 13-21 us), the Chai-1 products in one batched launch
  (bit-identical outputs); an all-live mask (probed once per mask tensor outside a capture) takes cuBLAS instead of the skip kernel.
- **5** (2026-11-20): the Chai-1 products as the eight per-group skip launches again where cuBLAS bmm / the batched launch are slower
  (deep MSA x long pair: S 1024 L >= 1536, S 2048 L >= 768, S >= 4096 L >= 640; L 2048 S 1024 37.9 -> 32.2 ms; bit-identical outputs).

### cuda:h100_sm90

- **2** (2026-11-16): AF3-order inference at depth > 4096 takes the wide TMA prologue (the native one streamed at 0.35 TB/s).
- **3** (2026-11-16): inference at depth > 4096 takes cuBLAS + the epilogue on the count table instead of the fused kernel
  (opm_train._product_route_deep).
- **4** (2026-11-18): inference cells outside the TMA table (any N >= 1024, S outside 512 / 1024 / 2048 / 4096, N 512-768 at the other
  depths) take the wide TMA prologue, not the non-TMA native one (825 us at L 1024; opm_train._h100_path; outputs differ by at most
  1 bf16 ulp from the native prologue).
- **5** (2026-11-22): training depth 384 (Boltz-2 / MiniWorld) runs unpadded (prologue backward at 4 s blocks a CTA; was padded to 512),
  the Chai-1 grouped path: weight forms in one launch, dx not cloned, one dgamma / dbeta reduction.
- **6** (2026-11-23): the Chai-1 grouped backward computes dy = dz W' inside the LayerNorm-backward pass (no [N N, 512] dy tensor).
- **7** (2026-12-07, range): a B > 1 call no H100 path takes whole (training; the Chai-1 grouped OPM, inference too) runs one
  sample at a time, each sample its B == 1 call bitwise; B == 1 and the batched composed inference unchanged. Training at a depth
  that pads to neither a TMA depth (384 / 512 / 1024 / 2048 / 4096) nor a multiple of 256 (e.g. 128, 640) pads to a multiple of 256
  (it raised the native prologue's shape check).

### cuda:5090_sm120

- **2** (2026-11-13): CUTLASS products on sm_120a (256 x 128 masked outer product from L 512, dA / dB, the Chai-1 groups), wide epilogue
  at d_pair 256.
- **3** (2026-11-13): Chai-1 on sm_120a: masked batched products, 8-warp proj / projbwd, 2-stage epilogue, split-K dW, fused dWo /
  dgamma / dbeta.
- **4** (2026-11-19): Chai-1 products at S >= 1024 to N 256 take cuBLAS (the live-token launch was 7 % slower there); the masked outer
  product takes the one-launch live-token reduction (bitwise the same outputs).
- **5** (2026-11-20): a full mask (no token masked in every MSA row: the speed measurer, unpadded batches) takes the cuBLAS product, as the
  A100 does, in place of the live-token skip kernel (L 384 rows 55 / 63: 1.93 -> 1.82, 1.72 -> 1.69 ms; the same outputs).
- **6** (2026-11-20): the masked projection epilogue takes 64-pair CTAs (two per SM; 128-pair ones left a 4th wave of two CTAs at L 256:
  0.92 -> 0.90 ms at depth 1024, same outputs).

### cuda:b200_sm100

- **1** (2026-11-16): the sm_100a kernels (kernels.integrations.opm_sm100, outer_product_mean.chai_sm100).
- **2** (2026-11-17): inference at depth <= 512 (S 384: every length; S 512: N >= 512) on the fused product + projection kernel
  (opm_sm100._fused_serves: opm_fused_infer, depth padded to 128); the unfused path pads the depth to 128 (was 256: 0.84-0.98 at S 384).
- **3** (2026-11-17, round 3): the count_offset divisor table off the prologue's bit rows (opm_norm(bits, dmin, doff); was a cuBLAS GEMM
  of the mask + clamp + add: the same fp32 values, three launches fewer); the count table on a side stream beside the product; inference
  hands the two projection biases to the prologue through the cast buffer (no cat, no fp32 copy); the cast 8 elements a thread.
- **4** (2026-11-17): inference reads the bf16 parameter forms cast once per parameter version (opm_sm100._infer_flat, as the H100
  param_forms: no cast launch per call / graph replay; L128 inference geomean 0.96); the backward's parameter gradients (and Chai-1's) in
  one cast launch (_cast_cuda.cast, as the H100 path) instead of one copy each.

## MSAPairWeightedAveraging

### version

- **2**: current value (no dated entry recorded).

### all cuda keys

- **(no number)** (2026-11-10): the BIG width (d_msa 256 / d_pair 512) on sm_80 (pwa_wide_sm80).
- **(no number)** (2026-11-12): the sm_120a build of the sm_80 paths (RTX 5090).

### cuda:a100_sm80

- **3** (2026-11-20): inference past L 2048 (pair_fwd stages the bf16 logits in the output rows when the shared-memory row does not fit;
  L <= 2048 bit-identical).

### cuda:h100_sm90

- **2** (2026-11-18, 3.0.1): wide-width training backward fuses the dropout mask + BIG dv permute (bit-identical); native builds at every
  served training shape.
- **3** (2026-11-20): inference past L 2048 up to 8192 (pair_fwd3 stages the bf16 logits in the output rows when the shared-memory row
  does not fit; L <= 2048 bit-identical).
- **4** (2026-11-22): the wide builds' key mask without the pad copy and the pair LayerNorm's zero beta made once (the bf16 weight forms
  of the inference forward cached: five fewer graph nodes a call; bit-identical outputs; r54 L128 0.98 -> 1.005 of the Triton backend).
- **5** (2026-11-23, thin-margins): the BIG width (d_msa 256 x 8 x 32) ln_vg_w on two warpgroups a CTA, one tile buffer each (the next
  tile streams in under the epilogue; was one warpgroup, no LayerNorm / epilogue overlap): r54 L128 depth 1024 471 -> 455 us (Triton 472);
  bit-identical outputs.
- **6** (2026-11-23): the BIG width gate_w / out_w read o / the residual into registers (coalesced prefetch) and take a third tile buffer.
- **7** (2026-12-07, range): B > 1 runs one sample at a time (forward and training; the kernels take one MSA stack per call);
  each sample equals its B == 1 call bitwise, B == 1 unchanged.

### cuda:5090_sm120

- **2**: inference up to the longest bf16 logit row of 99 KB (L 4080 at d_pair 128; sm80._sm120_infer_len).
- **3** (2026-11-13): CUTLASS batched GEMMs for the key contraction / dv / dw (gemm_sm120), the BIG width's projections (v head-major from
  the epilogue), 3-warp gate_out.
- **4** (2026-11-20): inference past the shared-memory logit row (L 4080 / 1840 / 2672 at d_pair 128 / 256 / 384) up to the card memory
  (8192 / 7712 / 6336; GLOB staging in the output rows); L within the old limit bit-identical; L 2048 at d_pair 256 newly served.

### cuda:b200_sm100

- **1** (2026-11-16): the sm_100a kernels (kernels.integrations.pwa_sm100).
- **2** (2026-11-17): inference runs pair_fwd on a side stream on SMs of its own beside the MSA side; wide build: one weight-cast launch,
  d_hidden 8 o / v tiles as flat 512-byte TMA rows, deeper stage rings at d_msa 64 / 8 x 8.
- **3** (2026-11-17): wide build: the LayerNorm of ln_vg_w / gate_out_w by two threads a row with the row in registers (d_msa 128 ln_vg_w
  22.6 -> 17.7 us at L128 depth 1024, gate_out_w 57.1 -> 54.1 us at L256); inference reads bf16 Wv / Wg / Wo cast once per parameter
  version (pwa_sm100._infer_weights: no cast launch per call / per graph replay).
- **4** (2026-11-17): wide build: glue_w (training backward) back to 320 threads -- version 3 had given it the LayerNorm warps too and its
  extra warps drained heads 8-11 (training hung); gate_out_w keeps the one-thread LayerNorm at d_hidden 32. Same day: the backward's seven
  parameter gradients in one cast launch (_cast_cuda.cast, as the H100 path) instead of seven copies.
- **5** (2026-11-17): training at d_msa 64 / 8 x 32 runs pair_fwd on the side stream beside ln_vg too (L128 depth 384 train step
  167.0 -> 162.0 us); the wide build's backward casts Wg / Wv / Wo in one launch (was three .to).
- **20** (2026-11-17): inference at 64 / 8 x 32 / d_pair 128, N <= 512: pair_fwd and ln_vg in ONE launch on disjoint CTAs (pwa_dual: no
  fork / join graph edges; the same bits); L128 depth 384 graph 44.9 -> 40.8 us.
- **21** (2026-11-18): inference at that width, N 128: o = w . v (tcgen05, in place over v) and the gate pass in ONE launch (pwa_ctr_gate,
  PDL dependent of pwa_dual, grid counter) instead of cuBLAS bmm + pwa_gate_out; the same bits; L128 depth 384 graph 42.8 -> 38.9 us.

## MSARowAttentionWithPairBias

- **1** (2026-12-14): AlphaFold 2 / AlphaFold-Multimer Suppl. Alg. 7, new. Backends `pytorch`, `cuda` (the sm_90a pair-bias core of
  `kernels/augmented_attention/cuda` wired by `kernels/msa_attention/cuda/h100.py`: forward and backward) and `triton`
  (`kernels/msa_attention/triton/main.py`). AlphaFold 2's additive `1e9 (mask - 1)` key mask, per MSA row; its statement order (q scaled
  after its projection, the key mask added to the raw products, the pair bias after it); gate and out-projection biases.

### cuda:h100_sm90

- **2** (2026-12-14): the wiring's own speed, same values: dQ / dK / dV come back bf16 from the kernels (`BWD_BF16=1`, which rounds the
  same fp32 accumulator the caller used to round afterwards) instead of fp32 plus three conversion passes; q is scaled in one bf16 pass
  instead of an fp32 round trip; the key mask is one `where`; `delta = rowsum(dO o)` is two kernels straight into the core's `[A, H, L]`
  layout.

## MSAColumnAttention

- **1** (2026-12-14): AlphaFold 2 / AlphaFold-Multimer Suppl. Alg. 8, new. Same backends; the `cuda` one attends over the MSA rows and
  refuses a stack below 128 rows (the core's query tile is the MSA depth).

### cuda:h100_sm90

- **2** (2026-12-14): the core's BIAS-FREE build (`BIAS_FREE=1`): with no pair bias the bias tile is not issued, not read and, in
  `attn_dkv`, not allocated (two CTAs an SM where one fit before). Values unchanged -- adding a zeroed bias was exact -- and, measured,
  times unchanged too: the tile was a TMA load overlapping the K / V stream out of an L2-resident plane. Plus the same wiring reductions
  as `MSARowAttentionWithPairBias`.
- **5** (2026-12-22, e-kaf3): a shallow MSA (<= 4 rows, a design run's two) takes the fused warp-per-(column, head) core
  (`kernels/msa_attention/col_small.py`, `cuda/col_small.cu`; one launch each way for the module's two dozen tiny statements, the
  backward recomputes the probabilities). Float64 accuracy at or below the `pytorch` backend (test_af2_shallow_msa); deeper MSAs unchanged.

## MSAColumnGlobalAttention

- **1** (2026-12-14): AlphaFold 2 / AlphaFold-Multimer Suppl. Alg. 19 (the extra-MSA stack's column attention), new. `pytorch` only: the
  attention is a matvec per (residue, head) around two cuBLAS GEMMs, so there is nothing for a kernel to fuse.

## AlphaFold 2 shallow-MSA routes (2026-12-22, e-kaf2; design runs: 1-2 MSA rows)

- `OuterProductMean`, `cuda:h100_sm90` backend 7 -> 8: new route `small_s` (`kernels/outer_product_mean/small_s.py`, `cuda/small_s.cu`) for AlphaFold 2's form
  (biased projections, `normalize_before_proj=False`, `count_offset`; d_hidden 32, d_pair 128; bf16, one stack, 1-4 MSA rows, H100). The out-projection is folded
  through the left factor (K = 32 S per pair instead of 1024; the [L, L, 1024] product is never formed); forward = one pass writing the fp32 update, backward = two
  passes over the incoming gradient (deterministic partials). `update_dtype` (default: the MSA's) asks the route for the update in the stream's dtype.
- `MSARowAttentionWithPairBias`, `cuda:h100_sm90` backend 3 -> 4: the pair bias is one fused pass (`kernels/msa_attention/pair_bias.py`: LayerNorm + head
  projection in one read of the pair, fp32 or bf16 pair; backward fused likewise, the weight gradients by a torch composition when asked) and an MSA of at most
  4 rows runs the module's own attention statements around it (the H100 core's 128-query tiles and dbias pass lose to them at these depths). `update_only`
  (all `_AF2MSAAttentionBase` modules) returns the dropped update, not `msa + update`.
