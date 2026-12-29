# Version history: `foldjet_engine.modules.token_dit`

Moved out of `src/foldjet_engine/modules/token_dit.py` (the `version` / `backend_versions` comments). Each entry: `**N** (date):
text`; an entry the source gave without a number (or without its key) is marked as such. "every subclass" / "as the base class" refer
to TokenDiTProtenix and the classes deriving from it.

## TokenDiTProtenix

### several keys
- **(unnumbered)** (2026-11-10): kits; sm_80 paths.
- **3** (key not stated; listed with the 2026-11-10 entry): transition weight casts read by captures.

### cuda:a100_sm80
- **4** (2026-11-13; with cuda:h100_sm90 3): inference skips the core's key tiles past the last attended key of a padded mask (the klen
  held with the hoisted pair bias; bitwise the same outputs; every subclass).
- **5** (2026-11-19): fp32 with TF32 off is IEEE (the AdaLN / SwiGLU GEMMs no longer force TF32; kernels/ieee_f32).
- **6** (2026-11-22): extra_pair_bias (OpenDDE's [L, L] logit bias) at inference on the sm_80 attention (was refused -> Triton).
- **7** (2026-11-23): the token pair bias hoisted per (pair, weights, mask) at inference (augattn_sm80 TOKEN_BIAS: one pair-bias pass
  per fold instead of per block and step; the bias bits are the same kernel's; ESMFold2 / Protenix / OpenDDE samplers on the A100).
  Also (2026-11-23): bf16 inference with a conditioning shared by the samples packs the block's six conditioning projections into two
  GEMMs on the distinct rows (token_cond_sm80; the LayerNorm weight folded into the bf16 weights: outputs change at bf16 rounding; A100
  only). The key is A100 only (sm_80 capability gate; the RTX 5090 kept 3 at the time).

### cuda:5090_sm120
- **2** (2026-11-19): the same as cuda:a100_sm80 5 (TF32 was forced under a caller with TF32 off).
- **3** (2026-11-22): extra_pair_bias at inference (shared sm_80 route).
- **4** (2026-11-23): the token pair bias hoisted per (pair, weights, mask) at inference (augattn_sm80 TOKEN_BIAS, as cuda:a100_sm80 7;
  every subclass).

- **(token DiT classes: Protenix 6, MiniWorld 6, Boltz2 6, RoseTTAFold3 5, Chai1 7; TokenDiTMiniWorldBiasOnly 11)** (2026-12-16): bf16
  inference at an odd multiple of 64 tokens runs at its own length (it was padded to the next multiple of 128; the bias-only block had no
  kernel there): 64-query attention cores (attn_fwd_n64_sm120.cu, pv_gate_n64_sm120.cu) and, in the bias-only block, measured gemm120
  tiles for 5 samples of those lengths. Multiples of 128 take the same kernels as before.

- **(Protenix 7, MiniWorld 7, Boltz2 7, RoseTTAFold3 6, Chai1 8)** (2026-12-16): the same for fp32 inference (the TF32 core with 64-query
  CTAs, attn_fwd_tf32_n64_sm120.cu).

### triton:a100_sm80 / triton:h100_sm90
- **2** (2026-11-11): the Triton attention core returns its bias gradient head-major on the A100 / H100 (every subclass).

### triton:b200_sm100
- **2** (2026-11-17): the Triton attention core hands its bias gradient back head-major on the B200 too (every subclass; no sum over
  A = 1, no transposing copy).

### cuda:h100_sm90
- **12** (2026-12-29): bf16 (H100): colabfold-cuda #870 short-M GEMM forms (`gemm_bf16_persist` variants 3 / 4, bit-identical to cuBLAS) for out at M <= 528 and q|k|v|g at M <= 256, inference and the training forward; training backward: the dQ and dK / dV passes as a programmatic dependent pair (cf #1217 idea). Bitwise the same outputs.
- **2** (2026-11-12): bf16 inference folds the conditioning into one grouped GEMM (CondFold), 128 x 128 SwiGLU tiles at small M, PDL row
- **11** (2026-12-28): the attention backward cores on persistent CTAs without atomics (`attn_dqb`, `attn_dkv`), with the q / k norm backward in
  their epilogues where it wins; 16 rows per partial-sum block, x1 recomputed instead of saved, the backward GEMMs write into dG; cuBLASLt
  algorithms chosen by a probe; the 1-sample pair bias on the new AttentionPairBias rows; static fp32 inputs no longer refresh on an unjoined
  side stream. Training is not bitwise the previous kernels; the fp64 error is at most 1.02x. Also TokenDiTMiniWorld.
  passes (outputs change: fp32 tables; every subclass).
- **3** (2026-11-13; with cuda:a100_sm80 4): inference skips the core's key tiles past the last attended key of a padded mask (the klen
  held with the hoisted pair bias; bitwise the same outputs; every subclass).
- **4** (2026-11-18): training with the conditioning shared by the samples (stride-0 expand, default options): the conditioning GEMMs on
  L rows, dG / dGg summed over the samples first (outputs change in summation order; TokenDiTMiniWorld inherits it, the variant classes
  keep their own entries).
- **5** (2026-11-18): the bf16 pair bias on the AttentionPairBias tensor-core kernels -- training at 128 / 256 / 512 pair channels (fwd +
  bwd one pass, bf16 mma, fp32 dbias) and the hoisted bias of a 256 / 512-wide pair at inference (outputs change at bf16 rounding;
  every subclass).
- **6** (2026-11-19): the bf16 default-option training block keeps no fp32 copy of the input and the forward keeps h (byte reductions:
  outputs and gradients bit-identical to 5; TokenDiTMiniWorld inherits it; the variant classes keep their own entries).
- **8** (2026-12-15): fp32 inference on the native 64-row tiles (gemm_swiglu_m64_sm90 expand, gemm_tf32_m64_sm90 squeeze at the one-wave sizes, the 64-row attention core with K / V cluster multicast, the H100 side-stream fork; FOLDJET_ENGINE_TOKEN_NATIVE64): results change at TF32 rounding (h rounded RNA before the squeeze).
- **9** (2026-12-15): fp32 inference: the squeeze (N 768, K 1536) at M 2880..4160 on the 128-row TF32 tile (gemm_tf32_sk_sm90: two warpgroups x 64 rows, 192 columns) reading the native expand's TF32-rounded h as it is (outputs change at fp32 accumulation order; every subclass with the native expand except Boltz-2).
- **10** (2026-12-16): inference, same kernels' bits: fp32 (default options, 128-wide pair, four or more samples) issues the v^T GEMM on the chain from L 576, beside the pair pass instead of behind it (FOLDJET_ENGINE_TOKEN_H100_VT_MAIN); bf16: the 64-unit SwiGLU tiles read the token pack's 128-unit rows (`pack128`; was a re-tiled weight copy of 9.5 us at the lengths that pick them). TokenDiTMiniWorld inherits it.
- **9** (2026-12-22; Boltz2 10, RoseTTAFold3 9, Chai-1 9; 8 = the ex2 + rcp sigmoid): bf16 and fp32 inference at L a multiple of 64 (was 128): the
  gated cores (`attn_inf`, the TF32 `attn_tf32_inf`) and the SwiGLU GEMM run their 128-row tiles with a masked last tile of 64 rows (the
  cores skip the stores past the sample and clamp the bias rows they read, the GEMM's loads zero-fill and its stores clip). L % 128 == 0
  calls are bit-identical to 8.

### cuda:b200_sm100
- **1** (2026-11-16): the B200 (sm_100a) fused inference / training blocks (kernels/integrations/token_dit*.py: their sm_100a paths, the
  default options, cond 384 / pair 128).
- **2** (2026-11-17): training serves RoseTTAFold3 (the flat q / k LayerNorm as copies, q unscaled for the B200 cores) and Chai-1 fp32
  (the fp32 cond as the identity AdaLN's raw copy); inference serves FoldJet R18's B > 1 trunk_seeds (one B = 1 step per fold, a
  multi-entry pair-bias cache).
- **3** (2026-11-17, round 3 -- B200 against the H100): inference at L a multiple of 128 on ``token_inference`` with the B200 cores for
  every block (the default options too: the folded conditioning, the one-launch bf16 weight pack ``bo_pack_sm100``, the query-tile-pair
  core for one sample, R18 folds in one call, the sm_100a SwiGLU GEMM from 3840 rows, the wide bf16 pair on ``apb.pair_bias``, fp32 the
  one-pass pair bias; the model options keep their folded-conditioning operands with the static pack); training on the native row
  kernels (pack / cond prep / cond backward / final gradients, 8 vectors a thread on sm_100; the model options through the native pack,
  Boltz-2 through the native final gradients), no padded sample at A = 1 (bf16: the -DQPAIR forward; fp32: the TF32 cores' own odd A),
  bf16 the one-pass pair bias (``apb`` ``pair_bias_fwd_stats``) and its one-pass backward, small weight-gradient GEMMs unsplit, the
  partial sums as gemv.
- **4** (2026-11-17, round 3 part 2): training bitwise repeatable run to run (attn_dkv -DDET, attn_dqb -DDQPART -DDQDET, attn_dqb_tf32
  -DDBPART: partial slices added in a fixed order; the cond-LN weight gradients in block order), the B200 row kernels in their own
  sm_100a translation unit (token_dit_train_rows_sm100.cu; the shared source is origin/main's), captured steps with side streams
  (inference: the pair pass and fp32 v^T beside the chain; training: the gate GEMM and the pair pass forward, the weight-gradient GEMMs
  and the pair backward -- bf16 pair 128 on AttentionPairBias's one-pass pair_bias_bwd -- beside the chain).
- **5** (2026-11-17, round 3 part 3): training weight gradients straight into their leaves and the rest of the final gradients beside
  the chain (final_lnw100 / final_reduce100 / final_rest100; the option models through _rest_b200), the conditioning prep beside the
  weight pack; inference R18 folds in one core launch (attn_inf -DFOLDARG) with one batched pair pass, fp32 the gates' GEMM beside the
  chain and the pair pass issued after the conditioning GEMMs (v^T on the chain from L 256), one-sample fp32 on attn_inf_tf32 -DQPAIR.
- **20** (2026-11-17, round 3 part 6): bf16 training up to 256 rows makes dchat = dG Wn in ONE split-K cluster launch (tdt_epi_sm100,
  the partial tiles summed in rank order: deterministic) instead of cuBLAS split K + its reduce kernel; fp32 inference with several
  samples places the v^T GEMM by measured rule (on the chain at L 128 with a shared conditioning or no gating query, on a stream of its
  own at L 256 with a shared conditioning; the same bits); every subclass.
- **21** (2026-11-17, round 3 part 7): bf16 training: attn_dqb on a side stream beside attn_dkv, and at one sample attn_dkv reads the
  bias as stored (-DBIASNT, no bias_transpose launch; the same bits; every subclass).
- **22** (2026-11-18, round 3 part 8): fp32 inference with several samples: ONE q | k | v | g GEMM and the TF32 core reading v MN-major
  from its columns (attn_inf_tf32 -DVMN; no v^T GEMM, q | k | v rounded in one pass); the parallel blocks (RoseTTAFold3, Chai-1) run
  the transition on a stream of its own beside the attention inside a capture (every subclass).
- **23** (2026-11-18, round 3 part 9): fp32 inference with several samples at L 128 (d 768): the up-gate expand (Boltz-2) as a CTA-pair
  TF32 GEMM with silu(a) b u in its epilogue (pair32 / tdt_pair32_sm100.cu; [a | b | u] never reaches HBM, its input rounded to TF32),
  and with a conditioning per sample the q | k | v | g GEMM on the pair kernel with the TF32 rounding of q | k | v in its epilogue (no
  rna pass); every subclass.
- **24** (2026-11-18, round 3 part 10): training -- attn_dkv reads the shared bias as stored at every sample count (-DBIASNT; no
  bias_transpose launch at S > 1, the same values) and both to_scale weight gradients on side stream 0 after dWo instead of at the end
  of side stream 2 (every subclass).
- **25** (2026-11-22): extra_pair_bias (OpenDDE's [L, L] logit bias) at inference on the B200 composed runner / token_inference (added
  to the hoisted bias planes in fp32; was refused -> Triton); everything else unchanged.
- **26** (2026-11-24): bf16 inference without the side-stream fork of the pair pass (FOLDJET_ENGINE_TOKEN_B200_BF16_FORK default 0:
  several shapes' sampler graphs in one process gave non-finite output); same kernels and bits, captured-step timing changes.

## TokenDiTMiniWorld

### cuda:a100_sm80
- **4** (2026-11-11): A100 on the token DiT's sm_80 attention (augattn_sm80, the per-head q / k RMSNorm inside it) and the sm_80
  transition; was the general composition with a materialised-score attention (a100_families.token).
- **5** (2026-11-13): as the base class (the key-tile skip).
- **6** (2026-11-19): as the base class (IEEE fp32 with TF32 off).
- **7** (2026-11-22): as the base class (extra_pair_bias at inference).
- **8** (2026-11-23): as the base class (the hoisted token pair bias).

### cuda:5090_sm120
- **4** (2026-11-23): as the base class (the hoisted token pair bias).

## TokenDiTBoltz2

### cuda:h100_sm90
- **12** (2026-12-29): as TokenDiTProtenix 12.
- **(unnumbered)** (2026-11-10): H100 bf16 / fp32 inference with a conditioning per sample in one call (was one kernel call per sample).
- **10** (2026-12-28): as TokenDiTProtenix 11.
- **3** (2026-11-10): H100 fp32 training / inference bias made key-permuted by the pair LayerNorm (no gathers), the pair passed as a
  view.
- **4** (2026-11-10): H100 on the one token DiT algorithm (TokenDiTProtenix's cuda route with this block's options), eval and train.
- **5** (2026-11-12): bf16 inference on the folded, grouped conditioning GEMM (TokenDiTProtenix cuda:h100_sm90 2); Boltz-2: the up-gate
  transition in the SwiGLU GEMM's epilogue.
- **6** (2026-11-13): as the base class (the key-tile skip).
- **7** (2026-11-18): as TokenDiTProtenix 5 (the pair bias on the AttentionPairBias kernels).
- **9** (2026-12-15): fp32 inference on the native 64-row tiles (gemm_swiglu_m64_sm90 expand, gemm_tf32_m64_sm90 squeeze at the one-wave sizes, the 64-row attention core with K / V cluster multicast, the H100 side-stream fork; FOLDJET_ENGINE_TOKEN_NATIVE64): results change at TF32 rounding (h rounded RNA before the squeeze).

### cuda:a100_sm80
- **5**: unchanged by 2026-11-22 (this block refuses extra_pair_bias on the sm_80 cards, as before).

### cuda:5090_sm120
- **3** (2026-11-23): inference runs the up-gate transition on the sm_80 transition kernels (AdaLN rows, one [a | b | u] GEMM, silu(a)
  b u in one row pass, cached bf16 weights) instead of the module's own statements (per-call weight casts).
- **4** (2026-11-23): the hoisted token pair bias (as the base class).

## TokenDiTRoseTTAFold3

### cuda:h100_sm90
- **13** (2026-12-29): as TokenDiTProtenix 12.
- **(unnumbered)** (2026-11-10): H100 bf16 / fp32 inference with a conditioning per sample in one call (was one kernel call per sample).
- **12** (2026-12-28): as TokenDiTProtenix 11.
- **3** (2026-11-10): H100 fp32 training / inference bias made key-permuted by the pair LayerNorm (no gathers), the pair passed as a
  view.
- **4** (2026-11-10): H100 on the one token DiT algorithm (TokenDiTProtenix's cuda route with this block's options), eval and train.
- **5** (2026-11-12): bf16 inference on the folded, grouped conditioning GEMM (TokenDiTProtenix cuda:h100_sm90 2); Boltz-2: the up-gate
  transition in the SwiGLU GEMM's epilogue.
- **6** (2026-11-13): as the base class (the key-tile skip).
- **7** (2026-11-18): as TokenDiTProtenix 5 (the pair bias on the AttentionPairBias kernels).
- **9** (2026-12-15): fp32 inference on the native 64-row tiles (gemm_swiglu_m64_sm90 expand, gemm_tf32_m64_sm90 squeeze at the one-wave sizes, the 64-row attention core with K / V cluster multicast, the H100 side-stream fork; FOLDJET_ENGINE_TOKEN_NATIVE64): results change at TF32 rounding (h rounded RNA before the squeeze).
- **10** (2026-12-15): fp32 inference: the squeeze (N 768, K 1536) at M 2880..4160 on the 128-row TF32 tile (gemm_tf32_sk_sm90: two warpgroups x 64 rows, 192 columns) reading the native expand's TF32-rounded h as it is (outputs change at fp32 accumulation order; as TokenDiTProtenix 9).
- **11** (2026-12-16): bf16 inference: the 64-unit SwiGLU tiles read the token pack's 128-unit rows (as TokenDiTProtenix 10; the same bits).

### cuda:a100_sm80
- **5**: unchanged by 2026-11-22 (this block refuses extra_pair_bias on the sm_80 cards, as before).

### cuda:5090_sm120
- **3** (2026-11-23): the hoisted token pair bias (as the base class).

## TokenDiTChai1

### cuda:h100_sm90
- **13** (2026-12-29): as TokenDiTProtenix 12.
- **(unnumbered)** (2026-11-10): H100 bf16 / fp32 inference with a conditioning per sample in one call (was one kernel call per sample).
- **12** (2026-12-28): as TokenDiTProtenix 11.
- **3** (2026-11-10): H100 fp32 training / inference bias made key-permuted by the pair LayerNorm (no gathers), the pair passed as a
  view.
- **4** (2026-11-10): H100 on the one token DiT algorithm (TokenDiTProtenix's cuda route with this block's options), eval and train.
- **5** (2026-11-12): bf16 inference on the folded, grouped conditioning GEMM (TokenDiTProtenix cuda:h100_sm90 2); Boltz-2: the up-gate
  transition in the SwiGLU GEMM's epilogue.
- **6** (2026-11-13): as the base class (the key-tile skip).
- **7** (2026-11-18): as TokenDiTProtenix 5 (the pair bias on the AttentionPairBias kernels).
- **9** (2026-12-15): fp32 inference on the native 64-row tiles (gemm_swiglu_m64_sm90 expand, gemm_tf32_m64_sm90 squeeze at the one-wave sizes, the 64-row attention core with K / V cluster multicast, the H100 side-stream fork; FOLDJET_ENGINE_TOKEN_NATIVE64): results change at TF32 rounding (h rounded RNA before the squeeze).
- **10** (2026-12-15): fp32 inference: the squeeze (N 768, K 1536) at M 2880..4160 on the 128-row TF32 tile (gemm_tf32_sk_sm90: two warpgroups x 64 rows, 192 columns) reading the native expand's TF32-rounded h as it is (outputs change at fp32 accumulation order; as TokenDiTProtenix 9).
- **11** (2026-12-16): bf16 inference: the 64-unit SwiGLU tiles read the token pack's 128-unit rows (as TokenDiTProtenix 10; the same bits).

### cuda:a100_sm80
- **6** (2026-11-19): the fp32 call no longer reaches ln_cond of the identity AdaLN (gates refused it).
- **7** (2026-11-19): the identity AdaLN (attention part) and the transition with it run on the sm_80 row kernels (adaln_epi /
  adaln_bwd_x identity form + cuBLAS), forward and backward.

### cuda:5090_sm120
- **3** (2026-11-19): the same as cuda:a100_sm80 6.
- **4** (2026-11-19): as cuda:a100_sm80 7 (the identity AdaLN on the sm_80 sources built for sm_120a).
- **5** (2026-11-23): the hoisted token pair bias (as the base class).

### cuda:b200_sm100
- **6** (2026-11-17, round 3 part 4): fp32 inference writes the gate columns (no gating query: zero rows, bias +1e4 in the static pack)
  with the q | k GEMM -- no strided fill / bias copy per call.
- **20 / 21 / 22 / 23 / 24**: as the base class (round 3 part 6 / 7 / 8 / 9 / 10).
- **25**: as the base class (extra_pair_bias at inference).
- **26**: as the base class (the bf16 fork off).

## TokenDiTMiniWorldBiasOnly

### triton (2026-12-29)

- **2** (all cards without a key of their own; per-card triton keys +1): the Triton LayerNorm statistics (`layernorm_linear/triton/stats`, `te_style`, `adaln/triton` inference / training / ln_strided, `layernorm/triton/transpose`) sum x minus the first tile's mean (variance clamped at 0), single-tile rows exact two-pass (colabfold-cuda da15199c; GREEN vs fp64 on large-mean rows that were NaN or wrong; bits change on every row). H100 launch tables re-pretuned.

### `version`
- **3** (2026-11-19, user rule; recorded with cuda:h100_sm90 5): the module `version` 3 is the PyTorch reference and the Triton kernels
  doing the same (exact fp32 pair-bias logits and softmax).

### several keys
- **(unnumbered)** (2026-11-10): sm_80 paths.

### cuda:h100_sm90
- **2** (2026-11-12): the inference pair-bias hoist (runner.hoist) in one pass for a 256-wide bf16 pair, and on the TF32 tensor-core
  kernel (3 terms) for a 128-wide fp32 pair.
- **3** (2026-11-12): pair_bias_all on H100 is the fused hoist (head-major contiguous biases, as engine 2.4.4): the inference block no
  longer copies a permuted bias view per call (L 768 24-block stack 9.8 -> ~3.8 ms).
- **4** (2026-11-13; with cuda:a100_sm80 4): inference: the P v core skips the key blocks past the mask's last attended key (P = 0
  there; the core reads the mask, kernels._key_len; bitwise the same outputs) -- A100 bf16 / fp32, H100 fp32 (pvx32; the bf16 pvx
  unchanged).
- **5** (2026-11-19, USER RULE): the same on the H100: LN0(pair) and W*gamma in fp32, exact fp32 logits (cuBLAS fp32 FMA, TF32 off) and
  softmax, the P the fused block reads rounded to bf16 only afterwards; hoist and non-hoist, inference and training, the bias gradient
  dbias = P (dP - D) in fp32 (exact row sums).
- **6** (2026-11-20, speed of the exact fp32 path, same accuracy standard): the logits LN0(pair) W'^T of one block in one fused pass
  (fp32 FMA, the dot products in channel order: 2-3 ulp off the cuBLAS summation order, the same distance from fp64), the non-hoisted
  backward reads the saved fp32 logits (no recompute), the one-pass fp32 hoist backward of a block (d LN0, LN0 backward, dW' without
  d LN0 / Y in memory) and the one-pass softmax-gradient epilogue (P, D = sum P dP, P (dP - D)); bf16 / fp32 train grads differ from 5 by
  fp32 rounding noise (1e-4 .. 1e-3 relative).
- **7** (2026-11-20, speed of the exact fp32 EVAL hoist, same accuracy standard): runner.hoist (inference) and the multi-block /
  256-wide pair_bias_all forward take the logits of a block in ONE pass over the pair rows (hoist.logits_tc, bias_only_dit_f32_rows.cu
  logits_tc_k: LN0 in fp32 on chip, TF32 mma with the split fp32 operands, all four hi / lo products, a fresh partial per k-step added in
  fp32; max-abs logits error 0.34 .. 0.51 x the cuBLAS fp32 GEMM's against fp64 on the huge / extreme / wide repro, max-row TV of P <=
  0.95 x) in place of the fp32 LN0 rows in memory + the FMA GEMM; logits bits differ from 6.
- **8** (2026-11-20, speed of the exact fp32 TRAINING path, same accuracy standard): the hoist backward of a block (16 heads, 128 / 256
  channels) in ONE pass on error-compensated TF32 mma (hoist.hoist_bwd_tc, bias_only_dit_f32_rows.cu hoist_bwd_tc_k: d LN0 = dbias^T W',
  the LN0 backward and dW' = dbias Y, four-term hi / lo split, fp32 partials added in round-to-nearest; dW' error 0.2 .. 0.4 x the FMA
  path's against fp64, dx as before) in place of the FMA kernels / cuBLAS fp32 GEMMs, and the 128 / 256-wide training forward on
  logits_tc (pair_logits); gradient bits differ from 7 by fp32 rounding noise.
- **9** (2026-11-20, inference length): L > 3072 up to 8192 (the softmax rows run two passes past the 3072 keys a warp holds in
  registers; pv_cta / pv_cta_tf32 bound 3072 -> 8192; a call past 3072 must fit the device memory, else a refusal) and the bf16 hoist
  takes softmax_rows past 1024 (softmax_t held 1024: bf16 / master inference at 1024 < L <= 3072 raised); L <= 3072 outputs
  bit-identical (fp32; bf16 at L <= 1024), logits and softmax stay fp32.
- **10** (2026-12-07, inference range): B > 1 folds ([A, B, L, 768], pair / bias / mask per fold or shared) as one B == 1 call
  per fold (bias_only_dit.serves_folds / update); the P cache keeps up to 8 pairs per runner. B == 1 calls unchanged; each fold equals
  its own B == 1 call bitwise.

### cuda:a100_sm80
- **3** (2026-11-12): the generic sm_80 pair-bias backward (pair_bias_gen_bwd: padded W' pitch, next row prefetched; same values) 2.1x
  faster.
- **4** (2026-11-13; with cuda:h100_sm90 4): inference: the P v core skips the key blocks past the mask's last attended key (see
  cuda:h100_sm90 4).
- **5** (2026-11-19, USER RULE; with cuda:5090_sm120 6): the pair-bias logits LN(pair) Wf^T and their softmax are fp32 for bf16 / master
  too (the generic pair-bias kernel writes fp32 logits, the row kernels read fp32 and write the bf16 P the core reads; was: bf16 logits,
  resolution 32 .. 1024 at logits of 1e3 .. 2e5); the training backward keeps dbias fp32 (the bias-gradient core writes fp32, D' = sum_j
  P dP from the same dP, so the row sums of dbias are 0).
- **6** (2026-11-20, speed of the exact fp32 path; with cuda:5090_sm120 7): the training pair-bias backward (d_pair 128 / 256) on TF32
  tensor cores in one pass (pair_bias_gen_bwd_tc3: the pair gradient and, for an fp32 pair, dW' in 3xTF32; bf16 pair: dW' in 1xTF32 on
  the rounded xh), two CTAs an SM; was the fp32-FFMA pair_bias_gen_bwd; gradients differ by fp32 / TF32 rounding noise.

### cuda:5090_sm120
- **1**: the sm_120a build of the sm_80 path.
- **2** (2026-11-13): bf16 inference GEMMs on cuBLASLt at the measured row counts, the pair bias + softmax on a side stream beside the
  [v | g] / gate GEMMs, inference compositions without packed weights below 1024 rows.
- **3** (2026-11-14): the inference block on gemm120 with the AdaLN / SwiGLU / residual-gate epilogues fused (bf16; fp32 on TF32 rounded
  to nearest), the training forward's [v | g] / gate / out GEMMs on gemm120.
- **4** (2026-11-13): the fp32 inference block (cuBLASLt TF32 GEMMs with measured configurations, the cond-only GEMMs as one strided
  batch, the pair bias + softmax in one pass, the residual gate + AdaLN in one row pass); bf16 / master training: the AdaLN inside the
  attention's Function (the residual and cond gradients summed in its row passes).
- **5** (2026-11-14): bf16 / master training -- the transition on its own Function with dh = dz Ws and the SwiGLU backward in one
  gemm120 (dh unrounded), the backward GEMMs on cuBLASLt with measured configurations at the S48 L768 rows, the d_pair 256 pair-bias
  backward on 8-element tiles; fp32 training too: the measured TF32 GEMM configurations at the S48 L128 rows, dh + SwiGLU backward in
  one gemm120 (TF32), the attention's bias gradient at L 128 (S >= 8) as one batched GEMM in place of the 16-CTA core.
- **6** (2026-11-19, USER RULE): as cuda:a100_sm80 5 (fp32 pair-bias logits and softmax).
- **7** (2026-11-20): as cuda:a100_sm80 6 (the training pair-bias backward on TF32 tensor cores).
- **8** (2026-11-24, release 3.0.10 prep): the 5090 inference outputs differ from 3.0.9 (bytes; error vs fp64 unchanged, e.g. L384 fp32
  max 1.735e-3 -> 1.729e-3, rel-rms 2.078e-4 both) since origin/main 588e87b9d / 4d9003870 (sm_80 token attention: out-projection casts
  of fp32 masters cached), which also runs on sm_120; tokens re-issued.

### cuda:b200_sm100
- **1** (2026-11-16): the B200 (sm_100a) paths of kernels/integrations/bias_only_dit*.py (inference: cond 384 / 768, pair 128 / 256;
  training: cond 384 / pair 128, fp32 also cond 768 / pair 256).
- **2** (2026-11-17): bf16 training at cond 768 / pair 256 on the per-step backward (rows 105-107 master served); inference: the
  runner's weight pack in one launch (bo_pack_sm100.cu, the same values; was ~40 torch kernels per captured replay).
- **3** (2026-11-17, round 3: B200 >= 1.5x H100 on every case): inference -- the pack makes only what the three-kernel step reads (the
  tail forms of the step's cluster), the one-block conditioning table in one pass after its GEMMs (bo_tab_sm100.cu), the pair hoist in
  one pass at pair 128 too (bf16) / on tensor cores (fp32), and inside a CUDA-graph capture the pair part, the step's weights and the
  conditioning LayerNorm on side streams (bias_only_dit/cuda/side.py); training -- the pair part (forward and backward) on a side stream
  inside a capture, the backward tail as its seven launches, bo_wgrad's fp32 outputs through shared-memory staging, the fp32 backward at
  <= 1024 rows on plain GEMMs.
- **4** (2026-11-21, USER RULE 2026-11-19 on the B200): the pair-bias logits LN0(pair) W' and their softmax are exact fp32 for bf16 /
  master too (every output of rows 104-107 changes): the hoist's fp32 LN0 rows + fp32 logits + fp32 softmax in place of the bf16
  one-pass pair bias (kernels _B200_HOIST1 / _B200_HOIST_TC are gone), the logits on the tensor-core kernels of the H100 path (TF32
  split, tests/gpu/test_bias_only_fp32_logits.py: error 0.4-0.5x the FMA GEMM's against fp64) and, for bf16 rows, a tcgen05 kernel
  (bo_logits_sm100.cu).
