# Token DiT on H100 (sm90)

Scope: `TokenDiTProtenix` (AF3 Alg. 23: AdaLN + `AugmentedAttentionPairBias` + conditioned SwiGLU transition; selected by
`TokenDiT(model=...)` for `af3`, `openfold3`, `openfold3_preview2`, `protenix`, `protenix_v2`, `opendde`, `intellifold2`, `esmfold2`) and
`TokenDiTMiniWorld` (the same block with the per-head q / k RMSNorm, `miniworld`). Backends: `"pytorch"` (the reference), `"triton"`
(the block's own statements with only the attention core on the Triton pair-bias kernel), `"cuda"` (the fused H100 blocks below) and,
for every class but `TokenDiTMiniWorld`, the baselines `"anthropic"` (each model's release attention core, eval only) and `"cueq"`
(the pair-bias producer on cuEquivariance's `pair_repr_to_attention_bias`, the rest the module's statements). `TokenDiTBoltz2`,
`TokenDiTRoseTTAFold3` and `TokenDiTChai1` run the SAME `"cuda"` blocks with their model options
([Model options](#model-options-one-algorithm) below; [dit_variants.md](dit_variants.md)). The bias-only block (a different algorithm:
no query / key) is in [bias_only_dit.md](bias_only_dit.md); the atom DiT blocks in [local_atom_dit.md](local_atom_dit.md). A100
(sm_80): `kernels/integrations/augattn_sm80.py` + `conditioned_transition_sm80.py` (variants: `VariantTokenCuda`). Requirement rows
(`requirements_module.csv`): `token_single`, L 128-768, d_single 768 (1024 engine-own), 16 heads (12 / 24 engine-own), d_cond 384
(ESMFold2: 768), d_pair 128 / 256 (Protenix-v2) / 512 (IntelliFold2), n = 2; dtypes `float32` and `master` (bf16 activations, fp32
parameters, bf16 autocast); modes `eval` and `train`. How accuracy and speed are judged: [../measure.md](../measure.md); module and
backend conventions: [../modules.md](../modules.md), [../kernels.md](../kernels.md).

## Model options (one algorithm)

Every token DiT class but the bias-only one is ONE implementation: the inference block (`kernels/integrations/token_dit.py` ->
`conditioned_transition.cuda.token_inference`) and the training block (`kernels/integrations/token_dit_train.py`), the same row
kernels, packs, pair-bias hoist and attention cores. A model's differences are options read off the block's own modules
(`token_dit.options`), and its parameters are mapped onto the canonical leaves (`token_dit.leaves`; a part the model lacks is a cached
constant leaf):

| option | models | inference | training |
|---|---|---|---|
| parallel `a + dA(a) + dT(a)` | RoseTTAFold3, Chai-1 | `adaln_in_rows` writes both AdaLNs of the one LN(x); `resgate_out_rows` adds both updates | `adaln_a` writes xt (`OPT_PAR`), `res_adaln_b` skips the AdaLN of x1, `adaln_a_bwd` takes dxa and dxt into one LN backward |
| identity AdaLN `(1 + W_s c) LN(a) + W_b c`, eps 0.1 / 1e-5 | Chai-1 | tables from the raw c (ln_cond leaf 1, scale bias leaf 1: the "+ 1"); rows without the sigmoid | `OPT_IDENT` rows; the cond gradient is dchat + dcg (no cond LN) |
| no gating query | Chai-1 | gate columns +1e4 (sigmoid = 1); the q\|k(\|v) GEMM writes the other columns only | gate rows zero, gate bias +1e4 (its gradient is 0) |
| up-gate transition `silu(W_a h) (W_b h) (W_u h)` | Boltz-2 | cuBLAS `[a \| b \| u]` + `swiglu_rows(up)` | `[W_a; W_b; W_u]`, `swiglu_bwd(up)` |
| flat q / k LayerNorm with affine | RoseTTAFold3 | `qk_ln_rows` (logit scale folded into q's affine) | `qknorm` / `qknorm_bwd` mode 2 (`dwq dwk dbq dbk` partials) |
| bias-free query | RoseTTAFold3 | zero to_query.bias leaf | the same |
| per-head q / k RMSNorm | MiniWorld | `qknorm_rows` | `qknorm` mode 1 |
| fp32 q / k / v^T rounded to TF32 (nearest) before the TF32 core | Boltz-2, RoseTTAFold3, Chai-1 | `rna_rows` (fused into `qk_ln_rows` for RF3) | -- |
| per-sample conditioning | all | `[A L, *]` tables | `[A L, *]` rows |
| fp32 (TF32) / bf16 / master, eval / train | all | | |

The default options are Protenix's (bit-identical to the pre-unification block). The options other than the defaults are H100 kernels;
on B200 the block serves the defaults only. The training block packs a model with options through its torch pack and finishes the weight
gradients in torch (the fused `train_pack90` / `train_final90` kernels map the canonical leaves of the default block).

## Kernels

Names from `requirements_kernel.csv`; the `cond_transition_*` rows belong to the `conditioned_transition` family, the attention cores to
`augmented_attention`. GEMMs not listed are cuBLAS.

| kernel | role | what it does |
|---|---|---|
| `cond_transition_token_pack_sm90` | forward_infer | packs the block's weights once per weight version: q pre-scaled by log2 e / sqrt(head dim), `Wf = to_bias.weight * ln_pair.weight * log2 e`, the six conditioning projections as two GEMM operands |
| `cond_transition_token_cond_rows_sm90` | forward_infer | conditioning LayerNorm and its GEMM-dtype copy, one warp-per-row pass |
| `cond_transition_token_adaln_in_rows_sm90` | forward_infer | copies the step input into the fp32 residual and writes `AdaLN(x)`, one pass |
| `cond_transition_token_qknorm_rows_sm90` | forward_infer | per-head q / k RMSNorm in place on the q / k columns of the q\|k\|v\|g GEMM output |
| `cond_transition_token_qk_ln_rows_sm90` | forward_infer | RoseTTAFold3's flat q / k LayerNorm with affine in place (optionally rounded to TF32) |
| `cond_transition_token_rna_rows_sm90` | forward_infer | fp32 rows rounded to TF32 to nearest in place (q \| k, v^T) before the TF32 core, which truncates |
| `cond_transition_token_resgate_adaln_rows_sm90` | forward_infer | `x += sigmoid(gate) y` (fp32) then the transition's AdaLN; optional RNA rounding to TF32 |
| `cond_transition_token_swiglu_rows_sm90` | forward | `silu(a) b` where the fused expand GEMM is not used |
| `cond_transition_token_resgate_out_rows_sm90` | forward_infer | the last residual, written in the output dtype |
| `cond_transition_token_layernorm_rows_sm90` | forward_infer | pair LayerNorm rows (no affine; optional key permutation) |
| `cond_transition_gemm_swiglu_sm90` | forward_infer | `gemm_swiglu_sm90.cu`: expand GEMM with SwiGLU in the epilogue, `[a \| b]` never stored |
| `cond_transition_gemm_swiglu_ab_sm90` | forward_train | `gemm_swiglu_ab_sm90.cu`: the training expand from 4096 rows, SwiGLU in the epilogue, `[a \| b]` and h stored |
| `augmented_attention_apb_pair_bias_fwd_sm90` | forward | bf16 pair bias: LN(pair) . Wf on mma.sync, head-major, masked keys -inf (shared with AttentionPairBias); the inference hoist at 128 / 256 / 512 channels (16 heads) and the bf16 training forward (a wide pair also writes its row statistics and the unmasked fp32 bias for the backward: `pair_bias_fwd_train`) |
| `augmented_attention_apb_pair_bias_bwd_sm90`, `augmented_attention_apb_pair_bias_bwd_wide_sm90` | backward | the bf16 training backward of that bias: dpair and the per-block dWf partial rows in one pass over the pair (TMA tiles of 128 keys, dx^ and dWf on mma, the row statistics of the 128-wide pair recomputed on the tensor cores; the wide pair takes (mean, rstd) and the unmasked bias from the forward and runs one launch per 128-channel chunk) |
| `bias_only_dit_f32_pair_bias_tc` | forward | fp32 pair bias at d_pair 128 (`pair_bias_tok`): LN + projection + key permutation + mask in one pass |
| `augmented_attention_pair_bias_fwd_fp32_sm90` | forward_infer | `pair_rows.cu` `bias32_k`: the same for the 256-wide fp32 pair at 16 heads |
| `augmented_attention_fwd_sm90` | forward | `attn_fwd.cu`: bf16 wgmma core (gated inference `attn_inf`; training `attn_fwd_og`) |
| `augmented_attention_fwd_tf32_sm90` | forward | `attn_tf32.cu`: the fp32 core on TF32 wgmma (gated inference and training forward) |
| `augmented_attention_bwd_dqb_sm90`, `augmented_attention_bwd_dq_sm90`, `augmented_attention_bwd_dkv_sm90` | backward | bf16 backward: dQ + dbias (`attn_dqb`), dQ alone (`attn_dq`), dK / dV (`attn_dkv`) |
| `augmented_attention_bwd_dqb_tf32_sm90`, `augmented_attention_bwd_dkv_tf32_sm90` | backward | the TF32 backward (`attn_tf32_dqb`, `attn_tf32_dkv`) |
| `cond_transition_token_train_*`, `cond_transition_token_transpose_sm90` | forward_train / backward | `token_dit_train_rows.cu`: the training row passes (cond prep, AdaLN, QK-norm, pair LN / bias, key mask, residual + gate + AdaLN, and their backwards; weight pack, final weight-gradient reduce, dbias reduce, tiled transpose) |
| `cond_transition_caller_grad_sum_sm90`, `cond_transition_caller_grad_add_sm90` | backward | the caller-gradient hooks the H100 training block installs on its inputs |
| `augmented_attention_fwd`, `_bwd_pre`, `_bwd_split`, `_bwd_reduce` | forward / backward | the Triton core (`triton/main.py`) of the `"triton"` backend |

## Inference block (`kernels/integrations/token_dit.py` -> `conditioned_transition.cuda.token_inference`)

No autograd, one opaque op per block call (`token_dit_h100_infer`), autocast off: the step's precision is `single`'s dtype.

1. **Weight pack**, cached per (pointer, version) of every weight and scoped to the CUDA-graph capture (`kernels/_capture`): a capture
   records the pack once; each replay re-packs the weights as they are then.
   bf16 with the default options: `token_pack_fold`, one launch that also writes the folded conditioning GEMM's operands (`[W1; W2]` as one
   buffer, the row sums of W1, b1 / b2 in fp32); see the 2026-12-28 section.
2. **Pair bias**, hoisted: `bias [H, L, L]` in log2 units, masked keys -1e30, built once per (pair, mask, Wf) and cached through
   `_capture.lookup_inputs` (the pair is held by a weak storage reference, so a freed pair evicts its entry). bf16: the APB pair kernel
   at d_pair 128, 256 and 512 (one pass over the pair, `cuda:h100_sm90` 5 -- 256 / 512 were CUDA LayerNorm rows + cuBLAS GEMMs, 2.2-3x
   slower, 3.1x the pair's bytes; the rows route stays for a head count the kernel is not built for, and as the `WIDE_APB` switch). fp32: written in the TF32 core's key order (below), by
   `pair_bias_tok` (128) or `pair_bias_rows32` (256, 16 heads), else LayerNorm rows + GEMM + a torch masked fill of the keys in the core's order. An `extra_pair_bias`
   [L, L] is added once here (times log2 e; key-permuted in fp32).
3. **Conditioning**: `cond_rows` (d_cond 384 or 768; the weight pack is built for the weights' width), then two GEMMs: `g1 [P, 4, D]` (AdaLN scale / shift of both halves) and `g2 [P, 2, D]` (the two
   output gates). P = L rows when the samples share the conditioning (sample axis 1 or stride 0), A L rows otherwise.
4. **Per block**: `adaln_in_rows` -> q\|k\|v\|g GEMM (bf16) or q\|k\|g GEMM + a second GEMM for v^T (fp32) -> `qknorm_rows`
   (TokenDiTMiniWorld; the logit scale is folded into the q-norm weight) -> gated core (writes `sigmoid(g) o` over q) -> out GEMM ->
   `resgate_adaln_rows` -> expand + SwiGLU -> squeeze GEMM -> `resgate_out_rows`. The residual stream is fp32.
5. **Expand + SwiGLU**: bf16 always `gemm_swiglu_sm90` (128 x 256 tiles whose B rows are 128 of Wa then the same 128 of Wb, wgmma
   m64n256, SwiGLU in the epilogue). fp32: the TF32 build of the same kernel at M >= 768 rows, with `xa` RNA-rounded to TF32 by its row
   kernel and `[Wa; Wb]` rounded once per pack (the TMA-fed operands are otherwise truncated); below 768 rows cuBLAS + `swiglu_rows`.
6. **B > 1 trunk_seeds** (bf16 only): one pair per trunk_seed, biases `[H, B, L, L]`, the core reads group `s % B` for sample `s`; the
   key mask must be one `[L]` row expanded over B (stride 0).

### Programmatic dependent launch (bf16 inference)

The bf16 row passes (`adaln_in_rows_cf`, `resgate_adaln_cf`, `resgate_out_cf`) and the SwiGLU GEMM are launched with
`cudaLaunchAttributeProgrammaticStreamSerialization` (`conditioned_transition.cuda._PDL`; `FOLDJET_ENGINE_H100_PDL=0` makes every
launch ordinary); each executes `griddepcontrol.wait` before its first read, so a launch behind a cuBLAS GEMM or a torch op behaves like
an ordinary one. The helpers are `kernels/_pdl.cuh` (device `fjepdl::wait` / `fjepdl::trigger`, host `fjepdl::launch`) and
`kernels/_pdl.py`; the technique is colabfold-cuda's (`docs/credits-colabfold-cuda.md`). `resgate_adaln_cf` and `resgate_out_cf` also
`griddepcontrol.launch_dependents` right after their wait, so the SwiGLU GEMM / the next block's first row pass is scheduled while they
drain. Scheduling only: the same bits with it on and off (`tests/gpu/test_token_dit_pdl.py`), eager and as a graph replay, and capture
safe (`tests/gpu/test_pdl_capture.py`, a probe extension behind cuBLAS and torch ops).

Measured (H100, graph, flush_l2, 4 stacked blocks, medians of 6 interleaved processes over 3 jobs, protenix d_cond 384, pair 128): PDL
on / off = 0.983 (A 5, L 128), 0.984 (256), 0.989 (384), 0.996 (512), 0.995 (768); A 48: 0.986 (L 128), 1.000 (512) -- the chain's PDL
(the attribute and the waits were there before) is worth 0.4-1.7 % of a block, nothing at A 48 L 512 where the kernels are long. The
trigger in `resgate_adaln_cf` / `resgate_out_cf` adds 0.6-1.6 % on top of the previous build (PDL on, same job: 0.984 / 0.991 / 0.991 /
0.993 / 0.994 at A 5 L 128 .. 768, 0.995 / 0.994 at A 48 L 128 / 512). The nsys census of a block (L 512, A 5: 9 kernels, ~119 us) shows
the gaps between kernel nodes are 0.0-0.3 us except one: **a 4-byte memset node that cuBLAS issues before the q|k|v|g GEMM
(`nvjet_tst_128x160_64x5_2x1_..._coopA_bias`) puts 5.5-6.6 us per block (~5 %) between `adaln_in_cf` and that GEMM**, with PDL on or off.
Nothing in front of an attention core or a cuBLAS GEMM can start earlier, because those kernels never trigger. Tried and dropped (measured,
no gain over the trigger alone): the first SwiGLU weight stages (the B halves of the first `NSTAGE` stages) loaded before the wait; the
block input / gates / `st` loaded before the wait in the row passes (a second dependent load round: 0.5-1.8 % slower when nothing overlaps).

## Training block (`kernels/integrations/token_dit_train.py`)

One `autograd.Function` per block whose forward and backward are each one opaque op (torch.compile keeps them as single nodes); autocast
off inside, precision from the tensors: bf16 operands when `single` (or `compute_dtype`) is bf16, else fp32 operands on TF32 tensor cores.
L is padded to a multiple of 128 inside (zero rows, padded keys masked) and the result sliced; any A. Training buckets are 128 tokens; there are no
kernels for odd multiples of 64 in training.

- Forward: cond LN + two GEMMs (every in-block LayerNorm of cond shares its statistics, so its weight folds into the projection) ->
  `adaln_a` -> q\|k\|v\|g GEMM -> QK-norm rows -> pair bias -> core (writes `og = sigmoid(g) o`; O is not kept) -> out GEMM ->
  `res_adaln_b` -> expand GEMM + `swiglu_rows` (`a | b` saved) -> squeeze GEMM -> `res_c`.
- H100 backward traffic (one unit u = M D bf16 bytes, 37.7 MB at A48 L512; every step is a one-line switch, all on by default):
  the four row kernels with column sums keep them over 16 rows per block (`_part_rpb`; 8 / 4 / 2 for fewer than 1024 blocks) instead of
  2, whose `[M / 2, 7 D]` fp32 partial buffer was 7 u written and 7 u read back; the bf16 cores run the QK-norm backward in their
  epilogue (`attn_qkb.cuh`, `-DQKB=1` without / `2` with the per-head norm; `_QKB90`: bit 1 dQ, bit 2 dK / dV) and write bf16 columns of `dqkvg`, no fp32 dQ / dK / dV
  (6 u written, 6 u read; the flat LayerNorm of RoseTTAFold3 needs a sum over all heads and keeps `qknorm_bwd`, and so does dQ of 64-wide heads in `attn_dqb`, `_fuse90`; `qknorm_bwd` skips the tensors a core has written); `attn_dkv` stages the bf16 rows in shared memory and stores them by TMA, `attn_dq` / `attn_dqb` store
  whole 32-byte sectors (half-written ones cost ~26 us of the A48 L512 step); the dxt / dxa GEMMs write into dG (`_DIRECT90`, 2 u); x1 is
  not saved, the backward recomputes it from the input and y (`rx1b`, 1 u). `nox` / `hsave` / `rx1b` apply to every option set and to fp32.
- Forward HBM traffic (bf16, `_kv_views`, `FUSED_EXPAND_H100`; u = one `[A L, d_single]` bf16 operand, 37.7 MB at L 512 A 48): `attn_fwd_og` and
  `attn_dqb` read v (and k, without a q / k norm) as a column view of the q\|k\|v\|g output, so `qknorm` writes no copy (2 u less, 4 u
  without a norm; bits unchanged). From 4096 rows (`gemm_swiglu.MIN_ROWS_AB_SM90`; not the up gate) the expand GEMM and `swiglu_rows` are one
  kernel, `gemm_swiglu_ab_sm90.cu`, that writes `[a | b]` and h (the 4 u read of `[a | b]` is gone; `[a | b]` has cuBLAS' bits, h is rounded once
  from the fp32 accumulators). Tiles of 128 rows x 64 hidden units, units fastest, so one x row block is read from HBM once.
- Pair bias: bf16 (`cuda:h100_sm90` 5, pair bf16, `_pair_apb`: 128 channels at 8 / 12 / 16 / 24 heads, 256 / 512 at 16) runs the APB
  kernels one pass over the pair each way (`apb.pair_bias`, wide: `saved=True`; `apb.pair_bias_bwd` / `_bwd_wide`; `extra` is added to
  the bf16 bias afterwards, `bias.add_(extra, alpha=log2 e)`); no LN(pair) is saved, a wide pair saves its row statistics and the
  unmasked fp32 bias (`bu`, the backward's S2). The attention backward hands the kernel an fp32 dbias in the log2 bias's scale
  (`train_db_reduce90(db, fp32, scale = 1 / log2 e, f32out)` / the `A % 3` path's in-place scale: no bf16 rounding of the gradient, no
  conversion pass) and it is given the forward's `Wf_l2`, so dx^, its row means and S2 are the natural-unit ones; the per-block dWf
  partial rows (no atomics) are summed in block order and times log2 e: deterministic. Switch `PAIR_APB` (False: the TF32 row kernels
  `pair_bias_k` / `pair_bias_bwd_k` of `token_dit_train_rows.cu`, kept for the other head counts, a non-bf16 pair, and as the A / B
  reference). fp32 uses `pair_ln` + GEMM in log2 units, key-permuted for the TF32 core.
- bf16 attention backward: with A a multiple of 3, `attn_dqb` (the CTA's three warpgroups are three samples of one query tile; their dS
  tiles are summed in shared memory and added with one TMA bulk reduce) into `C` chunk buffers (C = largest divisor of A / 3 up to 4)
  summed in order, then `attn_dkv -DDBIAS=0`; otherwise `attn_dq` + `attn_dkv -DDB_PER_SAMPLE=1` and a fixed-order reduce. The
  backward takes `D = rowsum(dO O) = rowsum(d og * og)`.
- fp32 attention backward: `attn_tf32_dqb` (per-sample dbias buffer) + `attn_tf32_dkv`; q, k, dO are transposed by a tiled CUDA
  transpose for the products that contract over tokens; bias / LSE / D are passed in the permuted orders.
- Weight gradients: cuBLAS with fp32 accumulation, reduced by the `final` kernel in fixed order.
- Shared conditioning (`cuda:h100_sm90` 4): when the caller's conditioning is one [1, 1, L, dc] row block expanded (stride 0) over the A
  samples and the block has the default options, `block` slices it to its L rows (`_shared_cond`; switch `SHARED_COND`). The cond
  LayerNorm and both conditioning GEMMs (G, Gg) run on L rows, the row kernels read row `r % L` of G / Gg (`Lg`). Backward: `sample_sum2`
  sums dG / dGg over the samples (fp32, sample order, deterministic) into hi + lo operands (the sum rounded once would add an error of
  the size of the per-row roundings it replaces); dchat, dcg, dWn, dWg are then 2 L-row GEMMs whose halves are added. A dense per-sample
  conditioning, variant options (Boltz-2 / RF3 / Chai-1) and A = 1 keep the per-sample route. Not bit-identical to 3.0.0 (summation order).
  A48 training step, graph, interleaved with a same-cubin control, cool / sustained vs 3.0.0: L128 0.88 / 0.90, L384 0.89 / 0.90,
  L768 0.91 / 0.92, L1536 0.94 / 0.94; A8 0.92-0.96; A5 0.92-0.98; A1 unchanged (1.00).

## Pair-bias producers (`cuda:h100_sm90` 5, 2026-11-18)

Why the training pair bias was slow: `pair_bias_k` / `pair_bias_bwd_k` (TF32 row kernels: a warp per row for LN, TF32 `mma.sync` for the
projections, `cvt.rna.tf32` on every operand) ran at 40-50 % of HBM, and ncu shows them **instruction-issue bound, not latency bound**:
smsp issue active 65-67 % (L768, d_pair 128), 39-48 registers, about 100 warp-instructions per pair row (shuffle reductions of the LN,
float math per element, TF32 conversions). They were 42 % of the block step at L768 A = 1 (57 % at d_pair 256). The AttentionPairBias
kernels have no per-element float work (raw bf16 words as mma operands, LN folded into the projection `rstd (Wf x - mean sum Wf)`, the
row statistics from the tensor cores, TMA tiles), so the same pass sits at 2.3-2.7 TB/s. The hoisted inference bias of a 256 / 512-wide
pair (LN rows + 4 cuBLAS GEMMs: 3.1x the pair's bytes) is the same kernel now.

Kernel level (H100 80GB HBM3, CUDA graph of 5 calls, interleaved with a same-cubin control; us, cool / sustained; `scratch mb.py`; the
old column reads an fp32 dbias like the new one -- the block's old route read bf16 -- so the old backward is a little pessimistic). HBM
floor = bytes / 3 TB/s.

| L, d_pair | fwd old -> new (floor) | bwd old -> new (floor) |
|---|---|---|
| 384, 128 | 41 / 34 -> 17.7 / 17.3 | 67 / 62 -> 36 / 36 |
| 768, 128 | 135 / 127 -> 63 / 63 (57) | 233 / 226 -> 130 / 128 (113) |
| 384, 256 | 61 / 54 -> 39 / 38 | 114 / 107 -> 93 / 92 |
| 768, 256 | 207 / 200 -> 130 / 128 (107) | 405 / 395 -> 287 / 285 (214) |
| 384, 512 | 121 / 115 -> 64 / 64 | 202 / 196 -> 207 / 205 (the 4 chunk launches; fwd + bwd still -14 %) |
| 768, 512 | 441 / 432 -> 228 / 227 (208) | 740 / 730 -> 600 / 597 (415) |

In the block (profile of one graph replay, A = 1 L768 d_pair 128): the two pair kernels 354 us of 745 (47 %) -> 187 us of 572; d_pair 256: 606 of 992 -> 417 of 803; eval A = 5 L768 d_pair 256: `layernorm_rows` 196 + cuBLAS 115 + masked-fill / copies ~40 us of 555 -> one kernel 118 us of 328.

ncu (cache control all), L768 d_pair 128: forward 156 -> 65 us (DRAM 151 MB read + 21 -> 13 MB written, issue 67 % -> 36 %), backward 270 -> 121 us
(193 + 139 MB -> 189 + 131 MB = 2.65 TB/s). The wide backward is one launch per 128-channel chunk (each re-reads dbias and the unmasked
bias, 231 MB + 132 MB at L768): d_pair 256 2 x 150 us, 512 4 x 156 us = 2.3-2.4 TB/s.

Inference hoist (the bias a block builds once per forward, bf16, one run of the kernel; us): d_pair 256 L768 / 1536 / 2048: 343 / 1345 /
2376 -> 116 / 438 / 775 (3.07x; floor at L2048 760); d_pair 512 L768 / 1536: 643 / 2542 -> 218 / 842. Per forward of 24 blocks: -5.4 ms
(L768) / -38 ms (L2048) at d_pair 256, -10 ms at L768 d_pair 512; a 200-step sampler builds it once, so against the steps of a sampling run
(about 3 s at L2048, A = 5: the block's non-bias 0.63 ms x 24 x 200) it is ~1 %: the inference gain is a per-forward cost, small next to the sampler. Block forward including the bias
build (graph, A = 5): d_pair 256 L384 / 768 / 1536 / 2048 0.76 / 0.62 / 0.50 / 0.45 of the 3.0.1-candidate HEAD, d_pair 512 L768 / 1536
0.51 / 0.42, ESMFold2 (d_cond 768) L768 / 1536 0.64 / 0.51. Training pays the bias every step and every block (forward and backward):
24 blocks x (0.745 - 0.575 ms) = -4.1 ms of a 17.9 ms step at A = 1 L768 d_pair 128, but only -3.8 ms of 167 ms at A = 48 (the bias is
shared by the samples).

Training block step (fwd + bwd, graph, same process and cubins, interleaved; `new / head` = this route over the TF32 row kernels on the
same tree, `new / 3.0.0` = also without the shared conditioning; sustained, cool within 1 %; the control = head captured twice stays
0.997-1.009):

| d_pair, A : L | 1 : 128 | 1 : 384 | 1 : 768 | 1 : 1536 | 5 : 384 | 5 : 768 | 5 : 1536 | 8 : 768 | 48 : 384 | 48 : 768 |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 new / head | 0.963 | 0.886 | **0.774** | **0.685** | 0.934 | 0.880 | 0.824 | 0.907 | 0.993 | 0.974 |
| 128 new / 3.0.0 | 0.958 | 0.887 | 0.774 | 0.683 | 0.920 | 0.858 | 0.806 | 0.864 | 0.893 | 0.890 |
| 256 new / head | | 0.928 | 0.818 | 0.748 | | 0.886 | | | 0.997 | 0.972 |
| 512 new / head | | 0.937 | 0.792 | | | 0.845 | | | | |

TokenDiTMiniWorld (d_pair 128, QK-norm) L768: A1 0.779, A5 0.878, A48 0.979. Absolute (ms, sustained): d_pair 128 A1 L768 0.734 -> 0.568,
L1536 2.077 -> 1.422; A5 L768 1.365 -> 1.201.

Accuracy (judge metric against the float64 gold, one process, the same gold / reference / upstream for both routes): the pair tensors
are unchanged within bf16 noise (grad:pair, ln_pair.weight, to_bias.weight 6e-3 .. 2e-2, always below the PyTorch bf16 reference's own
error; the bias against fp64 2.4e-3 rms against 1.7e-3 for TF32: Wf is bf16, as at inference). 39 training cases (every TokenDiT training
row at L 128 / 384 / 768, `master`): mean error / tol 0.742 -> 0.749, tensors over tol 22 -> 24 of 1041; lights GREEN -> YELLOW 8 /
YELLOW -> GREEN 6 (every flip within 12 % of tol, on tensors the pair route reaches only through bf16 rounding of the probabilities),
no RED. 24 eval cases (the 256 / 512-wide rows, shared-cond streams, L 128 / 768): all GREEN -> GREEN, mean 0.538 -> 0.518.

## Attention core design

- **bf16 (`attn_fwd.cu` and backward)**: q pre-scaled by log2 e / sqrt(head dim), bias seeded into the score accumulator times log2 e,
  so every exponential is one `ex2`; the running max moves only when a block exceeds it by 8 (log2 units, `LAZY`). 64-key blocks
  through a 3-stage TMA / mbarrier ring, two consumer warpgroups (128 query rows) per CTA, q held in registers and its tile parked in a
  bias slot. Built per head layout (`DHP` 16 / 32 / 48 / 64, `ROW_WIDTH`). Gated inference reads q / k / v / g as column views of the
  GEMM output through TMA and writes `sigmoid(g) o` over its own q tile. Stages read with ldmatrix are released after
  `fence.proxy.async` (the generic-proxy read is not ordered by the mbarrier release alone).
- **fp32 (`attn_tf32.cu`)**: TF32 wgmma reads both operands K-major only. Hence v is passed as v^T `[D, tokens]`; P feeds the A
  operand from registers by loading K rows permuted within each 8-row group (shared-memory row `2j + i` holds key `4i + j`, a 4-D TMA
  box), so S column `2t + i` is key `t + 4i` and the accumulator is the A fragment with no shuffle; bias and key mask are laid out in
  that order (`conditioned_transition.cuda.key_perm`). Head dim 48 is two 128-B-swizzled chunks (32 + 16). 64-key blocks, 2-stage ring.

## Numerics

- bf16: operands rounded to bf16 (q after its scale, the bias after log2 e), P and dS bf16 into the tensor core, every sum fp32,
  residual fp32, output in the input dtype.
- fp32: GEMMs on TF32 tensor cores (forced, whatever `allow_tf32`); the TF32 cores truncate their TMA-fed operands to TF32, which is
  the largest error term of the core; softmax, statistics and residual fp32.
- bf16 pair bias (APB kernels, inference and training): `Wf = to_bias.weight * ln_pair.weight * log2 e` rounded to bf16, the pair's raw bf16
  words as mma operands, fp32 accumulation, `rstd (Wf x - mean sum Wf)` for the LayerNorm; the bias is rounded once to bf16 (2.4e-3 rms
  against the float64 bias, TF32 route 1.7e-3). Training: dbias fp32 (the attention backward's sum over the samples unrounded), dx^ on
  bf16 mma, dpair rounded to the pair's dtype, dWf in fp32 partial rows summed in block order.
- Masked keys: -1e30 / -inf in the bias. A fully masked key row is outside the `"anthropic"` range; the reference gives 0 there.
- Every attention kernel writes each output element from one writer or reduces in a fixed order: bitwise repeatable run to run.

## Launch configs

The CUDA paths take no launch-config table: tiles, stages and warpgroups are build defines fixed per head layout. The `"triton"`
backend's core reads `kernels/augmented_attention/configs/h100_sm90.json` (`augmented_attention_fwd_triton`, `_bwd_pre_triton`,
`_bwd_split_triton`, `_bwd_reduce_triton`; keys by dtype, `H`, `HEAD_DIM` and the L bucket; the forward has rows for 16 x 48 / 24 /
32 / 64, 12 x 32 / 64, 24 x 16 / 32, 8 x 48 and 4 x 32), rank 1 by default; other layouts take the kernel's default.

## Limits (`_supports_cuda`)

| call | result |
|---|---|
| not CUDA / not sm_90 (A100: the sm_80 route above) | refused |
| key mask that differs across samples (`[A, B, L]` not stride-0) | refused |
| block outside `token_dit.options` (mixed AdaLN forms / epsilons, sigmoid-form conditioning LayerNorm eps != 1e-5, flat q / k LayerNorms of different eps or without bias) or pair LayerNorm eps != 1e-5 | refused |
| training: outside bf16 / fp32, `[A, 1, L, d]`, `(heads, d)` in 16 x 768, 24 x 768, 12 x 768, 16 x 1024, cond 384 / 768, pair 128 / 256 / 512, n = 2, key mask `[1, L]` | refused |
| inference: the same, plus L a multiple of 64; B > 1 only bf16 with one pair per trunk_seed and a stride-0 mask; fp32 needs fp32 parameters and a bool `[1, L]` mask | refused |
| `"anthropic"`: grad, `compute_dtype`, QK-norm, head dim > 64, a fully masked row (plus each model's own: Boltz-2 head dim 48 only and one mask for the samples; RF3 / Chai-1 no key mask) | refused |
| `"cueq"`: `compute_dtype`, QK-norm, L at or below cuEquivariance's fallback threshold | refused |
| `"triton"`: head dim > 64, dtype other than bf16 / fp32 | refused |

## History

Old notes: `git show 65f37dc3c^:docs/gpus/h100/token_dit/token_dit.md`. Historical (from the 2026-10-15 note, not re-measured under the current
measurer; H100 80GB HBM3, CUDA graph, ms per block, 16 x 48): inference bf16 A = 5 shared cond L384 / L768 0.102 / 0.179 against
PyTorch compiled 0.282 / 0.666; training bf16 A = 48 3.32 / 7.66 against 5.63 / 16.97; training fp32 7.25 / 16.41 against 9.12 / 24.10.
Rejected there: an FA2-layout mma.sync TF32 core (re-read K / V per 64-row CTA), a one-pass warp-per-row pair-bias kernel for
training (latency-bound shuffles), per-warpgroup dbias reduces (3x the L2 reduce traffic), a SwiGLU GEMM that also stores `[a | b]`
for training on 128-unit tiles (the epilogue serialises; the 64-unit one, `gemm_swiglu_ab_sm90.cu`, wins from 4096 rows).

## Native 64-row tiles, fp32 inference (len64 round 3)

Cliff = per-token time at L over the mean of the per-token times at L-64 and L+64 (warm graph replay, 5 samples). The fp32 H100 token block has
a native-64 route (`FOLDJET_ENGINE_TOKEN_NATIVE64`, default 1; 0 = the 128-row route of before):

- **SwiGLU expand** `gemm_swiglu_m64_sm90.cu`: a tile is 64 rows x 2 HT hidden units, the two consumer warpgroups share the 64 A rows and each takes HT
  units (HT 64 / 96); tiles, waves and per-tile work are 64-granular at every multiple of 64, one build (no ragged variant). `h` leaves the epilogue rounded
  to TF32 (the squeeze's TMA-fed operand). HT by the rounds of the persistent grid (`_n64_ht`).
- **Squeeze** `gemm_tf32_m64_sm90.cu`: 64 x NT tiles (NT 128 / 192 / 256, warpgroups split the columns). Taken when the 64 x 192 tile count fills one wave to
  >= 3/4 of the SMs (M 1536-2112, i.e. L 320 / 384 at five samples); elsewhere cuBLAS is faster (microbench, K 1536: M 1600 15.5 vs 21.3 us, M 1920 16.3 vs
  24.4; M <= 1280 and M >= 2240 cuBLAS 11-14 / 20-37 vs 14.7 / 23-58).
- **Attention core**: the 64-row build (one query warpgroup per CTA) at the odd multiples as before (`native64=` forces it at the even ones:
  `FOLDJET_ENGINE_TOKEN_NATIVE64_ATTN_MAXL`, default 0 -- at the even lengths the 128-row build is faster, L 704 5 samples 104 vs 82 us for 64-row).
- **Native-64 attention core** `attn_tf32_t64kv.cu` (`FOLDJET_ENGINE_TOKEN_T64_MAXL`; default -1 = the measured table `_t64_route`: five or more samples at the odd multiples of 64 from L 320, where the 128-row core is the ragged / odd build and the cliff; 0 = never; bit-identical to the 128-row core): 64-row tiles, one query
  warpgroup per CTA, K / V TMA-multicast over a cluster of 2-4 row tiles of one (head, sample) (`FOLDJET_ENGINE_KV_CS` forces the cluster size; cluster size
  1..8 changes nothing at L 384, so it is not the L384 gap). Built BLKSM=4, STAGES=1 (the 2 x 2 build lost 48 % at L 384, 5 samples: 39.5 vs 26.4 us, because
  its CTAs per SM x stages did not match the wave). Measured 5 samples, us, 128-row core vs native: L256 17.0 / 15.3, 320 28.4 / 25.0, 384 26.8 / 28.8,
  512 56.3 / 53.8, 640 71.3 / 74.2, 768 91.4 / 84.4, 960 169.6 / 141.3, 1024 155.8 / 144.9. At 1 sample the native core is 5-14 % slower above L 512 (half the
  K / V reuse per warpgroup; 2 samples: mixed), so below four samples and at the even lengths it stays off. Module result (Protenix fp32 d_pair 128, 5 samples, ms, cliff): L320 0.240 (1.080), L576 0.439 (1.088), L704 0.520 (1.008), L960 0.727 (0.989); before the route: L704 1.057, L960 1.045. Negative results: a ping-pong (staggered warpgroup) SwiGLU m64 was 30-40 % slower than the
  ncu (S=5, L384 / 640 / 768; S=1, L768 / 1024; durations inflated, structure reliable): both the 128-row core and the native-64 kernel are latency / memory bound, not occupancy bound -- SM throughput 12-26 %, memory throughput 34-74 %, 0.3-0.46 eligible warps per scheduler, 12-19 cycles per issued instruction, 93 registers, 2 (128-row) / 4 (native, BLKSM 4) CTAs per SM resident; at 1 sample the grid is 96-256 CTAs (0.1-0.5 wave) and achieved occupancy 12-16 %. No single stall explains the L384 (+7 %) / 640 / 896 differences. Two-warpgroup CTA (NWG=2: 128 query rows from two native 64-row warpgroups sharing K / V) 5 samples: L512 49.7 vs 53.9 / 56.1 us, L896 129 vs 140 / 134, but L384 39.8, L640 83, L768 101 (worse); at 1 sample L128-384 and L768 close to the 128-row core, L512 17.4 vs 16.6 us. Not adopted. The SwiGLU m64 L2 prefetch of the CTA's next tile (cp.async.bulk.prefetch.tensor.L2, A + both B boxes per k-block) was measured 1.3-1.9x SLOWER (L256 35.7 vs 23.0 us, L512 77.6 vs 43.9; bit-identical) and removed.
- **H100 side stream** (the B200 fork schedule, fp32): pair bias + gate GEMM beside the chain, v^T beside the q|k|g GEMM; off at d_pair >= 256, L 256
  (costs 8-16 % there). `FOLDJET_ENGINE_TOKEN_H100_STREAMS=0` disables it.
- **H100 side stream, bf16**: only the pair pass, and only where a step runs it: inference in a capture without `static_inputs()` (`PAIR_FORK`; a hoisted bias
  forks nothing), one-sample training forward and backward (`token_dit_train.PAIR_FORK`, `_pair_grid`; at 48 samples both passes are 2 % of the step). See
  `attention_pair_bias.md`, "Side stream".
- **Where the L320 / 448 / 576 cliffs sit** (Protenix fp32, d_pair 128, 5 samples; cliff 1.080 / 1.061 / 1.088 after the attention route): the cliffs are at the odd multiples of 64 up to L 576 and are gone from L 704 (1.008), i.e. they shrink with the share of a half 128-row tile in the cuBLAS GEMMs (M = 5 L = 1600, 2240, 2880: 12.5 / 17.5 / 22.5 row tiles). `pair_bias_tc_k` alone (ncu, isolated) is smooth in L (61.7 / 75.6 / 89.2 us at L 512 / 576 / 640, 71-78 % of DRAM peak, 127 registers, 2 CTAs per SM); in the graph it overlaps its side-stream GEMM poorly at L 576 (110.8 us, the 128x128 GEMM beside it 40.2 us against 20.5 us at L 512), but `FOLDJET_ENGINE_TOKEN_H100_STREAMS=0` changes the module time by < 1 % at L 576 (0.4375 vs 0.4392 ms) and the cliff from 1.088 to 1.076: the fork is not the cause. The remaining share is the cuBLAS GEMM pick at the half-tile M (first GEMM 31 us, squeeze 32 us at M 2880), owned by the GEMM agent.
- **Half-tile GEMM hypothesis tested (the cliff is not one GEMM):** M = 5 L cuBLAS fp32 GEMMs, K 768, us, S=5, cuBLAS vs best native-64 `gemm_tf32_m64` tile (nt 128 / 192 / 256): qkv+bias N 2304: L320 24.1 / 27.3, L448 31.6 / 38.6, L576 39.5 / 48.9; qkvg N 3072: L320 34.3 / 35.8, L576 46.9 / 62.1; out-projection N 768: L320 14.2 / 10.1, L384 15.7 / 10.4, L448 14.1 / 13.3, L576 19.7 / 19.1 (cuBLAS scales almost linearly in M across the half-tile lengths: qkv 33.3 / 39.5 / 41.3 us at L 512 / 576 / 640). Only the out-projection at L 320-384 gains from 64-row tiles (4-5 us of 252, below 2 % of the module; it needs a TF32-rounded attention output, not adopted). Per-kernel excess of L 576 over the mean of L 512 and 640 (fork off, us): first GEMM +2.9, side GEMMs +1 / +2, attention +3.1, out-projection +1.6, SwiGLU +3.7, squeeze +4.0, pair bias 0: the cliff is a 5-10 % excess spread over every kernel, not a single culprit. MiniWorldBiasOnly (other kernels, same cliff 1.081 / 1.099 at L 320 / 576) shows the same pattern, and its new / old ratio over three same-process repetitions is 0.998-1.004 at every length: the 1.034 at L 256 / 384 was measurement noise (one repetition).
- **Common cause of the spread excess (measured):** (a) the SM clock stays at 1980 MHz with no throttle reason during the L 512 / 576 / 640 replays (nvidia-smi 200 ms samples, 26-27 active samples each; board power 537 / 490 / 536 W): not a clock or power effect. (b) Graph gaps (fork off): span minus sum of kernel durations 13.4 / 29.2 / 28.7 us at L 512 / 576 / 640 (15 / 20 / 20 nodes; the five extra nodes at L >= 576 are 0.8 us cuBLAS workspace memsets): about 8 us of excess at L 576 over the mean of its neighbours, below 2 % of the module. (c) The kernels' own times are not linear in L in isolation either: the cuBLAS out-projection (K 768, N 768) takes 14.2 / 19.7 / 20.3 us at M = 5 L = 2560 / 2880 / 3200, i.e. 576 costs the same as 640 -- the tile-count staircase: 128-row tiles give 20 / 23 / 25 tile rows, 120 / 138 / 150 CTAs of 128 x 128 on 132 SMs, so one wave at L 512 and two at 576 and 640 (the persistent SwiGLU has the same staircase: HT 96 at M 2880 is 360 tiles = 2.73 waves, three rounds). `pair_bias_tc_k` (rows of 16, persistent over R = L^2) is linear in L in isolation and in the graph (63.5 / 73.1 / 87.9 us). So the 5-10 % per-kernel excess at L 576 is wave / tile quantization at M = 5 L = 2880 (22.5 tiles of 128, 45 of 64), present in every GEMM-shaped kernel, and the lever is a work decomposition that fills the SMs for every M (stream-K / split-K for the projections: the GEMM agent's `gemm_tf32_sk` for the squeeze), not a clock, a graph or an allocator effect. BiasOnly shows the same cliffs because it runs the same cuBLAS projections.
- **Tile-width selection for the K = 768 projections (measured, S = 5, us, cuBLAS vs the GEMM agent's `gemm_tf32_sk` with its wave-remainder width pick, A rounded in the kernel):** qkv + bias N 2304: L320 23.8 / 29.7, L448 31.2 / 49.0, L576 40.4 / 57.5, L640 40.7 / 58.6; qkvg N 3072: L320 35.5 / 49.0, L576 47.3 / 72.8; out-projection and the pair-gate GEMM N 768: L320 14.2 / 22.3, L448 14.1 / 23.1, L576 19.8 / 25.8, L640 20.2 / 26.3 (1.2-2.5x slower everywhere; with the native-64 `gemm_tf32_m64` the best width is 1.0-1.38x slower for qkv / qkvg and faster only for the out-projection at L 320-384, 14.2 -> 10.1 us). cuBLAS stays on every projection except the squeeze. SwiGLU m64 (persistent, 64-row tiles, HT = hidden units per warpgroup): rounds x HT of the widths that fit in shared memory, M = 2240 / 2560 / 2880 / 3200: HT 64 256 / 256 / 320 / 320, HT 96 288 / 288 / 288 / 384, HT 128 256 / 256 / 384 / 384 (the work-conserving ideal is 204 / 218 / 262 / 291): the chosen widths are within 10 % of the ideal except M 2240-2560 (HT 48 would give 240, about 6 % of the SwiGLU time, not built: under 1 % of the module); the remainder is the persistent grid's last round, which a K-split cannot fill because the SwiGLU epilogue needs the full K sum.
- Numerics: not bit-identical to the 128-row route (the 64-wide k loop is the same, but h is rounded RNA before the squeeze and the squeeze order differs
  from cuBLAS); error against the pytorch backend as small as at the 128-multiples (`tests/gpu/test_token_dit_odd64.py`). Judge tokens owed for fp32 H100.

## Length cliffs, second round (2026-12-16)

Per-kernel profiles and stream timelines at L 256..640, five samples. Two causes outside the GEMM tiling were fixed (`cuda:h100_sm90` 10, bits unchanged):

- bf16: the 64-unit SwiGLU tiles were fed a re-tiled copy of the expand weights, a 9.5 us kernel of every replay that repacks, present only at the lengths
  that pick those tiles (L 320 / 384 / 576 / 640, not 256 / 448 / 512). They now read the pack's 128-unit rows (two 64-row TMA boxes). A capture under
  `static_weights()` never replayed that copy.
- fp32: from L 576 the pair pass outlasts the chain to the core and the v^T GEMM was queued behind it on the side stream; it now runs on the chain
  (`_h100_vt_main`, default options).

Cliffs, base -> new (graph replay, one process per tree, ABBA): Protenix bf16 320 1.036 -> 1.005, 448 1.018 -> 1.035, 576 1.037 -> 1.020; Protenix fp32
320 1.070 -> 1.070, 448 1.039 -> 1.038, 576 1.054 -> 1.044; RoseTTAFold3 bf16 320 1.048 -> 1.018, 576 1.039 -> 1.021; Chai-1 bf16 320 1.052 -> 1.024.

Still above 1.05: fp32 at L 320 (Protenix 1.070, MiniWorld 1.062, RoseTTAFold3 and Boltz-2 about 1.07), MiniWorld fp32 576 (1.054), Boltz-2 fp32 576 (about 1.08).
Schedules measured there and not adopted: v^T on the chain at L 320 (1.001), v^T on its own stream, v^T ahead of the q / k row passes (Boltz-2 576 1.08 -> 1.06
but L 512 +2-3 %), the pair pass issued first, the pair pass issued after the q / k rows (Boltz-2 576 1.07), the pair pass at one CTA per SM (L 512 +5-7 %,
L 640 +3 %).

## One-launch weight pack, and what was not adopted (bf16 inference, 2026-12-28)

- **`token_pack_fold`** (TokenDiTProtenix, TokenDiTMiniWorld): a capture outside `static_weights()` replayed the pack, a cat of W1 and W2, a row sum of W1
  and two casts for every block. The pack kernel now writes all of it: 17-21 us less per replay at every length measured (L 128..1024, S 5), i.e.
  17-18 % of the cell at L 128 and 4-5 % at L 1024. Under `static_weights()` the pack is not replayed, so there is nothing to gain there. The rest of the
  pack (about 50 MB moved in about 20 us) is DRAM-bound: longer unrolled rows changed nothing.
- **Squeeze GEMM with the last residual in its epilogue** (128 x 128, 192 x 96 and persistent 192 tiles): bit-identical, slower in every cell tried
  (L 512 +1.5 % at best, L 128 +6 % at best), also with all epilogue loads issued before the last wgmma wait. The epilogue reads the residual, the
  attention output and two fp32 gate rows, and that latency costs more than the separate 7 us row pass.
- **Row passes that group the samples of a shared conditioning**: slower (resgate_adaln 14.8 against 9.5 us at L 512).
- **A native conditioning GEMM** (bf16 in, fp32 out): the bits of cuBLAS, not faster beyond +-0.3 us, slower from 768 rows on.
