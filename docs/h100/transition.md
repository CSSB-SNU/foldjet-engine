# Transition and ConditionedTransition on H100 (sm90)

Scope. `modules.Transition` (`modules/transition.py`):

    h = LN(x)                                   # ln_in, affine, fp32-pinned weight / bias
    y = x + W_s (silu(W_a h) * (W_b h))         # expand_a, expand_b, squeeze; no biases; hidden = n * d

Backends: `pytorch` (reference), `cuda` (the sm_90a kernels below), `triton` (the split Triton Transition), `anthropic` (external
baseline, inference only; not described here). `PairformerBlock` hands its backend to its pair / single `Transition`. Requirements rows
(`requirements/requirements_module.csv`): pair stream d 64 / 128 / 256 / 384 / 512 with n 2 and 4, single stream d 384 (n 2, 4) and
d 768 (n 2), MSA stream d 64 / 128 / 256 (n 4); dtype `master` (fp32 parameters, bf16 activations under autocast) on every row, plus `float32`
on the diffusion-head conditioning rows (pair d 128 / 256 / 512, n 2; single d 384 / 768, n 2);
modes eval and train. Row counts are L^2 (pair, L = 128 .. 768) or L (single), so every pair row count is a whole number of 128-row
tiles.

`ConditionedTransition` / `UpGatedConditionedTransition` (AF3 Alg. 25 and Boltz-2's up-gated form) have only the `pytorch` backend. The
`conditioned_transition` kernel family is launched by the token DiT classes (`TokenDiT*`), not by the module; see the last section.

Judging: accuracy and speed of every backend come from `foldjet_engine.measure` / `judge` ([measure](../measure.md),
[modules](../modules.md), [kernels](../kernels.md)).

## Kernels

Names are the `requirements/requirements_kernel.csv` rows of family `transition` (role in brackets); the code symbol follows.

| name | role | what it does |
|---|---|---|
| `transition_fwd_residual_sm90` | forward | D128 fused forward, `transition_fwd_fused` (`cuda/transition_fused_fwd_sm90a_kernel.cu`): LN + expand + SwiGLU + squeeze + residual in one persistent kernel; the saving build also writes xn, rstd, c1 |
| `transition_bwd_residual_sm90` | backward | D128 fused backward, two CTA roles (weight-gradient role, dx role) in one launch: `transition_bwd_fused_wgspec` from 16 384 rows (n 4) / 65 536 rows (n 2), `transition_bwd_fused` below |
| `transition_bwd_residual_reduce_sm90` | backward | `reduce_partials`: sums the per-CTA dW / dgamma / dbeta partials in a fixed order |
| `transition_prepare_weights_sm90` | forward | `prepare_k` (`transition_fused_sm90a.cu`): bf16 copies of non-bf16 / non-contiguous weights and Ws^T, one launch |
| `transition_pair_layout_sm90` | forward | `pair_layout_k`: [Wa; Wb] interleaved in row blocks (one GEMM tile holds a and b of the same hidden units), optionally transposed |
| `transition_fwd_d64_sm90` | forward | D64 fused forward (`wide/kernels/transition_fwd_d64.cu`); inference also has 64-row-tile builds (`wide/d64_fwd_small_f2.cu`, `wide/d64_fwd_small_f3.cu`) |
| `transition_bwd_d64_sm90`, `transition_bwd_d64_reduce_sm90` | backward | D64 two-role fused backward and its partial reduction (`transition_bwd_d64.cu`) |
| `transition_fwd_d256_sm90` | forward | D256 fused forward (`transition_fwd_d256.cu`) |
| `transition_bwd_dxn_layernorm_d256_sm90` | backward | D256 `dxn_lnbwd`: d_xn = [dA\|dB][Wa;Wb] + LayerNorm backward + residual, per-CTA affine partials |
| `transition_wide_affine_reduce_sm90` | backward | `affine_reduce_k`: fixed-order sum of the D256 dgamma / dbeta partials |
| `transition_layernorm_expand_swiglu_wide_sm90` | forward | `ln_swiglu_gemm` (D384 / 512): LayerNorm inside the expand GEMM, xn tile resident, h written |
| `transition_squeeze_residual_wide_sm90` | forward | `squeeze_gemm`: y = h Ws^T + x |
| `transition_expand_swiglu_saveact_wide_sm90` | forward | split expand of the saved-a/b path (D768, D512 at the saved row counts): h, a, b from a precomputed xn |
| `transition_wide_layernorm_fwd_sm90` | forward | `ln_fwd_k`: the standalone LayerNorm of that split forward (xn, rstd, c1) |
| `transition_bwd_gate_wide_sm90` | backward | `gate_gemm2`: dh = dy Ws, [a\|b] recomputed (or read when saved), SwiGLU backward -> h, [dA\|dB] |
| `transition_wide_layernorm_bwd_sm90`, `..._compact_sm90`, `..._reduce_sm90` | backward | `ln_bwd_k` / `ln_bwd_compact{384,512}_k` / `ln_reduce_k`: LayerNorm backward + residual from d_xn, per-warp affine partials, fixed-order reduce |
| `transition_generic_layernorm_fwd_sm90` | forward | `ln_fwd_kernel` (`generic_sm90a/tr90.cuh`): warp per row, xn (+ rstd, c1) |
| `transition_generic_expand_swiglu_sm90` | forward | `gemm_kernel<MODE_SWIGLU>`: h = silu(xn Wa^T) * (xn Wb^T) |
| `transition_generic_expand_swiglu_saveact_sm90` | forward_train | `gemm_kernel<MODE_SWIGLU_SAVE>`: also stores [a\|b] (bf16 only) |
| `transition_generic_squeeze_residual_sm90` | forward | `gemm_kernel<MODE_RES>`: y = h Ws^T + x, residual tile TMA-loaded into the staging buffer |
| `transition_generic_bwd_gate_saveact_sm90` | backward | `gemm_kernel<MODE_GATE>`: dh = dy Ws with the saved a, b, SwiGLU backward in the epilogue |
| `transition_generic_bwd_gate_recompute_sm90` | backward | `gate_kernel`: dh, a, b over K = D, SwiGLU backward -> h, [dA\|dB] |
| `transition_generic_bwd_dxn_sm90` | backward | `gemm_kernel<MODE_OUT>`: d_xn = [dA\|dB][Wa;Wb] |
| `transition_generic_layernorm_bwd_sm90`, `..._reduce_sm90` | backward | `ln_bwd_kernel` + `reduce_cols_kernel` (PDL dependent): LN backward + residual, fixed-order affine sum |
| `transition_generic_prepare_weights_sm90` | forward | `prep_bwd_kernel`: Ws^T, [Wa;Wb]^T and TF32-rounded copies, chosen by a job mask, one launch |
| `transition_generic_h16_absmax_sm90`, `transition_generic_h16_apply_sm90` | forward | the fp16-intermediate scales of the large-row fp32 forward (see Numerics) |
| `transition_generic_swiglu_fp32_sm90`, `transition_generic_bwd_swiglu_fp32_sm90` | forward_train / backward | elementwise SwiGLU / SwiGLU backward of the small-row fp32 cuBLAS plan |
| `transition_fwd_f32io_sm90` | forward | `transition_fwd_f32io` (`wide/kernels/transition_fwd_f32io.cu`, bound by `wide/f32io.cu`): the fp32 forward at D 64 / 128 in one launch; the `SAVE` build (D 128, training) also writes xn, rstd, c1 (see below) |
| `transition_fwd_f32xs_sm90` | forward | `transition_fwd_f32xs` (`wide/kernels/transition_fwd_f32xs.cu`): the fp32 forward at D 256 in one launch, xn in shared memory; inference and the saving build |
| `transition_lnsg_f32_sm90` | forward | `transition_lnsg_f32` (`wide/kernels/transition_lnsg_f32.cu`): fp32 D 512, LayerNorm inside the expand GEMM, fp16 h (scaled); the squeeze is `transition_generic_squeeze_residual_sm90` (`squeeze_res_h16`) |
| `transition_f32_forms_stats_sm90`, `transition_f32_forms_apply_sm90` | forward | `f32_forms_stats` / `f32_forms_apply` (`wide/f32io.cu`): the fp16 weight forms and the four device scales of the fp32 forwards, two launches |
| `transition_bwd_f32dx_sm90`, `transition_f32_part_reduce_sm90` | backward | `transition_bwd_f32dx` (`wide/kernels/transition_bwd_f32dx.cu`): fp32 D 128 dgrad, TF32 (dh, a, b, SwiGLU backward, d_xn, LayerNorm backward, residual) + `f32_part_reduce` (fixed-order dgamma / dbeta) |
| `transition_bwd_f32dw_sm90`, `transition_f32_dw_reduce_sm90` | backward | `transition_bwd_f32dw` (`wide/kernels/transition_bwd_f32dw.cu`): fp32 D 128 weight gradients, TF32, per hidden slice on chip + `f32_dw_reduce` (fixed-order replica sum) |
| `transition_expand_swiglu` | forward | Triton `transition_fwd_kernel` (`triton/main.py`) |
| `transition_squeeze_residual`, `transition_squeeze_residual_splitk_reduce` | forward | Triton `_squeeze_residual_kernel` and its split-K sum `_split_k_residual_kernel` (`triton/residual.py`) |
| `transition_bwd_squeeze_swiglu` | backward | Triton `_squeeze_swiglu_bwd_kernel` (`triton/training.py`) |

The weight-gradient GEMMs of the wide and generic paths, the generic small-row plans and the Triton backward's dx / dW products are
cuBLAS (`torch.mm` / `addmm`), not engine kernels.

## Design: the `cuda` backend

`kernels/transition/cuda/__init__.py::transition_sm90a` takes the first build that serves the call:

0. fp32 with TF32 allowed at the f32io shapes (`F32_SHAPES` inference, `F32_TRAIN_SHAPES` training): `fused_wide_sm90a.transition_f32_sm90a`
   (below).
1. `fused_generic_sm90a`, if `prefers_generic` (bf16 only; at few rows the row-tile-per-CTA builds leave SMs idle). Row limits per D,
   (inference, training): D64 (3072, 3072), D128 (6144, 3072), D256 (6144, 12288), D384 (16384, no limit), D512 (16384, no limit), D768 (16384, no limit); D384 and D512 training also have no limit (the generic step ties or beats the wide one from 16384 rows up). D64
   inference never prefers it; D128 inference prefers it up to 512 rows (n 2) / 4096 rows (n 4).
   D768 inference: the wide D768 build is the training structure (it writes a / b and packs [Wa; Wb] per call) and measured 1.6 - 2.1x
   the generic kernels at 1024 - 8192 rows (H100, CUDA graph: 1024 rows 47.9 / 23.4 us, 2048 63.2 / 33.9, 4096 79.7 / 53.9), so no
   requirement row reaches it at inference. D768 training: the generic forward saves xn / a / b for its backward, so it serves the whole
   training step at every row count; the step (forward + backward, CUDA graph, 2026-11-18) is 1.2 - 1.85x faster than the wide build at
   1024 - 32768 rows (1024 rows 89 / 166 us, 2048 130 / 211, 4096 202 / 275, 8192 363 / 457, 16384 665 / 786, 32768 1274 / 1446).
   D384 / D512 training (2026-11-18, same measurement; rows 16384 .. 589824): the generic step ties the wide build at D384 (within 3 %; 5 - 14 %
   faster at 24576 - 65536 rows) and is 8 - 17 % faster at D512 (n 2: 16384 rows 362 / 425 us, 65536 1248 / 1398, 147456 2727 / 3000, 589824
   10708 / 11626; n 4 similar), so both have no training limit. Left as is: D256 (the wide build is 14 % faster above 16384 rows), D64 / D128
   n 4 (limit 3072 holds); D64 n 2 would gain 5 - 16 % at 4096 - 8192 rows (not a requirement row size).
   Chunked inference at D384 / D512 (a call whose hidden h exceeds 16 GiB, e.g. OpenDDE's 3968^2 structural pair): each block's squeeze writes
   into its rows of the one output (`fwd_into` in `wide/bind.cu`, `_fwd_into_launch`), no copy of the block (was 12 DtoD copies, 12.5 % of the
   call): 3456 / 3968 tokens 45.8 / 60.5 ms -> 40.1 / 53.2 ms, output bits identical.
2. `fused_sm90a`: D128, hidden 256 or 512, bf16, rows a multiple of 128.
3. `fused_wide_sm90a`: D 64 / 256 / 384 / 512 (n 2, 4) and D768 (n 2), bf16, rows a multiple of 128.
4. `fused_generic_sm90a`: D a multiple of 64 up to 1024, hidden a multiple of 128, any row count, bf16, or fp32 when TF32 is allowed.

`None` (no build takes the call) becomes `BackendUnsupported` in the module; a build / load failure of the chosen build raises
`_nvcc.KernelBuildError` (no fallback to the next build). Inference vs training is decided at the entry (grad mode and an
operand that requires grad), not inside the autograd Function, so a no-grad call never runs the saving build.

### D128 fused (`fused_sm90a`)

Forward: a persistent CTA per 128-row tile (grid = SM count, compiled in), two consumer warpgroups of 64 rows. Weights stream through a
two-slot TMA ring of 64-unit hidden chunks ([Wa_j; Wb_j] 32 KB + Ws^T_j 16 KB per slot). Per chunk: `[a|b] = xn [Wa_j; Wb_j]^T` as one
`m64n128` chain; `h_j = bf16(silu(a) b)` is formed directly in the wgmma A-fragment registers (the m64n64 C fragment is the m64k64 A
fragment); `acc += h_j Ws^T_j` as an RS `m64n128` accumulated over all chunks; `out = bf16(x + acc)`. The [M, n*128] SwiGLU activation
never reaches HBM. LayerNorm runs in the A-fragment layout with xn kept in registers (`LNFRAG=1`; the hidden-chunk loop must be unrolled,
`RSMASK` bit 8, or ptxas aliases the loop-carried RS operand). Both the inference and the saving (training) build run the chained loop
(`CHAIN=1`): the next tile's LayerNorm runs before this tile's last squeeze, and this tile's residual add and store run under the next tile's
first expand, so a tile boundary keeps the tensor core as busy as any other chunk; the two warpgroups take strict turns on the tensor core
(squeeze j + expand j + 1), each doing its SwiGLU in the other's turn; `[Wa_j; Wb_j]` and `Ws^T_j` are two rings with their own barriers,
each slot refilled by the warpgroup that retires it last. The sigmoid is `0.5 + 0.5 tanh(a / 2)`, one MUFU operation (`SIGMOID_TANH=1`, all
builds of the family). The saving build also writes rstd, `c1 = mean * rstd`, and xn (staged in shared memory, stored by TMA). Recomputing xn
in the backward instead of saving it was measured slower and dropped.

`CHAIN=0` keeps the plain loop for comparison. Against it (with the two-operation sigmoid) the chained inference build is bit-identical without
`SIGMOID_TANH` and as accurate against fp64 with it. Time of the kernel alone relative to the plain loop, warm graph replay, 128 to 589 824
rows: inference 0.82-0.91 (n 4), 0.86-0.94 (n 2); saving 0.80-0.94 (n 4), 0.75-0.89 (n 2). The n = 2
resident-weight 64-row build (`r64`, same sigmoid) is no faster (equal from 147 456 rows, 1-3 % slower below), so by default it only serves row
counts that are not a multiple of 128 (from `R64_MIN_ROWS`).

After any edit of the chained loop compile with `-Xptxas -v` and look for C7514: a wgmma group in flight over a loop back-edge or over the
"another tile?" branch makes ptxas serialise every wgmma of the kernel (18-30 % slower). Tried and dropped on this loop: split a / b
accumulators (+9 %), three weight slots (+7 %), weight refills issued after the SwiGLU instead of at the retirement (half of the gain lost),
no turns (half lost), turns with one shared barrier per weight slot (+30 %), the chained loop with the two-operation sigmoid (+1..4 %).

In a `PairformerBlock` (inference) the pair Transition runs inside `kernels/pair_block/cuda/tail_transition_sm90.cu`, fused with the ending
node's tail, not in this kernel. It keeps its own schedule (a producer warpgroup, six 16 KB weight slots, the next 32 hidden units' `[a | b]`
under this SwiGLU) and shares the one-operation sigmoid, so its output equals the unfused modules' bit for bit. Two ports of the chained loop
into it were bit-identical but slower, and were dropped (kernel alone, against the kept schedule, L 64 to 1024):
- one chain with the gate and the out-projection as two more links in the `[Wa; Wb]` ring: +9..+29 %. A tile boundary is then a run of short
  dependent steps (two LayerNorms, gate, projection, residual) that neither the other warpgroup nor the two-slot ring can hide;
- a third warpgroup that runs the tail of tile i + 1 under the transition of tile i: +3..+24 %. The registers left to it (88 a thread)
  force the gate into 16-column pieces, each of which queues behind the transition's wgmma, and shared memory has no room for a third
  pair buffer.

HGMMA instructions the SASS must hold (ptxas 12.9 can drop a wgmma whose accumulators were never defined): `transition_fwd_fused` 108 (n 4),
60 (n 2); `tail_transition_sm90` 176, and 184 with the split gate.

Backward: one launch with two roles, no cluster. DW CTAs (2n hidden slices x `dw_repl` replicas) keep one slice's Ws / Wa / Wb resident
(48 KB), recompute dh, a, b for their rows, and accumulate dWa_s, dWb_s and dWs^T_s (96 fp32 accumulators per thread). DX CTAs stream
all hidden chunks through a two-slot ring, form dA / dB as bf16 in A-fragment registers and accumulate d_xn with an RS `m64n128` over
the packed [Wa; Wb]; the LayerNorm backward, the residual and the dgamma / dbeta partials follow in the same fragment layout. Partials
are one private row per warp / CTA, summed by `reduce_partials`: no atomics, a replay is bit-identical. A cluster design that split the
hidden axis and reduce-scattered d_xn through DSMEM was 2.5x slower and was dropped.

From 16 384 rows at n 4 and 65 536 at n 2 (`kWgspecMinRows`) the backward runs `transition_bwd_fused_wgspec`
(`transition_fused_bwd_wgspec_sm90a_kernel.cu`), the same roles and contract with three warpgroups per CTA and the registers split by
`setmaxnreg`. DW: two warpgroups gate 64-row tiles in turn, the third holds all 192 accumulators and only issues wgmma, so the tensor core
works on one tile while the next is gated. DX: two warpgroups run the chunk products and refill the weight ring themselves; at the end of a
tile they put bf16(d_xn) over the dead xn tile, and the third runs the LayerNorm backward + residual behind them (at n 4 all twelve warps
share the last tile). The bf16 kernel was bound by the serial product -> gate -> product chain of each warpgroup, not by L2 -> SM traffic
(a probe that never reloads the weights is < 1 % faster). Kernel time (graph, L2 flushed, both with
the two-operation sigmoid) against `transition_bwd_fused`: n 4 0.96 / 0.91 /
0.87 / 0.83 at 128^2 / 256^2 / 512^2 / 768^2 rows, n 2 0.95 / 0.88 / 0.88 at 256^2 / 512^2 / 768^2. Below the row bounds a DX CTA has only a
few tiles and the two-warpgroup kernel is as fast or faster (n 2 at 192^2: 0.92). Measured and dropped: sharing the last tile at n 2 (+2 % at 512^2), a four-row
epilogue (spills), 72 registers for the epilogue warpgroup (the product warpgroups fall to 216 and their wgmma serialise). Both kernels recompute the gate with the
forward's one-operation sigmoid (`SIGMOID_TANH`).

### Other widths (`fused_wide_sm90a`)

| D | forward | backward |
|---|---|---|
| 64 | one fused kernel (2 CTAs / SM); inference at a multiple of 64 rows: 64-row tile builds, LN in fragment layout, 3 or 2 CTAs / SM (`_d64_variant`) | fused two-role kernel + partial reduction (26 weight replicas at n 2, 16 at n 4) |
| 256 | one fused kernel | `gate` -> fp32-output cuBLAS dW GEMMs -> `dxln_partials` (d_xn + LN backward) -> `reduce_affine` |
| 384, 512 | `ln_swiglu_gemm` (LN inside the expand GEMM, xn tile resident per 128-row block) + `squeeze_gemm` | `gate` -> cuBLAS dW -> cuBLAS d_xn -> `ln_bwd` (compact build at the D512 saved row counts) |
| 768 (n 2) | inference above 16384 rows only (training and the smaller inference calls run the generic build, see `prefers_generic`): `ln_fwd` + split expand that saves h, a, b + `squeeze` | `gate_saved` (dh GEMM only) -> cuBLAS dW -> cuBLAS d_xn -> `ln_bwd` |

At D >= 256 a single fused backward does not fit (the dW accumulators exceed the register file), so h and [dA|dB] round-trip HBM.
D384 keeps the forward's h for the backward (`save_h_enabled`); D512 keeps a / b only at 384^2 and 768^2 rows (`save_ab_enabled`).

### fp32 (`fused_wide_sm90a.transition_f32_sm90a`, the f32io family)

fp32 activations take the bf16 builds' structure; every kernel is bound by `wide/f32io.cu` (one extension per (D, n)). Shapes:
`F32_SHAPES` (inference: D 64 / 128 with n 2 / 4, D 256 / 512 with n 2) and `F32_TRAIN_SHAPES` (training: D 128 / 256 / 512, n 2 -- the
float32 train requirement rows, the diffusion head's conditioning pair Transitions). The token-stream fp32 rows (D 384 / 768, n 2, up to
2048 rows) stay on the generic build, as the bf16 inference rows of those shapes do (`prefers_generic`).

| D | forward (inference and the saving training build) | backward (training) |
|---|---|---|
| 64, 128 | `transition_fwd_f32io`: one fused kernel | D 128: `transition_bwd_f32dx` + `transition_bwd_f32dw` (from 65 536 rows), else generic |
| 256 | `transition_fwd_f32xs`: one fused kernel | generic recompute: `gate` -> cuBLAS TF32 dW -> `dxn_gemm` -> `ln_bwd` |
| 512 | `transition_lnsg_f32` (LayerNorm inside the expand GEMM, h fp16) + generic `squeeze_res_h16` | generic recompute (the bf16 D 512 structure) |

- `transition_fwd_f32io` (D 64 / 128): the D64 forward's structure (LNFRAG) with fp32 x / y: a persistent CTA per 64-row tile per consumer
  warpgroup; the fp32 x tile is TMA-loaded as 32-column 128-B-swizzled blocks, the LayerNorm runs in fp32 in the wgmma A-fragment layout and
  leaves xn in registers as fp16; [Wa_j; Wb_j] and Ws^T_j (fp16) stream through a two-slot TMA ring; SwiGLU on the fp32 accumulators goes
  straight into the A fragments of the squeeze; y = x + acc in fp32 over the x tile, one TMA store per half. Builds (`_f32_variant` picks
  1): D64 `<HS 64, 1 WG, 1 x buffer, 3 CTAs / SM>`, D128 `<HS 64, 2 WGs, 2 x buffers, 1 CTA / SM>`; the D128 `SAVE` build also writes xn
  (fp32), rstd and c1 for the backward.
- `transition_fwd_f32xs` (D 256): the bf16 D256 kernel's row split -- a 128-row tile, two warpgroups of 64 rows, the 64 x 256 output
  accumulator held across all hidden chunks (HS 32): [a|b] = xn [Wa_j; Wb_j]^T SS, h_j into the squeeze's A fragments, acc += h_j Ws^T_j RS.
  The fp32 x tile (128 KB) does not fit next to the three-slot weight ring, so the LayerNorm reads x from global memory (warp per row) and
  leaves xn in shared memory as fp16; the residual re-reads x in the fragment layout and y is stored directly (32-byte sectors per quad).
- `transition_lnsg_f32` (D 512): the bf16 `ln_swiglu_gemm` with fp32 x: a CTA per 128-row block, the LayerNorm (from global) into a
  resident fp16 xn tile, every 64-hidden-unit N tile of the block against it (16 KB weight slabs through a four-stage ring), h16 = h / s_h
  staged and TMA-stored; the squeeze with the residual is the generic `squeeze_res_h16`.
- Weight forms: `forms` (`f32_forms_stats` + `f32_forms_apply`) makes Wa16, Wb16, (Ws / s_ws)^T fp16 and the scales; inference caches
  them per parameter version (`param_forms`), training makes them once per step.
- `transition_bwd_f32dx` (D 128 dgrad, TF32): the DX role of the bf16 D128 backward. A 128-row tile per CTA (producer + two consumer
  warpgroups), hidden chunks of 32 units through a two-slot ring (Ws^T_j, [Wa_j; Wb_j], [Wa_j; Wb_j]^T: 80 KB per slot) next to the
  resident xn tile; per chunk dh (RS, dy in A-fragment registers loaded once per tile and rounded to nearest TF32), [a|b] (SS), the SwiGLU
  backward in the accumulators, and d_xn += [dA|dB] [Wa_j; Wb_j] as an RS m64n128 whose A fragments are the dA / dB accumulators. A TF32 A
  fragment holds k-step columns (q, q + 4), a C fragment (2q, 2q + 1): the RS B operands (Ws^T over d, [Wa; Wb]^T over the hidden units) are
  stored with their K columns permuted per 8 as (0, 2, 4, 6, 1, 3, 5, 7) (`_k8_perm`). LayerNorm backward + residual in the fragment
  layout; dgamma / dbeta: one private global row per warp, `f32_part_reduce` sums them in a fixed order.
- `transition_bwd_f32dw` (D 128 wgrad, TF32): the DW role. CTA b owns hidden slice b % 8 (32 units, Ws^T_s / [Wa_s; Wb_s] resident, 48 KB)
  and every (b / 8)-th 128-row tile; per tile it recomputes dh, a, b, writes h, dA, dB transposed to shared memory ([hidden][rows]: TF32
  wgmma reads only K-major operands and the contraction runs over the rows), then each warpgroup accumulates its d half of
  dW_ab^T = xn^T [dA|dB] and dW_s = dy^T h, the xn^T / dy^T A fragments read from the row-major tiles. Per-CTA partials; `f32_dw_reduce`
  sums the replicas in a fixed order. h and [dA|dB] never reach memory (the generic backward writes and re-reads 3 x M x HID fp32).
- Measured and dropped: a TF32 d_xn GEMM with the LayerNorm backward in its epilogue (the bf16 D256 `dxln`, as a generic `MODE_LNB`) was
  slower than `dxn_gemm` + `ln_bwd` (768^2 rows: D 128 1.12 against 0.99 ms, D 256 2.67 against 1.91 ms: the row epilogue does not overlap
  the GEMM); a 128-unit generic gate tile (faster at D 128, slower at D 256 / 512); an L2 prefetch of the next tile and a warpgroup skew
  in the dgrad kernel (both slower). Open: both D128 backward kernels are bound by L2 -> SM traffic (fp32 weights streamed per 128-row tile
  in dgrad; every row tile read by all 8 hidden slices in wgrad); TMA multicast over a cluster is the next step.

### Generic (`fused_generic_sm90a`, sources `generic_sm90a/`)

One persistent GEMM skeleton (`tr90.cuh`): a producer warpgroup (`setmaxnreg` 40) TMA-loads 128-B-swizzled K-major slabs through an
mbarrier ring; two consumer warpgroups (`setmaxnreg` 232, 64 rows each) run wgmma SS with fp32 accumulators. bf16 uses wgmma k16, fp32
uses TF32 wgmma k8. The ragged tail of the last 128-row tile is zero-filled by TMA on load and clipped on store. Output tile width is
`pick_width` (256 / 192 / 128 / 64 columns: the fewest waves) so a few rows still fill the GPU. bf16 outputs are staged in shared memory
and stored by TMA; fp32 outputs are stored directly. Launches are chained with programmatic dependent launch.

- Forward: `ln_fwd` -> SwiGLU GEMM -> squeeze GEMM with the residual. bf16 training uses `SWIGLU_SAVE` (keeps [a|b] and h from the fp32
  accumulators). LayerNorm inside the expand GEMM was built and measured 5-25 % slower at 768 .. 12288 rows; it stays a separate kernel.
- Backward, bf16 (a|b saved): `MODE_GATE` (dh = dy Ws, Ws read as stored, MN-major) -> d_xn (cuBLAS over a concatenated [Wa; Wb] at
  <= 12288 rows, else `gemm<OUT>` reading Wa / Wb as stored) -> `ln_bwd` + `reduce_cols`. The dW GEMMs (dWs = dy^T h, [dWa; dWb] =
  [dA|dB]^T xn) run on a side stream at small rows (`_DW_ASIDE_ROWS`; above it, in line; there is no switch).
- Backward, fp32 (recompute): `prep_bwd` (Ws^T, [Wa;Wb]^T, rounded copies; fp32 training makes all copies once per step in the forward)
  -> `gate_kernel` -> `gemm<OUT>` -> `ln_bwd` + `reduce_cols`; dW by cuBLAS. TF32 wgmma cannot read an M-major operand, which is why dW
  stays cuBLAS.
- fp32 plan switches by shape: training with rows <= min(d, 2048) and d >= 512 uses cuBLAS TF32 for [a|b] and the squeeze around the
  hand `ln_fwd` / `swiglu_f32` (and `swiglu_bwd` in the backward); fp32 inference uses the squeeze as cuBLAS `addmm` at <= 512 rows.

### `triton` backend

`transition_residual` (`triton/residual.py`): the input LayerNorm that also returns the residual (`trimul_inproj` `input_ln_residual`,
so the residual and LN gradients meet in one LN backward), the expand-SwiGLU kernel over a row-interleaved [Wa; Wb] (one dot of N =
2*BLOCK_N produces a and b side by side), and the squeeze with the residual in its epilogue (split-K plus an ordered sum when the tiles do
not fill the SMs). Training stores a and b in the activation dtype (fp32 activations above 4096 rows: fp16 divided by a device scale
derived from the same bound as the CUDA h16 path, `residual.half_scale`); the
backward kernel reads them, computes dh and the gate, and writes [dA|dB] so dx and [dWa; dWb] are single stacked cuBLAS GEMMs. Any width;
bf16 / fp16 / fp32 activations; parameters cast to the activation dtype.

## `TransitionAF2` (AlphaFold 2's pair transition)

`modules.TransitionAF2` (`Transition(model="af2")`) is a different function, not a parameter of the above:

    h = LN(x)                                   # ln_in (input_layer_norm), affine, fp32-pinned
    y = x + (relu(h W_1^T + b_1) W_2^T + b_2)   # expand (transition1), squeeze (transition2); n = 4 or 2

One expand projection, a plain ReLU, a bias on each linear layer. The SwiGLU builds above have no ReLU form and no bias slot, so the
class has its own `cuda` (sm_90a) and `triton` kernels: `kernels/transition/cuda/af2_sm90a.py` (sources `af2_sm90a/af2_90.cuh`,
`af2_sm90a/bind.cu`) and `kernels/transition/triton/af2.py`. Requirements rows: pair d 128 with n 4 (the evoformer and the extra-MSA
stack) and d 64 with n 2 (the template pair stack), `master` dtype, modes eval and train, lengths 128 .. 768 (row counts L^2).

| name | role | what it does |
|---|---|---|
| `transition_af2_gemm_sm90` | forward | `af2_gemm_kernel<BN, A_RELU>`: `h = relu(xn W_1^T + b_1)`; `<BN, A_RES>`: `y = h W_2^T + b_2 + x` (the residual tile TMA-staged into the output buffer); `<BN, A_BIAS>`: `y = h W_2^T + b_2`, the update alone (`residual=False`, no residual tile) |
| `transition_af2_gemm_bwd_sm90` | backward | `af2_gemm_kernel<BN, A_GATE, BT, COLSUM>`: `dpre = (dy W_2) * (h > 0)` and, in the same epilogue, `db_1`'s per-CTA column partials; and `<BN, A_DXN, BT>`: `d_xn = dpre W_1` -- both read the weight as stored (MN-major wgmma operand, no transposed copy) |
| `transition_af2_layernorm_fwd_sm90` | forward | `tr90::ln_fwd_kernel` (the generic Transition's row kernel): xn and, when training, rstd / c1 |
| `transition_af2_layernorm_bwd_sm90` | backward | `tr90::ln_bwd_kernel` + `reduce_cols_kernel`: LayerNorm backward with the residual, per-CTA dgamma / dbeta partials, fixed-order sum; `af2::ln_bwd_update_kernel` is the same without the residual term (`residual=False`) |
| `transition_af2_colsum_sm90`, `transition_af2_colsum_reduce_sm90` | backward | `colsum_kernel` / `colsum_reduce_kernel`: `db_2 = colsum(dy)` as per-CTA partials and a fixed-order sum; the reduce also closes `db_1` over the `A_GATE` epilogue's partials |
| `transition_af2_gemm_triton`, `transition_af2_layernorm_triton` | forward | the portable `_af2_gemm` / `_ln_fwd_kernel` (`triton/af2.py`) |

`dW_1 = dpre^T xn` and `dW_2 = dy^T h` are cuBLAS (fp32 accumulation, one rounding to the parameter dtype), as the SwiGLU backward's
are.

Design. The GEMM skeleton is `tr90.cuh`'s, trimmed to bf16 and to the four AF2 epilogues, so the LayerNorm row kernels and the tile /
staging machinery are shared and the generic Transition's own instantiations are untouched. **The ReLU mask is not saved**: `h` is zero
exactly where the pre-activation was non-positive and keeps its sign elsewhere, so the backward reads the mask off the forward's own
output and the step writes only one `[M, HID]` tensor. The two bias vectors are read in fp32 (as the LayerNorm affine is) and added to
the fp32 accumulator, so `y` and `h` are rounded once; the reference's `addmm` + residual rounds twice.

**`db_1` rides the `A_GATE` epilogue** (`COLSUM`), so `dpre` is written once and read once (by the `dW_1` GEMM) rather than three times.
The epilogue already holds the tile's `dpre` in the wgmma accumulators: each thread adds its two rows of a column pair, the eight lanes
of a column (`lane >> 2`) meet in a butterfly over lanes 4 / 8 / 16, the four warps meet in a `[4][NW]` fp32 shared scratch, and the
warpgroup accumulates the tile's column sums into its own row of a `[2 * grid][HID]` fp32 buffer -- one row per consumer warpgroup,
zeroed by the CTA itself at entry, so there is no memset launch and no atomic. `colsum_reduce_kernel` sums the `2 * grid` rows in a
fixed order on the parameter-gradient stream. Every step of that tree is fixed (the lane butterfly, the warp order, the CTA's own tile
order, the final row order), so a replay is bit-identical, which `tests/gpu/test_transition_af2_h100.py` asserts on every gradient.
The partials come out of the operand ring's shared-memory budget, which costs the `BN` 128 gate one of its six stages (`K` is one
`BK` block wide there: not measurable). The sum takes the fp32 accumulator value, before the bf16 rounding `dpre` itself takes, so
`db_1` is if anything a rounding better than the column sum it replaces.

What it cost and bought, per kernel (CUDA graph replay, `self_device_time` per replay, L 215 / d 128 n 4): the gate pays 46.3 -> 53.6
us for the epilogue's extra work, and `colsum` falls 167.5 -> 8.7 us (it now serves `db_2` alone); the step is 0.373 -> 0.245 ms. At
L 256 / d 128 n 4 `colsum` falls 245.8 -> 12.3 us and the step 0.517 -> 0.318 ms. The parameter-gradient branch (111 us at L 215) is
no longer the critical path: the `gate` -> `dxn` -> `ln_bwd` chain is (144 us).

`db_2 = colsum(dy)` has no epilogue to ride (`dy` is an input, and the gate reads its tile once per hidden tile), so it stays a pass of
its own -- but a latency-bound one, so `colsum_kernel` now gives a thread 8 consecutive columns read as one 16-byte load and takes four
CTAs per SM, where it used to give a thread one column and 2 bytes a row.

Open, in the order the profile ranks them (L 215 / d 128 n 4, us per replay): `ln_bwd` 47.2 and the `d_xn` GEMM 40.2 are the step's
critical path now, and both are 2 - 3x their own HBM traffic (`ln_bwd` moves 4 x [M, D] in 47 us where the DRAM bound is ~16);
`colsum_reduce_kernel` is 23.5 us of the parameter-gradient branch for want of `reduce_cols_kernel`'s row-group shape (that branch is
no longer critical, so it does not show in the step). The forward is left as it is -- `ln_fwd` 10.4 us of a 70 us forward that is
already 2.4x AlphaFold 2's, and the generic Transition measured LayerNorm-inside-the-expand-GEMM 5 - 25 % slower -- and so is the tile
width, which `pick_bn`'s wave-cost rule chooses without a launch-config table.

### `residual=False`: the update on its own

`forward(x, residual=False)` returns the **update** `transition(x)` rather than `x + transition(x)`, on all three backends. The pair
activations of an AlphaFold 2 trunk are a **residual stream**: writing `x + update` back as bf16 resolves the update only to
`ulp(|x|)`, not to its own magnitude, so a small update is quantised against a large carrier. Over the 48 evoformer blocks that is
`sqrt(48) * 2^-9 ~ 1.4 %` predicted and 2.3 % measured, and it is enough to take the design gradient `d(mean pLDDT)/d(soft sequence)`
from cosine 0.998 against the JAX reference to 0.837 -- where the control, JAX against itself at the other matmul precision, is 0.988.
It is not the seam and not the kernels' arithmetic (on the `pytorch` backend the connected gradient is the port's to 12 digits, and
every kernel is at or below its own bf16 reference). A caller that keeps the stream in fp32 and adds the update there does not pay it.

- Forward: `A_BIAS`, `A_RES`'s epilogue without the residual add (`squeeze_bias`). The bias still lands on the fp32 accumulator, so
  the update is rounded once, to its own magnitude. It needs no residual tile and so does not stage one -- it is a non-`SECOND` mode,
  and `A_RES` is untouched.
- Backward: `af2::ln_bwd_update_kernel` (`ln_bwd_update`), `tr90::ln_bwd_kernel` with the `+ dy` residual term and its operand
  dropped; `dx` is then the LayerNorm backward's own term and the caller adds the cotangent on its side. `tr90.cuh` is included,
  never edited, so the residual form keeps running tr90's kernel. The gate, `d_xn` and all four parameter gradients are the same
  either way (the parameter gradients never see the residual).
- `residual=True` -- the default, and every requirements row -- is **bit-identical** to the same call before the flag existed, by
  construction and not only by measurement: it reaches the same `af2_gemm_kernel<BN, A_RES, false, false>` and the same
  `tr90::ln_bwd_kernel`, and the new code is a different template instantiation and a different `__global__` that path cannot enter.
  The one edit inside shared code is `fmaxf(v0 + b1.x, 0.f)` written as an add then an `fmaxf` (no FMA to fuse), so `A_RELU` is
  unchanged. On the Triton backend `MODE_BIAS` is a new branch of an existing constexpr chain and `RESIDUAL` is a `tl.constexpr` that
  folds away.

Widths: `d_hidden` a multiple of 64 up to 1024, hidden a multiple of 64, any row count (the ragged tail of the last 128-row tile is
zero-filled by TMA on load and clipped on store, so L = 215 needs no caller padding). bf16 activations; bf16 or fp32-master parameters
(cast inside, their gradients fp32). `triton/af2.py` is the portable fallback (any width, bf16 / fp16 / fp32, fixed 64x64x64 tiles, no
tuning table): on an H100 the `cuda` backend takes the call.

The backward's four parameter gradients (two row-reduction cuBLAS GEMMs, the `db_2` column sum and the `db_1` partial reduce) run on a
second stream next to the `dxn` -> `ln_bwd` chain that `dx` needs; inside a CUDA graph that is a parallel branch. The kernels and their
inputs are the same, so the values do not change: at L 215 / d 128 it took the step from 0.410 to 0.373 ms, at d 64 from 0.144 to
0.120 ms. That branch was then the step's critical path -- `colsum` alone was 37-39 % of the backward's kernel time against the
`dxn` -> `ln_bwd` chain's 30 % -- which is what the fused `db_1` removed.

Read this module by rms, not by max. One hidden unit in a few thousand has a pre-activation within a bf16 ulp of zero and flips sides
of the ReLU kink; that element alone moves by O(1) in `d pair`, in every implementation including AlphaFold 2's own fp32 run against
float64.

### Accuracy (released AlphaFold-Multimer v3 weights, L = 215, relative rms against a float64 reference)

| | `y` | `d pair` | `d expand.weight` | `d expand.bias` | `d squeeze.weight` | `d squeeze.bias` | `d ln_in.weight` | `d ln_in.bias` |
|---|---|---|---|---|---|---|---|---|
| d 128, n 4, AF2 / XLA fp32 | 1.97e-4 | 2.94e-3 | 5.35e-3 | 8.24e-3 | 3.02e-4 | 8.6e-9 | 8.17e-3 | 7.89e-3 |
| d 128, n 4, AF2 / XLA bf16 | 5.74e-4 | 3.80e-3 | 6.95e-3 | 1.15e-2 | 9.68e-4 | 7.99e-4 | 9.24e-3 | 9.78e-3 |
| d 128, n 4, `pytorch` | 4.87e-4 | 3.80e-3 | 6.94e-3 | 1.12e-2 | 7.19e-4 | 7.99e-4 | 9.13e-3 | 9.54e-3 |
| d 128, n 4, `cuda` | 3.76e-4 | 3.43e-3 | 6.23e-3 | 9.94e-3 | 5.80e-4 | 5.54e-4 | 9.26e-3 | 1.04e-2 |
| d 128, n 4, `triton` | 3.76e-4 | 3.43e-3 | 6.24e-3 | 9.98e-3 | 5.80e-4 | 5.54e-4 | 9.22e-3 | 1.05e-2 |
| d 64, n 2, AF2 / XLA bf16 | 3.24e-4 | 2.23e-3 | 1.01e-2 | 1.87e-2 | 9.18e-4 | 9.31e-4 | 8.98e-3 | 1.54e-2 |
| d 64, n 2, `pytorch` | 2.82e-4 | 2.22e-3 | 1.01e-2 | 1.73e-2 | 7.78e-4 | 9.31e-4 | 8.72e-3 | 1.37e-2 |
| d 64, n 2, `cuda` | 2.25e-4 | 2.09e-3 | 9.34e-3 | 1.69e-2 | 6.72e-4 | 6.89e-4 | 7.73e-3 | 1.46e-2 |
| d 64, n 2, `triton` | 2.25e-4 | 2.09e-3 | 9.34e-3 | 1.69e-2 | 6.72e-4 | 6.89e-4 | 7.73e-3 | 1.46e-2 |

The kernels are at or below the `pytorch` reference's own bf16 error everywhere, and below AlphaFold 2's bf16 run; the forward and the
squeeze gradients gain from the single rounding of the bias-and-residual epilogue. The `d pair` **max** reads 1.19e-1 (`cuda`),
1.19e-1 (`pytorch`) and 1.23e-1 for AF2's own **fp32** run: the ReLU kink, not the kernel.

### Speed (H100, CUDA graph replay against AlphaFold 2's jitted XLA at bf16 -- what BindCraft runs; forward / forward+backward, ms)

| | AF2 / XLA bf16 | `pytorch` | `cuda` | `triton` |
|---|---|---|---|---|
| L 215, d 128, n 4 | 0.169 / 0.395 | 0.164 / 0.653 | **0.070 / 0.245** | 0.128 / 0.449 |
| L 215, d 64, n 2 | 0.106 / 0.208 | 0.095 / 0.419 | **0.031 / 0.117** | 0.058 / 0.239 |
| L 256, d 128, n 4 | 0.206 / 0.475 | 0.228 / 0.923 | **0.095 / 0.318** | 0.171 / 0.598 |
| L 256, d 64, n 2 | 0.110 / 0.301 | 0.133 / 0.564 | **0.040 / 0.144** | 0.078 / 0.285 |

The forward is 2.4 - 3.4x AlphaFold 2's own and 2.3 - 3.3x the reference; the step is 1.6 - 3.9x the reference and 1.49 - 2.09x
AlphaFold 2's. There is no longer a width or a length where the step loses: with `db_1` folded into the `A_GATE` epilogue the backward
moves `dpre` twice (the gate writes it, the `d_xn` GEMM and the `dW_1` GEMM read it) rather than four times, and d 128 / n 4 at L 256 --
the one case that read 0.90x AlphaFold 2 -- is 1.49x it. XLA's own backward is not helped by the all-ones cotangent this harness
differentiates: AF2's module measured 0.385 ms with a random cotangent against 0.388 ms with `jax.grad(sum(...))` at L 215 / d 128, so
the comparison stands as it is.

## Numerics

- LayerNorm statistics in fp32; the engine kernels round xn to the activation dtype before the GEMMs (as the reference).
- The D128 / D64 kernels compute sigmoid as `rcp.approx(1 + ex2.approx(-a log2 e))`; the wide widths use a `tanh.approx` sigmoid.
- h goes into the squeeze rounded once from the fp32 accumulator. dW accumulate in fp32 and are rounded once to the weight dtype (fp32
  for fp32 masters). dgamma / dbeta are summed in a fixed order everywhere on the `cuda` backend: replays are bit-identical.
- fp32 activations: every operand the TF32 MMA reads next (xn, h, dA / dB, the weights) is rounded to nearest TF32 where it is produced;
  truncation by the tensor core was a one-sided error. fp32 needs TF32 allowed (`allow_tf32` or matmul precision not `"highest"`);
  the measurement's PyTorch reference runs with TF32 allowed too.
- fp32 forwards of the f32io family (inference and training): the products run on fp16 tensor cores with fp32 accumulation. fp16 has
  TF32's 10-bit mantissa and rounds to nearest, so xn, Wa, Wb, h and Ws are rounded as the TF32 path rounds them; four device scales
  (`_f32_forms`: xn, [Wa, Wb], h, Ws) keep each fp16 operand below 30000 (all 1 for ordinary weights). The saved xn is the fp16 operand
  times s_x rounded to nearest TF32: the backward's TF32 products read the value the forward multiplied. The backward (gradients have
  no static bound) runs on native TF32 tensor cores; the D128 kernels round dy to nearest TF32 where it enters an MMA (the generic gate
  lets the tensor core truncate it), which halves the gradient error against the fp64 reference (768^2 rows: dx 2.3e-4 against 4.1e-4).
- fp32 at >= 16384 rows keeps h in fp16 between the two GEMMs (`_fwd_h16`): `h16_absmax` / `h16_apply` compute device scales from
  `bound = (sqrt(D) max|gamma| + max|beta|) * max row L1 of Wa, Wb` so h and Ws stay inside fp16's range (scale 1 for ordinary weights).
- The fp32 small-row training plan (cuBLAS) and the hand-kernel inference are two TF32 GEMM plans: the no-grad forward is not bit-equal to
  the training forward at those shapes.
- The Triton fp32 path uses IEEE dots unless torch allows TF32, then TF32 operands rounded once (`kernels/_tf32.py`).

## Launch configs

`kernels/transition/configs/h100_sm90.json`: `transition_fwd_residual_sm90_cuda` / `transition_bwd_residual_sm90_cuda` (D128 fused:
`ctas` and `dw_repl` per (M bucket, ND, SMS); candidates from `transition_candidates`, default `ctas = SMs`, `dw_repl` 8 at n 4, 15 at
n 2, 13 in the n 2 backward from 65 536 rows) and the three Triton ops `transition_expand_swiglu_triton`, `transition_squeeze_residual_triton`,
`transition_bwd_squeeze_swiglu_triton`. Top 4 per (dtype, shape bucket), rank 1 by default. The wide and generic builds have no table:
their schedules are compile-time constants and the shape rules above.

## Limits (`_supports_cuda`, `_supports_triton`)

- `cuda`: H100 (sm_90) CUDA tensors (A100 (sm_80): `_supports_cuda_sm80`, `kernels/transition/cuda/fused_sm80.py`,
  `fused_wide_sm80.py`); `x [..., d_hidden]`, non-empty; affine LayerNorm; bf16 or fp32 activations; the three projections
  share one dtype (bf16 or fp32). Otherwise some build must take the shape: generic needs d a multiple of 64 up to 1024 and hidden a
  multiple of 128, and fp32 needs TF32 allowed.
- `triton`: CUDA tensors, bf16 / fp16 / fp32, same affine / shape checks; any width.
- A `dead` instance returns the input in inference on every backend.
- `TransitionAF2.cuda`: H100 (sm_90) CUDA tensors, bf16 activations, affine LayerNorm and both linear biases present, `d_hidden` a
  multiple of 64 up to 1024, hidden a multiple of 64, the two matrices sharing one dtype (bf16 or fp32); any row count. Other cards and
  other activation dtypes run `TransitionAF2.triton` (CUDA tensors, bf16 / fp16 / fp32, any width).

## ConditionedTransition kernels (family `conditioned_transition`)

`ConditionedTransition` itself is PyTorch-only. Its math inside the H100 token DiT block runs on the `cond_transition_token_*` rows:
`token_dit_rows.cu` (inference row passes: AdaLN rows, residual-gate + AdaLN, SwiGLU rows, QK-norm, pair LayerNorm / bias, weight
packing) and `token_dit_train_rows.cu` (training forward / backward row passes and their fixed-order partial reductions), plus
`cond_transition_gemm_swiglu_sm90` (`gemm_swiglu_sm90.cu`: the expand GEMM with SwiGLU in its epilogue, bf16 or TF32, persistent,
producer + two consumer warpgroups, `m64n256`, [Wa|Wb] packed per 256-row tile). Products not listed are cuBLAS. These are part of the
token DiT design ([token_dit.md](token_dit.md)). Two rows of the family serve other modules: `cond_transition_caller_grad_sum_sm90` /
`..._add_sm90` (`caller_sum90_k` / `caller_add90_k`) replace the sum over the samples in the `ExpandBackward0` / `AsStridedBackward0`
node of a sample-expanded (stride 0) input of the H100 fused Transition, OPM, PWA, TriMul, AttentionPairBias and atom-DiT outputs
(`integrations/token_dit_train._native_caller_output` / `_native_caller_hooks`: a dispatch mode around that one node). The leaves'
`AccumulateGrad` nodes are not hooked (their `grad += new` is ATen's `add_`, the same values; a Python hook pair and a dispatch mode
per parameter per backward cost ~50 ms of host time per training micro step of a 24-block token DiT).
`kernels/conditioned_transition/configs/h100_sm90.json` holds the Triton ops of that family.

## Opt-in FP8 (engine 3.0.0 line)

`kernels/transition/cuda/fp8_sm90a.py` (`FOLDJET_ENGINE_TRANSITION_FP8=calib`, off by default): bf16 inference at D 128 (the fused forward above with
both GEMMs on e4m3 wgmma, `transition_fp8_fwd_sm90a.cu`) and D 384 / 512 (e4m3 twins of `ln_swiglu_gemm` / `squeeze_gemm`: e4m3 xn, h and squeeze).
0.66-0.75x of the default module time at D 128, 0.57-0.72x at D 384 / 512, at 3.4 % rms output error against fp64 (the default: 0.28 %). Placement
analysis, speed and error tables, the scale / guard contract: [FP8 routes](../fp8.md), section "Transition forward". The 2.5.12 kernels above are
unchanged.

## History

The previous, longer note was deleted; see git history (per-shape timings against anthropic / PyTorch, the D128 forward
tuning log, the n = 2 replica sweeps, rejected experiments: 2 CTAs / SM, 2-CTA clusters with multicast, `addmm` for the residual,
cuBLAS dh + elementwise SwiGLU backward, all-chunks-resident weights, `SPLIT2`, `NEWTON`, `SUBCH`, `STAGGER`, `CPX`).
