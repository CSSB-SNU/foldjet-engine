# MSAPairWeightedAveraging on H100 (sm90)

Scope. `modules.MSAPairWeightedAveraging` (`modules/msa.py`):

    y = LN_m(msa); v = W_v y                              # [B, M, L, H, C]
    w = softmax_j(W_b LN_z(pair), masked keys at the dtype's min)   # [B, H, L, L]
    o = sigmoid(W_g y) * sum_j w[h, i, j] v[m, j, h]
    return msa + drop_msa(W_o o)                          # row-broadcast dropout (training, p_drop)

`ln_pair` has no bias (a per-head constant on the logits cancels in the softmax; a checkpoint's `ln_pair.bias` is dropped on load).
Backends: `pytorch` (reference), `cuda` (H100 kernels in `kernels/integrations/pwa_train.py` and `pwa_wide.py`; A100 (sm_80):
`integrations/pwa_sm80.py`, `pwa_wide_sm80.py`, and for the 8 x 8 widths 128 / 512 and 192 / 448 `pwa_extra_sm80.py`: ops.cu's fused kernels, inference and training,
the widths ops.cu does not build launched by `sm80/x8/x8_ops.cu`; not built for the RTX 5090), `triton` (`kernels/pair_weighted_averaging/triton/main.py`), `anthropic` (external
baseline, inference only, not described here). Requirements rows: MSA stream, L 128 .. 768, depth 1024 (one row also 384 / 512 /
2048), 8 heads; (d_msa, d_pair, C) = (64, 128, 8), (64, 128, 32), (64, 256, 32), (128, 256, 8), (128, 256, 16), (128, 384, 8),
(256, 512, 32); eval only: (128, 512, 8) (OpenDDE-v2) and (192, 448, 8) (Mol-1); dtype `master` only; eval and train (p_drop 0.15 / 0.25). Every path below applies the residual and the row dropout
itself.

Judging: [measure](../measure.md), [modules](../modules.md), [kernels](../kernels.md).

## Kernels

`requirements_kernel.csv` rows of family `pair_weighted_averaging`. MiniWorld-width sources: `kernels/integrations/csrc/pair3.cu`,
`ln_vg.cu`, `pwa_fwd3.cu` (also holds `pwa_fwd2_kernel`), `pwa_fwd2.cu`, `pwa_gateout.cu`, `pwa_glue3.cu`, `dgv_bwd.cu`; wide:
`pair_wide.cu`, `pwa_wide.cu`.

| name | role | what it does |
|---|---|---|
| `pair_weighted_averaging_mask_sm90` | forward | `pwa_mask_kernel` (pair3): the key mask in the layout the pair kernel reads |
| `pair_weighted_averaging_pair_softmax_sm90` | forward | `pair_fwd_kernel` (pair3, `pair_fwd3`): per pair row i, LN_z(128) -> proj_z (8 heads) -> key mask -> softmax over j -> w [H, N, N] bf16 |
| `pair_weighted_averaging_layernorm_value_sm90` | forward | `ln_vg_kernel`: y = bf16(LN(m)) natural [S][N][64], v head-major [H][N][S*C], all TMA, persistent |
| `pair_weighted_averaging_contract_gate_out_sm90` | forward | `pwa_fwd3`: o_h = w_h v_h, gate, out-projection, dropout, residual in one warp-specialized kernel (o saved for training) |
| `pair_weighted_averaging_gate_out_sm90` | forward | `pwa_gateout_kernel`: the gate / out pass over a cuBLAS contraction (N >= 512) |
| `pair_weighted_averaging_bwd_glue_sm90`, `..._bwd_glue_reduce_sm90` | backward | `pwa_glue3_kernel` (+ `pwa_glue_reduce`): from the saved o, do (head-major), dgp into the [dgp \| dv] buffer, dWo partials in-kernel |
| `pair_weighted_averaging_bwd_contract_dv_sm90` | backward | `pwa_plain2` (`pwa_fwd2.cu`): dv = w^T do into the [dgp \| dv] buffer (used where cuBLAS does not run it) |
| `pair_weighted_averaging_bwd_dgv_sm90`, `..._bwd_dgv_reduce_sm90` | backward | `dgv_bwd_kernel` (+ `pwa_dgv_reduce`): dy = dgv [Wg; Wv] in registers, dWgv, LN backward + residual -> dm, dgamma, dbeta |
| `pair_weighted_averaging_bwd_pair_sm90`, `..._bwd_pair_reduce1_sm90`, `..._bwd_pair_reduce2_sm90` | backward | `pair_bwd_kernel` (pair3) + `pwa_pair_reduce1/2`: softmax backward -> proj_z backward -> LN_z backward -> dz, dWb, dgamma_z |
| `pair_weighted_averaging_transpose_sm90`, `..._wgv_pack_sm90` | backward | `pwa_transpose_kernel` (Wo^T, w^T), `pwa_wgv_kernel` ([Wg; Wv]^T) |
| `pair_weighted_averaging_bwd_pair` | forward_train / backward | Triton `_pair_fwd_kernel` / `_pair_bwd_kernel` inside `pwa_train.py` |
| `pair_weighted_averaging_pair_softmax_wide_sm90`, `..._bwd_pair_wide_sm90` | forward / backward | `pair_wide.cu`: the pair kernels with d_pair a compile-time width (128 / 256 / 384 / 448 / 512) |
| `pair_weighted_averaging_layernorm_value_wide_sm90` | forward | `ln_vg_w` (`pwa_wide.cu`): y = LN(m) + statistics, v head-major |
| `pair_weighted_averaging_gate_out_wide_sm90` | forward | `gate_out_w`: gate, o * sigmoid(gate) from registers into the out projection, dropout, residual |
| `pair_weighted_averaging_bwd_gate_wide_sm90` | backward | `gate_bwd_w`: do' = dout Wo, gate recomputed: go, do (head-major), dgp |
| `pair_weighted_averaging_bwd_dm_wide_sm90` | backward | `dm_bwd_w`: dy = [dgp \| dv][Wg; Wv], LN backward + residual -> dm, dgamma / dbeta partials; dv copied into the natural-layout buffer |
| `pair_weighted_averaging_gate_big_sm90`, `pair_weighted_averaging_out_big_sm90` | forward | BIG build (d_msa 256, 8 x 32): `gate_w` (gate + gated product, sigmoid gate saved in training) and `out_w` (out projection, dropout, residual), `gate_out_w` split in two |
| `pair_weighted_averaging_bwd_gate_big_sm90`, `pair_weighted_averaging_bwd_layernorm_big_sm90` | backward | BIG build: `gate_bwd_big_w` (from the saved gate) and `ln_bwd_w` (LN backward of an fp32 dy + residual; dy = [dgp \| dv][Wg; Wv] on cuBLAS) |
| `pair_weighted_averaging_layernorm_gemm_softmax`, `_layernorm_gemm`, `_gate_gemm`, `_bwd_gate_gemm`, `_bwd_layernorm_gemm_dw`, `_bwd_layernorm_gemm_dx_dlnw`, `_bwd_layernorm_gemm_softmax` | forward / backward | the Triton backend |

The contractions (o = w v where split, dv = w^T do on the native path, dw = do v^T) and the wide path's weight gradients are cuBLAS.

## Design: the `cuda` backend

`_supports_cuda` -> `pwa_train.refusal`; `_forward_cuda` runs `pair_weighted_averaging` (grad, or training mode with p_drop > 0) or
`pair_weighted_averaging_inference`. Widths other than d_msa 64, 8 x 32 go to `pwa_wide`; d_msa 64, 8 x 32 at d_pair 256 / 384 / 512 (`pair_only_wide`,
`PAIR_WIDE`) stays on `pwa_train` with `pwa_wide`'s pair kernels (N <= 1024).

### MiniWorld width (d_msa 64, d_pair 128, 8 heads x 32): `pwa_train.py`

Range: batch 1, N a multiple of 128, S even, N <= 2048 (inference) / 1024 (training).

Forward (3 launches, plus the mask):

1. `pair_fwd3`: a warp takes 16 j at a time; the [16 j][128 d] z tile is cp.async-staged (swizzled), read as mma A fragments with
   ldmatrix, normalised in registers (row statistics by quad shuffles); the projection is eight `m16n8k16` mma.sync with Wb^T as B;
   mask and softmax over a shared-memory row of N logits (hence N <= 2048).
2. `ln_vg`: one 128-thread block per (token n, 64 consecutive s), persistent with a 3-stage TMA load pipeline and the weight staged
   once; every global access is a full line.
3. `pwa_fwd3` (N < 512, and every plain-build call), 384 threads: one producer thread streams per (head, j-chunk) a 24 KB stage {W chunk for each consumer, the shared
   v chunk} through a 3-deep TMA ring; two consumer warpgroups (64 rows each) run six `m64n64k16` wgmma per head, the gate GEMM against
   their y tiles, sigmoid x o packed into register-A fragments, and the out-projection as an RS wgmma accumulated over heads; the
   residual is TMA-loaded into the output staging and added before the TMA store. N = 320 and 448 (S a multiple of 4) run it as clusters
   of two CTAs that hold the same i-pair and two consecutive s-pairs, the W chunk TMA-multicast to both (`ODD_CS2`, output bit-identical):
   129 -> 113 us at N 320, 190 -> 178 us at N 448 (S 384, kernel time). The odd 64-multiples 192 / 320 / 448 still cost 1.17 / 1.22 /
   1.17 times the per-token interpolation of their neighbours (module, S 384): the fused kernel's time is latency-bound per tile and the
   dead half of the last i-pair counts as a tile.

   Odd 64-multiples (`pwa_train.ODD_TAIL`): N % 128 == 64 below 512 runs `pwa_fwd_odd` (new artifact `miniworld_pwa_fwd_odd`,
   `pwa_fwd_odd.cu`): the `pwa_fwd3` tile with the zero j-chunk of the last i-pair skipped, and the 64 tail rows as their own tile so
   the half-empty i-pair no longer costs a full tile. Tail tile kinds: PAIR (one s-pair per consumer, all 8 heads; bit-identical to
   `pwa_fwd3`, used at N 320) and SPLIT (one s-pair, heads 0-3 on consumer 0 and 4-7 on consumer 1, partial sums exchanged through
   smem; the tail rows are summed (h0..h3)+(h4..h7), so they differ from `pwa_fwd3` by at most 1 bf16 ulp in a few dozen elements,
   full rows bit-identical; used at N 192 / 448). From 512 the cuBLAS route runs `pwa_gateout_odd` (`pwa_gateout_odd.cu`: the tail
   rows as paired tiles, bit-identical to `pwa_gateout`). Kernel time, S 384: N 192 61.4 -> 51.7 us, 320 112.1 -> 100.2 us (against
   the cs2 base), 448 180.1 -> 170.4 us. Module cliffs (S 384, per token against the mean of the neighbours): 192 1.140 -> 1.077,
   320 1.216 -> 1.147, 448 1.179 -> 1.145, 576 1.057 -> 1.039, 832 1.065 -> 1.061. The 1.05 target is not reached at 192 / 320 / 448
   / 832: a tile costs ~16 us alone and 20-29 us with 132 CTAs (L2 bandwidth), the sigmoid epilogue is MUFU bound (~20 % of a tile),
   cluster-4 multicast and a consumer start stagger did not help; closing 320 / 448 needs a different tiling of the whole kernel (or
   a cheaper gate nonlinearity, which changes the output).

   N >= 512 on the native builds (below): cuBLAS
   `bmm(w, v)` (head-major o) and
   `pwa_gateout`, the same epilogue reading o tiles; o is rounded to bf16 before the gate there, so the forward output is not
   bit-identical to the fused kernel's (the gradients are).

Backward (`_PwaMath.backward`): `pwa_glue3` (do head-major, dgp, dWo partials; the gated product never reaches memory) -> dv = w^T do
(cuBLAS on the native path, read tile by tile by `dgv_bwd`; else `pwa_plain2`) -> dw = do v^T (cuBLAS) -> `dgv_bwd` (one pass over the
[M][512] dgv buffer: dy in registers, dWgv, LN backward + residual) -> `pair_bwd3`.

Native vs plain builds. The six training shapes S in {1024, 2048, 4096} x N in {384, 768} (`_h100_training_default`) and every H100
inference call run natively: `pair3.cu`, `dgv_bwd.cu` and `pwa_glue3.cu` are built with `-DMW_PWA_CUDA_AUX=1` (per-CTA partials with
fixed-order reduce kernels), the key mask is packed by `pwa_mask_kernel`, the transposes / weight packs are kernels, dv is cuBLAS, and
the training forward's dropout keep-mask comes from the TriAttn extension's `drop_keep`. Other training shapes use the plain builds
(float atomics for dWgv, the LN and pair weight sums), a dense bf16 [N, N] mask, `pwa_fwd3` at every N and the Triton `pair_bwd`. The Triton `pair_fwd` is reached only when `pair_fwd3` cannot run (N % 16 or N > 1024 in
training, N > 2048 in inference), which the refusal already excludes on H100.

### Other widths (`pwa_wide.py`)

d_msa 64 / 128, d_pair 128 / 256 / 384, 8 heads x C 8 / 16, and the BIG build (d_msa 256, d_pair 512, 8 x 32), any depth, N <= 1024 (padded to a multiple of 16 with masked tokens),
inference and training. Kernels are built per (d_msa, C) and per d_pair; pair-kernel warps / CTAs per SM: `PAIR_CFG` (128: 8 x 2,
256: 4 x 3, 384: 6 x 1, 448: 4 x 1, 512: 4 x 1). BIG: `gate_out_w` is split into `gate_w` + `out_w` (one 128 KiB weight resident each),
the backward uses `gate_bwd_big_w` with the saved gate and `ln_bwd_w` after a cuBLAS dy.

EXTRA (`pwa_wide.EXTRA`, inference only: grad and the live row dropout are refused): (128, 512, 8 x 8) for OpenDDE-v2 (the d_msa 128 MSA
kernels with the d_pair 512 pair kernels the BIG build uses) and (192, 448, 8 x 8) for Mol-1. d_msa 192 is the one width whose D / 32
LayerNorm threads a row is not a power of two: `pwa_wide.cu` `ln_tile` takes `LCOL` channels a lane (32 at d_msa 64 / 128 / 256 -- the
unchanged code, SASS-identical -- and 24 at 192: 8 threads a row, three 16-byte chunks each). d_pair 448 is a new `pair_wide.cu`
instantiation (`PAIR_CFG` 448 from an H100 sweep of warps x CTAs per SM).

- Forward: `pair_fwd3` (wide) -> `ln_vg_w` -> cuBLAS `o = w v` -> `gate_out_w`. Inference keeps no y: `gate_out_w` normalises m again.
- Backward: `gate_bwd_w` -> cuBLAS dWo, `dv = w^T do`, `dw = do v^T` -> `dm_bwd_w` -> cuBLAS `[dWg; dWv] = dgv^T y` -> `pair_bwd3`
  (wide). The MSA-side kernels are one warpgroup per CTA, persistent over (token n, 64 MSA rows) tiles, epilogues in the wgmma
  accumulator layout so the gated product is the next GEMM's A operand from registers. The pair-side block reductions run warp by warp
  in a fixed order (no float atomics).

### 3.0.1: backward aux kernels and native routing (training)

- `csrc/pwa_wide_aux.cu` (`pwa_wide._aux`, one shape-independent build; switch `pwa_wide.FUSED_BWD_AUX`): `drop_bwd_w` applies the row-dropout
  keep-mask of the wide widths' backward in one pass (bf16(bf16(dres * keep) * scale), the arithmetic of the two PyTorch elementwise ops it replaces;
  130 + 66 us = 11 % of the AF3-width step at S 1024 N 768), and `perm_dv_w` writes the BIG build's head-major dv into the natural `[dgp | dv]`
  buffer (596 us strided copy -> 408 us). Bit-identical to 3.0.0.
- `pwa_train.NATIVE_ANY_SHAPE`: the native builds (fixed-order partial sums, cuBLAS dv, no float atomics: deterministic dgamma / dbeta of ln_msa)
  serve every training shape the refusal admits (N % 128 == 0, N <= 1024, S even), not only the six. The CUDA pair backward (`pair_bwd3`) stays
  on the six shapes (`NATIVE_PAIR_ANY_SHAPE = False`): its dgamma_z / dWb moved ln_pair.weight / to_bias.weight by a few 1e-3 of the gold
  and turned two GREEN rows (S 384, N 512 / 768) YELLOW; the Triton pair backward keeps them GREEN.
- Step (fwd + bwd, CUDA graph, cool) vs 3.0.0: wide widths 0.88-0.94; 8 x 32 N 512 0.89-0.92, N 1024 0.75-0.79, N 256 0.96-1.0, N 768 unchanged.
  `backend_versions["cuda:h100_sm90"]` = 2.

### 3.0.1: why `pwa_glue3` and `dgv_bwd` are not at the HBM floor (8 x 32, d_msa 64; ncu, N 768 S 1024, H100)

Byte ledger (`dram__bytes_read/write.sum`) against what each kernel must move; no byte is wasted, so the gaps are rates:

| kernel | us (ncu) | DRAM read / write | of it | TB/s | floor at 3.0 TB/s (a 1:1 read / write copy measures 3.0) |
|---|---|---|---|---|---|
| `pwa_glue3_kernel<2>` | 642 | 608 / 794 MB | o 403 + y 100 + dout 100 / do 403 + dgp 403 | 2.19 | 470 us |
| `dgv_bwd_kernel<8, 1>` | 424 | 1108 / 102 MB | dgp 402 + dv (head-major) 402 + y, x, dout 300 / dm 100 | 2.85 | 400 us (95 % of the floor: nothing to fix) |
| `pwa_gateout_kernel<4>` (forward) | 320 | 605 / 95 MB | | 2.19 | |

`dgv_bwd` already runs at 85 % of the memory pipe (read-dominated, barrier stalls only in its LayerNorm tail) -- inherent.
`pwa_glue3` (one 384-thread CTA per SM, 168 registers, 200 KB shared memory: 15 % warps active, issue 36 %) is bound by its own chain,
not by bytes in flight: three diagnostic builds in one process (CUDA graph, interleaved; step time): a third o-stage slot (`GLUE3_NST` 3, fits in
223 KB) 1.00; no dWo wgmma 0.99; no TMA stores of do / dgp (writes vanish too) 0.95 of the step (about 200 of the kernel's 640 us); neither 0.92.
Without stores the kernel still takes about 470 us -- the elementwise chain of the 8 heads (sigmoid, three products, three packs, three shared-memory
stores per element; both consumer warpgroups in lock step through `goready`) equals the DRAM floor, so the two overlap but do not hide each other
(641 us instead of 470). What was a latency issue: the row-dropout keep mask was read from global memory inside the masking loop (16 dependent
`__ldg` per thread per tile, long-scoreboard stalls); `GLUE3_MASK_PF` loads it one tile ahead into registers (bit-identical, -1 % of the step at every
shape). The rest needs a different structure (two CTAs per SM would need the 200 KB of staging halved; moving the elementwise work to the idle producer
warpgroup or a ping-pong of the two consumers) and is recorded, not done.

Step (fwd + bwd, CUDA graph, one process, interleaved, sustained) of the 8 x 32 / d_msa 64 module, 3.0.0 routing (switches off) : `bf16/pwa` : with the mask prefetch,
N 256 S 512 .. 8192 0.553 : 0.532 : 0.526 .. 6.82 : 6.95 : 6.75 ms; N 512 S 512 .. 8192 1.211 : 1.100 : 1.094 .. 16.09 : 14.69 : 14.50 (0.90 of 3.0.0);
N 768 S 1024 .. 4096 3.454 : 3.455 : 3.426 .. 12.86 : 12.80 : 12.66; N 1024 S 512 .. 4096 3.515 : 2.813 : 2.796 .. 24.28 : 19.17 : 19.17 (0.78 - 0.79).

## Triton backend

Forward: `layernorm_gemm_softmax` (per row i: LN_z -> Wb -> mask -> two-pass softmax), `layernorm_gemm` (LN_m -> Wv head-major), cuBLAS
`o`, `gate_gemm` (gate, out-projection summed over heads, dropout, residual). Backward: `bwd_gate_gemm` (g recomputed, do, dgp, dWo_h /
dWg_h in registers), cuBLAS dv / dw, `bwd_layernorm_gemm_dw`, `bwd_layernorm_gemm_dx_dlnw`, `bwd_layernorm_gemm_softmax`. The dropout
keep-mask `[B, L, D]` is drawn by the module and applied as `x * keep / (1 - p)`. Head widths below 16 are zero-padded tiles.

## Numerics

- LayerNorm statistics fp32. The pair logits stay fp32 into the softmax (`pair3`; `-DMW_PWA_ROUND_LOGITS=1` is an opt-in bf16 rounding
  build, not used). The wide pair kernels keep the logits as bf16 in shared memory.
- `dgv_bwd` keeps dy in fp32 registers (no bf16 rounding before the LN backward).
- Native builds and the wide path reduce weight / affine gradients in a fixed order (bit-identical replays); the plain builds
  (MiniWorld width, training shapes outside the six) use float atomics.
- Masked keys use the bf16 minimum (`torch.finfo(bfloat16).min`), as the module's `masked_fill`.
- bf16 only; there is no fp32 PWA kernel.

## Launch configs

`kernels/pair_weighted_averaging/configs/h100_sm90.json` holds the seven Triton ops (`pair_weighted_averaging_*_triton`); a key
without an entry runs the decorator default (warned once). The CUDA kernels have fixed schedules and the shape rules above (`_split_contraction`, `PAIR_CFG`).

## Limits

- `cuda`: CUDA, sm_90, bf16 msa and pair, 4-D shapes, bool `[B, L]` mask, batch 1. MiniWorld width: N % 128, S even, N <= 1024
  (training) / 2048 (inference); with d_pair 256 / 384 / 512 (wide pair kernels) N <= 1024. Wide: d_msa in {64, 128}, d_pair in
  {128, 256, 384}, 8 heads, C in {8, 16}, or (256, 512, 8 x 32) (BIG), or (inference only) (128, 512, 8 x 8) / (192, 448, 8 x 8); 0 < N <= 1024
  (training) / 8192 (inference). Every requirements row has a CUDA path.
- `triton`: bf16, d_msa a power of two >= 16, 1 <= C <= 128, n_head * C % 16 == 0, d_pair >= 16.
- A `dead` instance returns msa in inference.

## History

The previous, longer note was deleted; see git history (speed-of-light and comparison tables for the wide widths, the open items list).

## 64-token buckets: key contraction picks and the native 64-row gate / out kernel (len64 round 3)

- `kernels/integrations/pwa_lt.py`: from N 512 the contraction `o = w . v` runs through a measured cuBLASLt configuration of algorithm 66 (table `LT_PWA`, key (N, S C)); bit-identical to `torch.bmm`
  (checked per entry, 4-byte tile counter zeroed per call), 6-26 % faster than the default pick. Unlisted keys run `torch.bmm`.
- `csrc/pwa_gate64_sm90.cu` (`pwa_gate64`, `pwa_train.GATE64`, default on): the gate / out pass with one tile = 64 rows x two s-pairs at every N % 64 == 0 (no 128-row pair, no tail tile). Bit-identical
  to `pwa_gateout` / `pwa_gateout_odd` (dropout included); equal at 128-multiples, 5-8 % faster at the odd multiples. `GATE64 = False` selects the two older kernels.

## Inference at N 192 / 320 / 448 (len64 round 4)

Scope: inference only. Training runs on 128-multiple buckets, so no training kernel or route is tuned for the odd multiples of 64 and this round changes none.

- `pwa_fwd64` keeps one j-chunk per ring stage, six stages (was two chunks, three stages: the odd chunk counts left a half-filled stage per head). Bit-identical.
- N 192 runs `pwa_fwd64` from MSA depth 512 (below it `pwa_fwd_odd` is faster).
- N 448 from MSA depth 1024 runs the split route (cuBLAS contraction + `pwa_gate64`); o is rounded to bf16 before the gate there, as from N 512. Below depth 1024: `pwa_fwd64`.
- `pwa_lt` has configurations of the contraction at N 448 (bit-identical to `torch.bmm`): cuBLAS's default pick there is a 512-row tile, up to 2x slower. The wide widths' inference forward calls it too.
- `pair_fwd3(..., odd4=True)` (inference): four warps a row at N % 128 == 64 below 512 (N / 16 is 4 x odd). Bit-identical.
- d_pair 256, N 448, inference: the wide pair kernel runs 2 warps x 4 CTAs per SM (`PAIR_CFG_INFER_448`; 448 rows fit one wave). Bit-identical, 58.5 -> 43.2 us.
- Not closed: MSA depth 384 at N 192 / 448 (module cliff 1.08 / 1.06). `pwa_fwd64` costs whole waves of 132 tiles: N 192, S 352 (264 tiles, 2 waves) 36.9 us and S 356 (267 tiles, 3 waves) 49.8 us; N 448, S 376 (5 waves) 137 us and S 380 (6 waves) 158 us.
