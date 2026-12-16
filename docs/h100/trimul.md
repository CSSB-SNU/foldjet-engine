# Triangle multiplicative update on H100 (sm90)

Scope: `TriangleMultiplication` (backends `pytorch`, `cuda`, `triton`, `cueq`, `anthropic`), `BidirectionalTriangleMultiplication`
(`pytorch`, `cuda`, `triton`) and `TriangleMultiplicationRF3` (`pytorch`, `cuda`, `triton`, `anthropic`: the contraction divided by the unmasked length is
folded into the left projection `W_a / n` for `cuda` / `triton` (one launch per sample when the masks differ), into `W_b / n` per
sample for `anthropic`) of `modules/triangle.py`. The requirement rows (`requirements/requirements_module.csv`) ask for L 64-768 (every multiple of 64, 64-token buckets; eval rows with top length 1024+ also 832 / 960)
(odd multiples of 64 natively, no pad to the next 128), dtype `master` (bf16 activations, fp32 master parameters), modes `eval` and `train`, `p_drop=0.25`:
single direction (outgoing and incoming) at d_pair 64, 64 with d_hidden 128, 128, 256, 384, 512; bidirectional at d_pair 64, 128,
256, 384, 512; RF3 at 64 and 128. Backend selection, `_supports_<backend>` and the measurer: [../modules.md](../modules.md),
[../kernels.md](../kernels.md), [../measure.md](../measure.md).

```
x = LN_in(pair)
a = sigmoid(x W_ag) o (x W_a),  b = sigmoid(x W_bg) o (x W_b)        (masked by m_i & m_j)
t = sum_k a_ik b_jk  (outgoing) | sum_k a_ki b_kj  (incoming)        (bidirectional: first d_hidden channels outgoing, second incoming)
y = pair + drop_row(sigmoid(x W_g) o (LN_out(t) W_o))
```

## Backends

| backend | what runs | range (`_supports_*`) |
|---|---|---|
| `pytorch` | the module's statements | reference |
| `cuda` | `integrations/trimul_h100.py` over `kernels/trimul_inproj/cuda/`: `update_inference` (`serves_inference`) without grad or live dropout, else `update` (bidirectional: `serves`; single direction: `serves_single`) | bf16 pair on capability (9, 0) (A100 (8, 0): `integrations/trimul_sm80.py`, `trimul_inproj/cuda/sm80*.py`), square, bool `[B, L]` mask, plus the integration's contract (below) |
| `triton` | `trimul_inproj/triton/unidirectional.trimul_triton` / `bidirectional.bidirectional_trimul_triton`: the whole update incl. residual and row dropout, one launch sequence per sample | CUDA, bf16 pair, square, bool mask; d_hidden != d_pair only with both multiples of 16, d_pair <= 256, d_hidden <= 512, or exactly (384, 256) (`contract.hidden_refusal`) |
| `cueq` | `cuequivariance_torch.triangle_multiplicative_update` (single direction), residual and dropout by the module | fp32 masters cast to the pair's dtype in autograd, one LN epsilon, widths % 32, bf16 / fp32, the library's kernel band |
| `anthropic` | `opt_core.kernels.trimul` (tier `fast`), single direction, residual in its epilogue | inference only, no live dropout, the face casts fp32 masters to the pair's dtype, rows listed in `_ANTHROPIC_EXCLUDED_ROWS` excluded |

## Kernels

Names from `requirements/requirements_kernel.csv` (family `trimul_inproj`, 97 names, 6 of them the A100 `*_sm80` kernels); sources under
`kernels/trimul_inproj/cuda/h100_sources/` unless noted.

| kernels | role | what they do |
|---|---|---|
| `trimul_fwd_front_sm90`, `trimul_fwd_output_sm90`, `trimul_fwd_output_wide_sm90` | forward / forward_infer | packaged K1 / K3 unit (`inference/tmn_kernels.cuh`, `tmn_k3_wide.cuh`; `h100_inference.py`): K1 = LN_in + four gated projections into channel-major planes, K3 = LN_out + output projection + gate + residual |
| `trimul_output_saveact_sm90`, `trimul_b1_bwd_sm90`, `trimul_b1_reduce_bwd_sm90`, `trimul_b7_bwd_l384_sm90`, `trimul_b7_bwd_sm90` | forward_train / backward | D128 bidirectional training (`h100_training.py`): K3 with saves (`output/save_k3.cu`), fused B1 (`b1/b1_fused.cu`) and its reduce, B7 (`b7_384/joint.cu`, `b7_768/joint.cu`) |
| `trimul_single_front_sm90`, `trimul_single_b1_bwd_sm90`, `trimul_single_reduce_bwd_sm90`, `trimul_single_b7_bwd_sm90` | forward_train / backward | D128 single direction (`h100_single.py`): K1 (`h100_native`), on-chip B1 (`single_output/kernel.cu`), streamed producer-consumer B7 (`single_b7/joint.cu`) |
| `trimul_d64_output_saveact_sm90`, `trimul_d64_b1_bwd_sm90`, `trimul_d64_b2_bwd_sm90`, `trimul_d64_fin_bwd_sm90`, `trimul_d64_uni_*` (3) | forward_train / backward | D64 training (`h100_d64_b200gate.py`, `h100_uni_d64_b200gate.py`; `d64_train/`): K3 with saves, B1 / B2 / finish, bidirectional and single direction |
| `trimul_b200style_*` (16) | forward / backward | the Hopper port of the B200 wide algorithm (`h100_b200style*.py`, `b200style/`, `b200_sources/wide_bwd.cu`): fronts (RS / direct / D512 shared-resident `k1ss*`, saving and backward variants), K3 outputs (standard, static, reorder, `tmasave` saving variants per width), LN-affine fold, gate / LN_out / column-sum / LN_in backward |
| `trimul_wide_front_sm90`, `trimul_wide_front_shared_sm90`, `trimul_wide_output_stream_sm90` | forward_infer | bidirectional D256 / 384 / 512 inference (`h100_wide_inference.py`, `wide_forward/`) |
| `trimul_wide_*` (other 30), `trimul_uni_wide_front_d512_saveact_sm90`, `trimul_uni_wide_ln_in_d512_sm90` | forward_train / backward | wide training, bidirectional (`h100_wide_training.py`) and single direction (`h100_uni_wide_training.py`), `wide_train/*.cu`: fronts with saved preactivations, output LN, output epilogue, gate / gate-affine backward, output-LN backward, `contract_gp`, D512 compact / delta / gather / scatter backward, input-LN backward and reductions |
| `trimul_aux_*` (14) | forward / backward | `mw_aux_*` glue (`_h100_pack.py`, `h100_b200style_aux.py`): weight packs, pair / training masks, unit dropout scale, LN-affine fold, norms, copies, gradient layout, parameter-gradient finishes |
| `trimul_gemm_gate_mmajor`, `trimul_outproj_layernorm_gemm_gate`, `trimul_output_f567_train`, `trimul_bwd_gate_packed`, `trimul_input_ln_residual_bwd`, `trimul_input_dual_bwd`, `gated_projection_bwd_gate_dropres` | forward / backward | the Triton path (`trimul_inproj/triton/`), see [Triton path](#triton-path) |

`kernels/tm1/` (`trimul_gemm_gate_triton`, `trimul_bwd_gate_recompute_triton`) and `kernels/tm2/` (`trimul_outproj_gemm_gate_triton`,
`trimul_outproj_bwd_gate_recompute_triton`) are Triton gated-GEMM kernels that no module imports and no requirement row names.

## CUDA path selection (`integrations/trimul_h100.py`)

| width | inference | training |
|---|---|---|
| D64 / D128, d_hidden = D | packaged K1 -> cuBLAS contraction -> K3, any L >= 16; single direction from L >= 1000 (D64) / 768 (D128) the port's row-padded form (`ROWPAD_FROM`) | bidirectional: `h100_d64_b200gate` (D64), `h100_training` (D128); single: `h100_uni_d64_b200gate` (D64), `h100_single` (D128); L % 64 == 0 up to 10240 (`LENGTH_GRANULE`) |
| D64 / D128, d_hidden = 2D, one direction | the bidirectional K1 / K3 unit with a one-direction contraction (`_hidden_twice`) | the bidirectional D64 / D128 kernels with `direction` 1 / 2 |
| D256 / D384 / D512 | the B200-style port at L % 64 == 0 (token-flat K1 / K3: the 64-token plane chunks never straddle a pair row; L^2 % 128 == 0), one-sample single direction at any other L through the any-L row form (D256 / D384, B = 1); B = 1 bidirectional (D384, L768) / (D512, L384): `h100_wide_inference`; B = 1 single D256 below L256: packaged K1 / K3 (`h100_uni_wide_inference` and the D384 L512 native-residual K1 / K3 are checked only after the port, which serves those shapes first) | the port, except B = 1 at L384 / 768: bidirectional `h100_wide_training`, single `h100_uni_wide_training` (`_legacy_native_faster`); B > 1 at those cells: per-sample preserved kernels up to `PER_SAMPLE_LEGACY_TRAINING[(D, L, bidir)]`, else the port |

Common contract: LN epsilon 1e-5 for both LayerNorms, fp32 LN affine (the `master` rows), contiguous pair, `B L^2 < 2^31`. D128
training needs a full 132-SM H100 (its B1 / B7 grids synchronise through global counters; not served on MIG slices).

### Packaged K1 / K3 (inference, D64 / D128, single D256 at short L)

`h100_inference.py`, `_h100_infer_kernel.py`, `inference/tmn_kernels.cuh`: one kernel family parameterised over C_Z x C_H in
{64, 128, 256, 384}^2, derived from Anthropic's `trimul_tx` 1.2. Persistent CTAs of three warpgroups: WG0 producer (TMA bulk loads
into 128B-swizzled shared memory, mbarrier rings), WG1 / WG2 consumers (ldmatrix -> LN in registers -> wgmma m64n64k16 with A from
registers and the weight chunk from shared memory -> fused epilogue, one weight block ahead).

- K1: `ab[ch, i, j] = bf16(sigmoid(LN_in(z) Wg[ch]) (LN_in(z) Wp[ch]) mask)`, written channel-major into planes `[2 C_H][Np][Np]`
  (zero pad to a multiple of 16) so the contraction is one strided-batched GEMM. The pair mask is formed in-kernel from the
  token mask (`m[i] & m[j]`); no `[L, L]` mask tensor.
- Contraction: cuBLAS bmm per channel with no workspace (`_h100_bmm.py`: avoids the stream-K semaphore memset node).
- K3: `out = z + cvt(sigmoid(LN_in(z) Wog^T) o (LN_out(X) Wo^T))`, X = the contraction planes.
- Launch plans (K1Params / K3Params blocks with tensor maps) are cached per weight set (`PLAN_SETS = 256`); kernels are launched
  through the CUDA driver (`_h100_driver.py`, `_h100_launch.py`).

### D128 bidirectional training (`h100_training.py`)

Forward: K1 front, contraction, K3 with saves. Saved: x_n, left / right planes, t, LN_out statistics, packed weights. Backward:
fused B1 (built per length, `b1/configs.json`; a `B1_BATCHED` build for B > 1, `MASTER_FP32` for fp32 master gradients), four
cuBLAS contractions for the plane gradients, and B7 (`b7_384` source at L384, `b7_768` elsewhere), which recomputes the input LN
and the projections and produces the input gradient and weight partials. The bidirectional D128 path takes the token mask; the
other training paths read a bf16 pair mask built once per call.

### D128 single direction (`h100_single.py`)

Saved: x_n, left / right, t, packed weights. The projections / gates and the output LN are recomputed on chip in the backward:
K3 + B1 derivatives (`single_output`), then a producer-consumer B7 port (`single_b7`). Per-length tiles in `single_output/selection.json`.

B1 (`single_output/kernel.cu`, kernel `single_b1`): a CTA owns 64-token tiles (132 CTAs, 1 per SM) and runs six phases per tile one after the other (input LN recompute,
gate / projection `wgmma`, gate epilogue, dW and dn `wgmma`, output-LN backward, TMA stores). Removal ablation (L768, B1; all other phases kept; times
are the whole kernel, baseline 0.862 ms): no loads after the first tile 0.884x, no LN recompute 0.860x, no gate epilogue 0.730x, no `wgmma` 0.769x, no
LN backward 0.810x, no stores 0.934x: the phases add up (sum of the removals 104 %), so the kernel is serialisation, not one resource. Changes that keep
every per-element operation and every accumulation order (bit-identical on y, dx and all parameter gradients, `tests/gpu/test_trimul_single_train_b1.py`):
the next tile's xn / tri / dy are TMA-prefetched into a second shared-memory set (smem 181248 -> 230400 B; 0.93x), the gate epilogue and the dn stores
move two adjacent columns per 32-bit shared access and per dropout-scale load (`B1_VEC`; 0.79x with the prefetch), and each warp takes two LN rows
(r, r + 8) per pass with the shuffle reductions interleaved (`B1_LNI` = 2, accumulation order of dgamma / dbeta unchanged; 0.71x). Rejected: dropout scales
held in registers (the kernel already spills at 255 registers: 1.16x slower), LN gamma / beta in registers (no change), four interleaved rows (0.725x vs 0.714x
for two). `single_b7` builds, loads and checks the cooperative-launch occupancy once per process (`_build`): the repeated `T.compile` source / header hashing
and occupancy query cost ~0.7 ms of host time per backward in eager training.
Also bit-identical (2.5.10): `B1_PK` (default on) rounds the gate / projection pairs with one `cvt.rn.bf16x2` and multiplies dy by the dropout scale as
bf16x2 (the product of two bf16 is exact in fp32, so one rounding as before; `single_b1` 0.95x at L768); `single_b7` frees the plane staging buffers once
the bulk stores have read them (`B7_EARLY_FREE`, as the bidirectional B7) and stages the dx tile in the dg buffer, releasing it before the dx store.
Module forward + backward vs 2.5.9 (eager, interleaved in one process, master weights, B1): L256 / 384 1.00x (host-bound), L512 0.98 / 0.99x, L768 0.91x
(outgoing / incoming).

### D64 (`h100_d64_b200gate.py`, `h100_uni_d64_b200gate.py`)

B200-style gate-gradient placement: B1 stores bf16 dGout, B7 accumulates `dGout Wg` with the input-projection gradient in fp32.
K3 with saves (`save_k3_d64.cu`), B1 / B2 / finish (`d64_bwd_wg.cu`, `uni_bwd_wg.cu`). A single-direction module with hidden 128
runs the bidirectional kernels with the one-direction contraction (`_triangle`, `_contraction_grads`, `direction` 1 / 2).

### B200-style port (D256 / D384 / D512, `h100_b200style.py`)

K1 writes the gated planes and LN_in statistics; the folded K3 writes y, projection, gate and LN_out statistics. Neither the
normalised rows nor the front preactivations survive the forward (D512 additionally keeps the normalised input). The backward uses
the B200 folding identities and recomputes the front preactivations in a wgmma K1 epilogue; the auxiliary backward kernels
(`b200_sources/wide_bwd.cu`: gate, LN_out, column sums, LN_in) are plain CUDA shared with B200. Contraction: B200's for both
directions, `_h100_bmm.contract` (measured cuBLASLt configuration) for one direction. Saved: planes `[2h, rows, n]`, t, LN
statistics, LN-affine folds, and per-token tensors (plus one more at D512).

Row-padded K3 (inference, one direction, any L; D64 / D128 from `ROWPAD_FROM`, D256 / D384 where L % 128 != 0): built with the k3.cu pipeline macros
`K3_XSPF` (weight / operand prefetch across tiles), `K3_XEARLY` (residual read early), `K3_DESC` (TMA descriptor prefetch) and `K3_EPI2` (two-stage
epilogue) at D64 / D128 (`h100_b200style.K3_EXTRA`; D256 / D384 build the plain K3, slower with them). Each macro keeps the instruction order of every
accumulation: the output is bit-identical to the plain K3 (`tests/gpu/test_trimul_h100_k3_pipe.py`, real Protenix / Boltz-2 / AF3 dumps). Measured on the
module (warm, CUDA events, 2026-11-15): D64 L1024-2048 +2.4..3.3 %, D128 L768-1024 +2.5..2.9 %, D128 L1536-2048 within noise (K3 alone 1.04-1.13x). `backend_versions["cuda:h100_sm90"]` +1 on the three TriMul classes.

#### Mol-1 widths: pair = hidden = 448 / 320, inference only (`h100_b200style.INFER_WIDTHS`, 2026-12-14)

One direction, no grad (rows `mol1`, eval; L 128-2048, 2976, 3968). Same chain as D384 inference: the direct K1 (`K1Cfg<D, D>`, tile
`K1_DIRECT_INFER`), the one-direction contraction (`_h100_bmm.contract`, cuBLAS heuristic: no measured cuBLASLt entry at 320 / 448 channels),
the static K3 (`K3_INFER`). 448 = 7 x 64 and 320 = 5 x 64 are not multiples of a K3 column block: `h100_b200style_static.narrow_last_block`
patches the k3.cu build text for these widths only (existing K3 builds keep their text and keys) so the last column block is narrower
(448 = 256 + 192, 320 = 192 + 128): the consumer's column-block loop is unrolled and the last block issues the n = 192 / 128 wgmma; the producer
loads its weights with the full box (TMA zero-fills rows past D) and its residual boxes past D are zero-filled on load and dropped on store.
Any L: the row-padded K3 (one sample, L % 128 != 0); B > 1 at L % 128 != 0 pads to 128 (`_padded_inference`); planes past
`SPLIT_PLANES_BYTES` (L 2976 / 3968): K1 at h / 2 (tile `K1_DIRECT_INFER[(D, D // 2)]`). Training: see below (`serves` / `serves_single`
take them at L % 128 == 0 through the port only). Tiles measured on the module (CUDA graph, L512): K1 448 (2, 64, 4, 1, 1, 1, 128, 1) and 320 (2, 64, 6, 1, 1, 1, 128, 1): n128 weight blocks (the TMN_K1_FOLD tanh gate) streamed one 16 KB k chunk per slot, each slot released as soon as its MMA group retires (`TMN_K1_EARLY_REL`, a patched copy of tmn_kernels.cuh used only by these builds: `_headers_k1_release`), so a ring shorter than one block streams (448: n64 / 10 slots 1.03 ms, n128 / 4 slots 0.81 ms at L512); hidden halves n64 (2, 64, 10, 1, 1) / (2, 64, 2, 5, 1) (the D384 form
(SKCH = D / 64, two slots) does not fit beside the 112 KB z tile at 448), K3 448 (256, 3),
K3 320 (192, 4).

Per kernel at L512, B1 (profiler device time; bytes = the minimum DRAM traffic of the kernel's operands, TFLOP/s on dense bf16):

| D | K1 ms | K1 TFLOP/s | K1 GB/s | K3 ms | K3 TFLOP/s | K3 GB/s (x twice, tri, y) | contraction ms | module ms |
|---|---|---|---|---|---|---|---|---|
| 256 | 0.224 | 613 | 1800 | 0.178 | 386 | 2260 | 0.145 | 0.554 |
| 320 | 0.372 | 578 | 1350 | 0.274 | 391 | 2450 | 0.187 | 0.861 |
| 384 | 0.533 | 580 | 1130 | 0.336 | 460 | 2400 | 0.224 | 1.118 |
| 448 | 0.814 | 517 | 870 | 0.495 | 424 | 1900 | 0.268 | 1.582 |
| 512 | 1.053 (k1ss) | 522 | 760 | 0.600 | 458 | 1790 | 0.305 | 1.952 |

Module (all three kernels) 256 / 320 / 384 / 448 / 512: 433 / 424 / 484 / 475 / 493 TFLOP/s. The 448 K1 is the weakest stage: the n128 blocks
stream through a 4-slot ring (no shared memory for two whole weight blocks next to its 112 KB z tile; a fifth 16 KB slot misses by 640 B).

Training at 448 / 320 (2026-12-14; rows `mol1` train, L 128-768, one direction, `p_drop` 0.25 row dropout folded into K3 as at the other widths):
the forward with saves is the same direct K1 and the TMA-saving K3 (`k3d384_tmasave.cu` with `narrow_last_block`); the backward is the
port's generic chain: gate / LN_out backward (aux kernels at 320 / 448 in a unit of their own, `h100_b200style_aux._unit(ODD_WIDTHS)`; the
gate grid rounded to a multiple of D / 64 blocks), the cuBLAS GEMMs (dxn at 448 L256 / 512 / 640 on measured cuBLASLt heuristics,
`h100_b200style_gemm.SELECTION`), the backward K1 `k1wb` (tile `K1_BWD_INFER`, no normalised-input emission: `ln_apply` writes xn) and
the LN_in backward. Every gradient vs fp64 within the PyTorch bf16 error (worst tensor ratio 0.89-0.97 at L256 / 384). Step (forward +
backward, CUDA graph, B1) vs pytorch: 448 L256 / 384 / 512 / 640 / 768 2.17 / 4.56 / 8.06 / 13.1 / 18.8 ms (3.9 / 4.0 / 4.8 / 7.0 / 8.4x);
320 L256 / 512 / 768 1.31 / 4.59 / 10.1 ms (4.7 / 5.7 / 10.4x); for comparison D384 L512 5.41 ms, D256 L512 3.28 ms. Not ported to these
widths: the D384 backward K1 variants (normalised-input emission, dplane pipeline), so `ln_apply` runs (0.13 ms at 320 L512).

### Wide inference (`h100_wide_inference.py`, `h100_uni_wide_inference.py`)

Bidirectional: K1 (the native K1 extended to H = 2D) writes the packed planes and per-token LN_in statistics (at D512 a separate
input LN writes them), two cuBLAS contractions, and a streamed-operand K3 (`output_stream.cu`) that reads t channel-major with both
LayerNorms folded into its weights. Single D512: LN_in, K1, one contraction, the gate GEMM on cuBLAS (`g = bf16(xn Wg^T)`), and K3
(`uni_wide/output.cu`) with LN_out folded into the weight (`Wp' = bf16(gamma o Wp)`, `P = rs (t Wp'^T - mu u) + v`) and the
epilogue `x + bf16(P) sigmoid(g)`. Schedules: `wide_forward/selection.json`, `uni_wide/selection.json`.

### Wide training (`h100_wide_training.py`, `h100_uni_wide_training.py`)

Frozen sources under `wide_train/`; dense GEMMs on cuBLASLt with explicit algorithms (`lt_selection.json`; an entry is one
`[heuristic index, algo words]` or a list of them, one per cuBLASLt generation: the words recorded with 12.8.4 first, then 12.9.1; word 4 is
runtime metadata and is not compared; the first candidate the runtime offers wins, else the first heuristic with a one-time warning). With
cuBLASLt 12.9.1 the 12.8.4 words of the `dwg` / `dwp` entries of cells 256-384, 256-768, 384-768 and 512-384 were no longer offered (word 6
changed), so 3.0.0 ran the first heuristic there (warning). The 12.9.1 candidates are the fastest offered heuristics whose gradient is
BIT-EQUAL to the first heuristic's, checked in situ on the module's gradients (a GEMM-level equality on stale operands is not enough: split
orders differ): 256-384 dwg the first heuristic itself (no bit-equal alternative: idx 1-7 differ in fp32 summation order), 256-768 dwg idx 5
208.7 vs 234.2 us, 256-768 dwp idx 4 298.7 vs 395.9 us, 384-768 dwg idx 1 307.6 vs 322.5 us, 512-384 dwg the first heuristic itself. All
gradients stay bit-identical to 3.0.0; step time D256 L768 11.20 -> about 11.1 ms, D256 L384 / D384 / D512 unchanged. Single direction:
weight pack -> front (`front_pre_d384.cu`, or at D512 `ln_in_d512.cu` + `front_pre_ss.cu` with wgmma A / B from shared memory;
LN_in + gated projections, saves x_n and channel-major preactivations) -> contraction -> `forward_norm_d384.cu` (LN_out) ->
projection and gate GEMMs -> `output_dense.cu` (gate, dropout, residual). Backward: `gate.cu` -> dn GEMM -> `output_ln_*.cu` ->
`contract_gp_*.cu` (`GP_DIR`; dl / dr never materialised, the epilogue writes the preactivation gradients) -> weight GEMMs -> dX
GEMM -> `input_ln_*.cu` (input LN + residual). Each call owns its buffers (no cached activations or weight packs).
Single D512 (2.5.10): the output-LN backward runs `output_ln_uni_pf.cu` (`_LN_PF`): the same grid and per-CTA row order as `output_ln_d512_l384.cu`, with
the next row tile's TMA loads in flight in a second shared-memory set; bit-identical y, dx and all gradients
(`tests/gpu/test_trimul_uni_wide_ln_prefetch.py`). Module forward + backward vs 2.5.9 (eager, interleaved, B1): L384 0.99 / 1.00x, L768 0.98x.

#### CUDA-graph device time of the bidirectional route (2026-11-16, branch `bidir-k3gap`)

One floor method: per stage max(byte floor at 3.05 TB/s over every HBM read and write of the stage, tensor floor at 748 TF). Per pair token (M = L^2), hidden channels h (bidirectional D128: h = 256, hidden-twice single direction: 256, single direction hidden 128: 128): K1 reads 2 D B and writes 4 h B (planes), flops 8 M D h; the contractions read 4 h B and write 2 h B per token (two bmm of h / 2 channels) at 2 L M h flops; K3 reads 2 h B (tri) + 2 D B (z) and writes 2 D B, flops 2 M h D + 2 M D D. Single-shot graph replay, D128, h = 256 (same bytes in all three rows):

| L | route | K1 / floor | contractions | K3 | module / floor-sum |
|---|---|---|---|---|---|
| 1024 | bidirectional packaged (default) | 0.556 / 0.440 = 79 % | 0.779 / 0.735 = 94 % (two 256x128 launches) | 0.409 / 0.352 = 86 % | 1.756 -> 87 % |
| 1024 | single direction, hidden 256, packaged K1 / K3 | 0.556 = 79 % | 0.743 = 99 % (one 128x128 launch) | 0.411 = 86 % | 1.727 -> 88 % |
| 1024 | port K1 + port K3 at h = 256 | 0.588 = 75 % | (single) | 0.375 = 94 % | |
| 2048 | bidirectional packaged | 2.350 = 75 % | 5.755 = 102 % | 1.763 = 80 % | 87 % |
| 2048 | port K1 + port K3 at h = 256 | 2.448 = 72 % | | 1.530 = 92 % | |

The gap to the single-direction 88 % K3 is real and is the K3 itself: the packaged `tmn_k3_z128_h256` (LN_out and LN_in as register passes, 32-channel output blocks) runs 80-86 % of its floor at the bidirectional byte volume, the B200-style port K3 at the same volume (LayerNorms folded into the weights, LN_in statistics from K1) 92-94 %. K1 is the same ~75-79 % in both routes (packaged and port). Kernel-to-kernel gaps are zero or negative (PDL overlap -0.1 .. -0.5 us per boundary) at every length measured: no launch-tail gap exists to remove. Two streams for the two contractions inside the graph: 0.98-1.005 of serial (control +-0.5 %), 1.5-2 % only at D64 / D128 L <= 512 and lost again by the K3 PDL overlap: not shipped.

Shipped, bitwise equal to ec11768fc (212 module cases D64..D512, L17..2048, masks, B = 1 / 2, real activation dumps): the bidirectional contractions go through `_h100_bmm.contract` and the measured cuBLASLt table `_h100_bmm_lt_bidir.LT_BIDIR` (algorithm 66, no split-K, output equal to the default pick on every entry; 178 entries, lengths multiples of 16 from 144 to 2048 where the in-graph module replay showed <= 0.995 of the default in two processes). Module graph replay, D128 / D64, mean over L = 128..2048 step 32: 0.983 / 0.987 of the default (control 1.002), best lengths 0.88-0.95 (D128 L832 / 1408 / 1600). The table is passed by the bidirectional call only (`contract(..., table=LT_BIDIR)`): the single-direction D64 / D128 contractions (same plane counts) keep `LT_CONFIGS` and the default pick, unchanged (not measured with these entries; done for 2.5.13, below).

Single direction, the same two treatments (2.5.13 candidate, branch `cand/trimul-uni-tables`; bit-identical):

- Contraction table `_h100_bmm_lt_uni.LT_UNI`, passed by the single-direction D64 / D128 calls with hidden = D (`h100_inference` DIR 1 / 2, and
  the port's row-padded form from `ROWPAD_FROM` on: `h100_b200style._run_rowpad`; the halves of `_front_contract_halves` and the hidden-2D calls
  keep `LT_CONFIGS`). Keys (L, a transposed, planes = D B) for planes 64 (D64 B1), 128 (D128 B1, D64 B2) and 256 (D128 B2), L 128..2048 step
  16. Candidates: algorithm 66 configurations bitwise equal to the default `bmm` pick, the smallest worst-run ratio of two separate-process
  sweeps (planes 64 / 128: the 2.5.12 sweeps, same GEMM shapes; 256: new), <= 0.98 of the rc/2.5.13 pick; kept where the in-graph module
  replay (TriangleMultiplication, no mask, off / control / on interleaved, 15 rounds, two processes) measured <= 0.995 of the rc/2.5.13 pick
  for the key's own shape and <= 1.002 for D64 B2 on the shared planes-128 keys: 270 entries (planes 64: 101 of 162 candidates, 128: 92 of
  144, 256: 77 of 119; worst-run module ratio mean 0.968 / 0.962 / 0.965, best 0.80 / 0.79 / 0.75) plus the 14 planes-256 `LT_CONFIGS` entries
  (measured on D256) that no candidate beat, so a length not listed runs what rc/2.5.13 ran.
- Launch table: the 116 single-direction `trimul_fwd_sm90_cuda` cells without a mask (D64 / D128, hidden D and 2 D, DIR 1 / 2, B = 1 / 2;
  hidden D only at the lengths the packaged K1 / K3 serves) pretuned (`kernels/_pretune.py`), then re-ranked like the bidirectional cells
  (candidates: the pretuner's top 4, the kernel default, the MASK=1 entry; interleaved CUDA-graph A/B of the module forward, 9 rounds): every
  candidate bitwise equal to the default; best / default mean 0.985, L128 0.84-0.97 (the default's wide CTAs leave SMs idle), elsewhere
  0.98-1.00. A cell whose best was not >= 1 % faster than the default lists the default first (88 of 116; 28 cells change the tiles). A
  no-mask single-direction call reads these cells at its exact (B, L) only (`h100_inference._select_config`, `near=()`): the nearest
  cell's tiles measured up to 1.20x the module time of the length's own kernel default between the grid lengths (41 of 172 off-grid
  shapes > 1.01x, e.g. D64 / D128 L144 1.08-1.20x, D64 hidden 128 L1104 / 1296 1.10x), so every other no-mask call (other L, B > 2)
  keeps the kernel default as in rc/2.5.13. The bidirectional DIR 0 MASK=0 cells (2.5.12) are read the same way since 2.5.13 (the nearest
  cell measured 1.08 - 1.09x at D64 L912 / 1104, 1.06 - 1.07x at D128 L144 / 176; every cell is bitwise equal to the default, so the
  outputs are unchanged). Table version 6 -> 7.

Bitwise equal to rc/2.5.13 in separate processes (sha1, 237 cases: single direction D64..D512 inference L17..2048, masks, B = 1 / 2, hidden
D / 2 D; training D64..D512 y, dx and every parameter gradient; bidirectional D64..D256 inference). Module graph replay against rc/2.5.13 in one
process (61 inference cases, D64 / D128, hidden D / 2 D, both directions, L128..2048, B = 1 / 2, masks; rc/2.5.13 route by switching both
tables back; same-route control captured separately; cool = median of 6 rounds after 0.5 s idle, sustained = mean after a 1 s burn): mean
0.991 cool / 0.993 sustained (control 1.001 / 1.000); D128 L128 0.90-0.92, D64 L768 / 1024 0.97-0.98 (B = 2 L768 incoming 0.96), D128
incoming L768 0.97, D64 / D128 L1024-1536 0.98, D64 hidden 128 L2048 0.98; worst ui D64 L256 1.014 (control 1.011) and ui D64 L1536 1.015
cool / 0.986 sustained.

Port K3, the default since 2.5.12 (`h100_inference.PORT_K3`, `FOLDJET_ENGINE_TRIMUL_BIDIR_PORT_K3=0` switches it off; D128 inference, L >= 160): the packaged K1 in its save-statistics l2 form (planes unchanged), the contractions, the port K3 (`h100_b200style.rowpad_k3`). Not bit-identical (bf16 ulps). Error against an fp64 reference (same bf16 weights): rms 3.82e-3 against 4.12e-3 of the packaged K3 (-7.4 %) on random inputs at every length / mask / B = 2 case measured (36 cases), max error lower in 32 of 36 and higher in 4 (L160 tail, L300 tail, L384 none and ones: +3 .. +14 %), real activation inputs equal (output rounding bound: 6.83e-2 / 6.84e-2, 7.14e-2 / 7.14e-2, 1.289e-1 / 1.289e-1). Module graph replay on top of the table: K3 stage -8 % (L1024) .. -15 % (L2048), module 0.963 of the default (mean over L = 128..2048 step 32; 0.977 / 0.985 / 0.976 / 0.977 at L256 / 512 / 1024 / 2048 against the table-less route in a separate run). D64 measured no gain (its K3 is already the port's) and is not served; L < 160 loses the fold launch (2 us).

Engine accuracy standard (measure/accuracy.py, registry row 95 = D128, every length, eval + train, port K3 on vs off; 2026-11-16): no light changes (eval L128-768 GREEN with it on and off; training is not on the route: its records are the same, 10 GREEN and the 2 YELLOW gradients of before). Eval max error / tol 8e-3 off -> on: L256 4.65e-3 -> 4.28e-3, L384 4.83e-3 -> 4.94e-3, L512 4.65e-3 -> 4.94e-3, L640 4.94e-3 -> 4.58e-3, L768 5.03e-3 -> 4.76e-3 (L128: below the minimum length, same route). Rows of the other widths do not reach it (D128 only). `BidirectionalTriangleMultiplication.backend_versions["cuda:h100_sm90"]` 6.

### Bidirectional inference: route per width, what applies, %SOL (2026-11-16, branch `fp8/bidir-tm`; measured, default bf16 route)

Which kernels run (one sample, `BidirectionalTriangleMultiplication`, d_hidden = d_pair, eval, no dropout; kernel names from the profiler):

| d_pair | inference route | which of the single-direction improvements apply |
|---|---|---|
| 64 | packaged K1 `tmn_k1_z64_h128` -> two cuBLAS bmm (`nvjet_tst`, TNT / NTT on transposed views) -> packaged K3 `tmn_k3_z64_h128`, any L >= 16 | `K3_EXTRA` (2.5.9 K3 pipe flags): no, they exist only in `b200style/k3.cu`, which the one-direction row-padded form uses; the packaged K3 is a different kernel. Host transpose / stats / min-L / FP8 prebuild entries: no (FP8-only items; the bf16 bidirectional route has no host transpose: the second contraction is a transposed view) |
| 128 | packaged K1 `tmn_k1_z128_h256` -> two bmm -> packaged K3 `tmn_k3_z128_h256`, any L >= 16 | same; FP8 planes (new, opt-in): L >= 256 |
| 256 | B200-style port, direction 0: `mw_b200style_k1_direct` -> two bmm -> `mw_b200style_fold` -> `mw_b200style_k3_static` (token-flat), L % 128 == 0 (B = 1 at other L: the `cuda` backend refuses; B > 1: padded to 128) | `K3_EXTRA`: not applied by design (D256 / D384 build the plain K3, slower with the flags). FP8 planes (new, opt-in): L >= 1024 |
| 384 | the port at every L % 128 == 0 except (D384, L768): `h100_wide_inference` | none (no FP8 route) |
| 512 | the port except (D512, L384): `h100_wide_inference` (D512: separate input LN, `k1ss`, `k3reorder`) | none |

Training: D64 `h100_d64_b200gate`, D128 `h100_training`, D256 / D384 / D512 the port (B = 1 at L384 / 768: `h100_wide_training`); none of the FP8 / K3-pipe items applies (inference only).

Candidate "bidirectional D64 / D128 through the port's row-padded form (direction 0: direct K1 at h = 2 D, `K3_EXTRA` K3 over 2 D channels)": measured against the packaged route and REJECTED: 25-40 % of the output elements differ (max 3-6e-2, a few bf16 ulp: the folded LN_out of k3.cu is a different rounding order than the packaged K3's), so it is not bit-identical, and the module is slower except at D128 L1024 (graph replay, candidate / default): D64 L256 / 512 / 1024 / 2048 1.10 / 1.08 / 1.06 / 1.03, D128 1.04 / 1.01 / 0.97 / 1.00. The pipe flags are bit-identical to the plain K3 inside that candidate (0 differing elements at D64 / D128, 4 lengths) and give it 0.3-3 %. The packaged unit's own K3 experiment macro `TMN_K3_EARLYP=1` (identical bytes, 0 differing elements) measured (graph replay, EARLYP / default) D64 L256..2048 1.000 / 1.001 / 0.997 / 1.029, D128 0.996 / 0.998 / 1.000 / 1.012: no gain, not enabled.

%SOL of the default bf16 route (CUDA-graph replay of the module, profiler device time per kernel, same-callable control within 0.5 %; SOL = max(bytes / 3.05 TB/s, FLOPs / 748 TF cuBLAS bf16): K1 reads z, writes 8 D n^2 B of planes and 8 n^2 B of stats, 16 n^2 D^2 FLOPs; the two contractions 4 D n^3 FLOPs; K3 reads the tri planes 4 D n^2 B and z, stats, writes y, 6 n^2 D^2 FLOPs):

| D | L | K1 ms (%SOL) | contraction ms (%SOL) | K3 ms (%SOL) | graph ms | module %SOL |
|---|---|---|---|---|---|---|
| 64 | 512 / 1024 / 2048 | 0.069 (81) / 0.269 (83) / 1.224 (73) | 0.077 (85) / 0.409 (90) / 3.086 (95) | 0.056 (79) / 0.205 (87) / 0.809 (88) | 0.198 / 0.889 / 5.031 | 84 / 86 / 90 |
| 128 | 512 / 1024 / 2048 | 0.162 (69) / 0.624 (71) / 2.463 (72) | 0.150 (88) / 0.833 (88) / 6.043 (97) | 0.120 (74) / 0.460 (77) / 1.832 (77) | 0.413 / 2.011 / 11.02 | 80 / 76 / 82 |
| 256 | 512 / 1024 / 2048 | 0.411 (89) / 1.775 (83) / 6.779 (87) | 0.293 (90) / 1.779 (83) / 12.64 (93) | 0.252 (70) / 1.090 (65) / 4.202 (67) | 0.963 / 4.674 / 24.11 | 84 / 78 / 85 |
| 384 | 512 / 1024 / 2048 | 1.056 (78) / 4.227 (78) / 13.21 (100) | 0.429 (92) / 2.393 (92) / 18.22 (97) | 0.512 (61) / 2.027 (61) / 8.284 (60) | 2.041 / 8.991 / 44.75 | 75 / 75 / 80 |
| 512 | 512 / 1024 / 2048 | 1.989 (74) / 8.139 (72) / 33.80 (70) | 0.565 (94) / 3.271 (90) / 24.44 (96) | 0.897 (61) / 3.596 (61) / 14.52 (61) | 3.572 / 15.34 / 73.07 | 71 / 72 / 76 |

(L256 and L768, 1536 in `~/miniworld-engine-scratch/fp8/bidir/res/brk_base_*.jsonl`. The D384 L2048 K1 row at 100 % is 13.2 ms against a 13.2 ms tensor floor at 748 TF: the K1 of that cell runs at the cuBLAS-measured peak; the L1024 K1 78 %.) Removal ablations (graph replay with one stage launch removed, outputs wrong, `res/abld_*.jsonl`, marginal = base - ablated): D128 L1024 K1 0.55 / contraction 0.76 / K3 0.46 ms (kernel times 0.62 / 0.83 / 0.46); D256 L1024 1.75 / 1.90 / 1.31 (1.78 / 1.78 / 1.09); D64 L1024 0.31 / 0.39 / 0.23 (0.27 / 0.41 / 0.21). The stages are serial (marginals add up to the module time within 10 %); at L2048 the removal of K1 or of the contraction lets the other stage run on empty / stale planes and the power-bound GEMM runs faster (D128 L2048 marginal of the contraction 7.4 ms vs 6.0 ms kernel time): the L1024 marginals are the ones to read. These ablations establish the stage times, not what bounds a stage: no removal ablation of K1's or K3's internals (loads / stores / LN / gate) was run for the bidirectional kernels, so no bound is claimed for the sub-90 % rows.

### Batching, lengths, chunking

Every width takes B samples per launch (`MAX_BATCH_BY_WIDTH` = 48 at D64-D512): tokens b-major, K1 stacks the samples along its
slow token axis (`rows = B L`, each row reads its own sample's mask), the contraction batches over channels x B, everything after
it is token-flat and reads the row-dropout scale `[B L, D]` per sample. A call with more samples, or a working set above
`CHUNK_MEMORY_FRACTION = 0.85` of total device memory (bytes per pair token per channel: `_WORKING_SET_PER_CHANNEL`,
`_HELD_PER_CHANNEL`), runs in balanced chunks (`_plan`, a pure function of shapes, mode and total memory); training chunks are one
autograd node (`_Chunked`), plain or checkpointed, writing y / dx in place. Training: L % 128 == 0, 128 <= L <= 10240. Inference:
any L >= 16; B > 1 at L % 16 != 0 is padded on the host to 16 (D256+: 128) with masked pad tokens.

## Triton path

`trimul_inproj/triton/`, B = 1 per launch sequence (the module loops over samples, `_per_sample`):

- `input_ln_residual` (LN_in and the identity residual as one autograd function) -> `bidir_front_triton`
  (`trimul_gemm_gate_mmajor`: masked gated projections written channel-major; in training also the preactivations) ->
  cuBLAS bmm per channel (`contract.packed_forward` for both directions).
- Inference: `trimul_back_triton` (`trimul_outproj_layernorm_gemm_gate`: LN_out + projection GEMM + gate GEMM + product +
  residual in one kernel).
- Training (bf16): LN_out materialised (`layernorm_linear` te-style) -> `output_f567_train` (projection / gate GEMMs, dropout,
  residual; saves y, proj, gate). Backward: `gate_elem_bwd_ew` (`gated_projection_bwd_gate_dropres`), LN_out backward, the plane
  gradients on cuBLAS, `front_bwd_dW` (`trimul_bwd_gate_packed`: the gated-GEMM elementwise backward fused into the weight-gradient
  GEMM inputs), `input_dual_bwd` (the two input dgrad GEMMs fused), `trimul_input_ln_residual_bwd` (LN backward + residual gradient).
- The training path always carries a dropout scale (ones when p_drop is 0).

## Numerics

- Inference K1 / K3: fp32 LN statistics (two-pass, centred); LN output bf16; `gate * proj * mask` on fp32 accumulators -> bf16
  planes; contraction bf16 operands, fp32 accumulation, bf16 t; K3 LN_out in fp32 statistics, projection / gate on fp32
  accumulators.
- Parameters: projections fp32 (master) or bf16, cast to bf16 for the kernels; LN affine must be fp32. Training builds with
  `MASTER_FP32=1` return fp32 gradients for fp32 masters.
- No fp32 TriMul kernel exists (policy; `_trimul_cuda_route` refuses non-bf16 pairs).
- Determinism: the port's backward sums LN / gate partials with `atomicAdd` (`wide_bwd.cu`), so its gradients agree run to run only
  up to fp32 summation order.

## Launch configs

`kernels/trimul_inproj/configs/h100_sm90.json`:

- `trimul_fwd_sm90_cuda` (the packaged K1 / K3 tiles, read by `h100_inference._select_config` through `choose`): keys
  `bfloat16|B=1,CH,CZ,DIR,L,MASK=1` for (CZ, CH) = (64, 64), (64, 128), (128, 128), (128, 256), (256, 256), (384, 384), DIR 0 / 1 / 2,
  L 128-768; calls without a mask (`MASK=0`, B = 1 / 2): the bidirectional D64 / D128 cells (CZ / CH 64 / 128, 128 / 256, DIR 0,
  L128-2048; 2.5.12) and the single-direction D64 / D128 cells (64 / 64 L128-768, 128 / 128 L128-640, 64 / 128 and 128 / 256
  L128-2048, DIR 1 / 2; 2.5.13 candidate), ranked by a CUDA-graph A/B of the module forward, every entry bitwise equal to the kernel
  default; a missing key takes the nearest entry over (B, L) with the same CZ / CH / DIR / MASK, else the kernel default, except a
  call without a mask (single direction or bidirectional), which takes its exact (B, L) key or the kernel default.
- Triton: `trimul_outproj_layernorm_gemm_gate_triton`, `trimul_output_f567_train_triton`, `trimul_bwd_gate_packed_triton`,
  `trimul_input_ln_residual_bwd_triton`, `gated_projection_gate_dropres_triton`, `gated_projection_bwd_gate_dropres_triton`,
  `trimul_gemm_gate_mmajor_triton`, `trimul_input_dual_bwd_triton` (exact key lookup). `trimul_bwd_gate_packed_recompute_triton`
  has no entry and runs its default config.
- `kernels/tm1/configs`, `kernels/tm2/configs` hold tables for the unused tm1 / tm2 kernels.
- The other CUDA paths use family JSONs under `h100_sources/` (`b1/configs.json`, `single_output/selection.json`,
  `wide_forward/selection.json`, `uni_wide/selection.json`, `wide_train/lt_selection.json`) and hard-wired per-width tiles.

## Limits / unsupported calls

`cuda`: bf16 pair only; capability (9, 0) (capability (8, 0) goes to `_trimul_cuda_route_sm80`; it takes 320 / 448 one direction, bf16 inference and training, `sm80_wide.ODD_WIDTHS`); square pair and bool `[B, L]` mask; LN eps 1e-5 and fp32 LN affine; d_hidden = d_pair,
or 2 d_pair in one direction at D64 / D128 (other hidden widths, and every width outside 64 / 128 / 256 / 384 / 512, are refused; 320 / 448: one direction, the port only: inference any L, training L % 128 == 0);
training lengths L % 128 == 0 up to 10240; D128 training only on a 132-SM device. `triton`: bf16 pair, `contract.hidden_refusal`.
`cueq` / `anthropic`: single direction only. `TriangleMultiplicationRF3` has no `cueq` backend
(the library op has no 1 / L); its `cuda` takes one sample's contract (`pair[:1]`) when the samples' masks may differ. Any refusal is a reason string (`BackendUnsupported`), never a fallback.

## Wave-balanced K1 / K3 at the 64-multiple lengths (single-direction D320 / D384 / D448 inference)

The K1 and the static K3 of the port are persistent kernels (one CTA per SM, a 128-token tile). A call whose tile count is not near a whole number of
waves leaves the last wave mostly idle: D384 L192 has 288 tiles on 132 SMs, 2.18 waves run as 3 (the 128-multiples sit within 3 % of a whole wave).
`h100_b200style_balance` runs `bal_full` whole waves of whole tiles and cuts the R remaining tiles into floor(132 / R) pieces dealt to the first
R x pieces CTAs: a K1 piece is a run of weight-block pairs (each piece repeats the LN_in and the z load), a K3 piece a run of output column blocks
(each repeats the LN_out statistics). Planes and outputs are bit-identical to the unbalanced kernels (the same MMAs in the same order); the 128-multiples
run the unchanged kernels (`plan` returns off when the last wave is nearly full). The patched sources are separate `_bal` builds (new artifact keys; the
existing keys are unchanged). Switches: `FOLDJET_ENGINE_TRIMUL_K1_BALANCE=0`, `FOLDJET_ENGINE_TRIMUL_K3_BALANCE=0`. D512 (k3reorder.cu), the
ring-schedule K1 of D256 and the packaged units are not balanced: for the packaged units a balanced build was bit-identical but gave no gain at L192 / 320
(those kernels are per-tile latency-bound), so it was dropped. Measured cliff (time / linear interpolation of the per-pair-token cost between the
neighbouring 128-multiples): D384 L192 1.18 -> 1.03, D448 1.20 -> 1.05, D320 1.13 -> 1.03.

D256 and the narrow widths at L % 128 == 64 (2026-12-15, H100):

- D256 L192 stays on the packaged K1 / K3 (cliff 1.12): routing it to the port gained only 1.5-2 % in a same-process A/B (0.1122 -> 0.1106 ms)
  and changes the output bits.
- A balanced schedule for the ring-schedule K1 of D256 was built and dropped: outputs bit-identical, no gain (K1 kernel time L320 105 vs 103 us
  plain, L640 364 vs 345).
- cuBLASLt entries at (832, incoming, 128 planes) and (704, incoming, 128 planes): 0.95 / 0.97 of the previous pick in the module replay,
  outputs bit-equal. The 128-plane uni table also serves D64 with two samples, not re-measured there. D256 704 / 832: no candidate gains over 1 %.

## Historical numbers

Historical (from the 2026-10-15 note, H100 80GB, compiled + manual CUDA graph, B = 1, fp32 masters, mask probability 0.1, L
128-1024, D 64-512; not re-measured under the current measurer): the CUDA path was the fastest of PyTorch, cuEquivariance and
NVIDIA's dtv1 Triton stack in all 240 cells, smallest ratio 1.10x (bidirectional D512 L128 training). From the 2026-10-21 note
(outgoing, hidden = 2 D, token mask 15 %, CUDA graph): 2.1-3.4x cuEquivariance in inference and 2.0-3.7x in training at D64 / D128,
B 1 / 4, L 128-768.

## History

The previous, longer notes (H100 TriMul, trimul_inproj, tm1 / tm2, the module, the Anthropic payload) were deleted; see git
history.

## Experimental: e4m3 planes between K1 and the contraction (opt-in, off by default)

`kernels/trimul_inproj/cuda/h100_b200style_fp8.py`, `_h100_fp8.py` (2026-11-14, branch `fp8-trimul-fwd`). Single direction, one sample, D128 / D256
(hidden = pair), bf16 inference, capability (9, 0). Nothing runs unless `h100_b200style_fp8.POLICY` (env `FOLDJET_ENGINE_TRIMUL_FP8`) is set, so every
default route (and every token / judge result) is unchanged.

- K1 (`h100_b200style_direct.front(qinv=...)`, `tmn_kernels.cuh` `TMN_K1_F8`): the n128 blocks (D128 takes the `(2, 64, 6, 1, 1, 6, 128)` tile in this mode),
  the projection weights prescaled per plane channel by a power of two, planes written as e4m3 bytes (saturating `cvt.rn.satfinite.e4m3x2`, byte
  exchange between neighbouring lanes, 64-byte rows, 64B-swizzled TMA store). Incoming: K1 reads the pair through a transposed tensor map, so the planes come out
  transposed (K-major) and the LN statistics are transposed afterwards.
- Contraction: cuBLASLt batched e4m3 GEMM (TN, bf16 out, no FAST_ACCUM: the tensor-core accumulator is promoted to fp32 periodically). Per-channel scales
  factor out of the contraction exactly (`t = sa sb sum_k qa qb`); scales are powers of two, so the rescale is exact in bf16.
- K3 (`k3.cu` `K3_CSCALE`): the scale `sa sb` is folded into the projection operand `Wpf` (host, exact) and weights the LN_out statistics.
- Scales: `dynamic` (exact amax of the bf16 planes, a bf16 K1 pre-pass: numerics only) or `calib` (first call of a module, 4x headroom, static afterwards).

### Selecting the FP8 routes (opt-in; every default route is bit-identical, 24 configs D64/D128/D256 checked against origin/main ac7b5f5d7)

| env (read at import) | effect |
|---|---|
| `FOLDJET_ENGINE_TRIMUL_FP8=calib` + `FOLDJET_ENGINE_TRIMUL_FP8_GUARD=lazy` | e4m3 planes (bf16-compute K1), cuBLASLt e4m3 contraction, static calibrated scales, lazy overflow guard (graph-capturable) |
| `FOLDJET_ENGINE_TRIMUL_FP8_FASTACC=1` | cuBLASLt fast accumulation of the e4m3 contraction: 1.07-1.08x of the contraction at L>=1024, module output moves by < 0.1 % of the update (the error of the route is unchanged to 4 digits on real Protenix dumps) |
| `FOLDJET_ENGINE_TRIMUL_FP8_K1=1` | the K1 projections themselves in e4m3 (EXPERIMENTAL: update error 6.9 % vs 3.8 % for planes only; FAILED the Protenix n=12 trunk-seed pLDDT criterion: never a default) |

D128 FP8 planes now use the three-warpgroup K1 tile `(3, 64, 6, 1, 1, 6, 128)` (24 KB ring slots; bf16 weights in z-chunk-sized slots, one `[64 k][128 rows]` TMA load per slot):
K1 0.84-0.90x of the two-warpgroup tile, planes bit-identical. D256 cannot take it (the ring would need 8 slots x 24 KB). D64 is not covered (the n128 ring K1 does not run at D64).
cuBLASLt heuristic candidates (8) and a neighbourhood sweep of tile / stages / cluster / swizzle around the top candidate (168 valid configs at D128 L2048) found nothing faster than the
default heuristic pick (1.29 PFLOPs = 65 % of the dense e4m3 peak), so the contraction algorithm is not a lever.

### FP8 planes: what changed on 2026-11-15 (`fp8/tm2`; numbers and the per-stage table in `docs/fp8.md`)

- Incoming: K1 reads the pair through the transposed map and now stores the LN_in statistics at the swapped pair token itself (`K1Params.stats_t`, a field in the padding after `rows`, read only in `TMN_K1_F8` builds), so K3 reads them directly: the host transpose of `xs` (4 host ops + one elementwise kernel, 3-14 us) is gone.
  The amax buffer is allocated once per module (it was a `torch.zeros(1)` per call through `setdefault`). Output bytes unchanged.
- Min-L gates (`MIN_L`, `FOLDJET_ENGINE_TRIMUL_FP8_MINL`): D128 out 144, D128 in 192, D256 out 224, D256 in 144, bidirectional D128 256, bidirectional D256 1024; below them the bf16 route runs unchanged.
- Bidirectional block (2026-11-16, `fp8/bidir-tm`): `h100_b200style_fp8.run(direction=0)` runs the two directions as two single-direction FP8 K1 + e4m3 contractions into one `tri` and one K3 over 2 d channels (`K3_CSCALE=1`); numbers and the audit of the default bidirectional routes in `docs/fp8.md` and "Bidirectional inference" above.
- Prebuild: the FP8 K1 tile(s) and the `K3_CSCALE` K3 (row form; D256 also the token-flat form) are in the sm90 plan (`kernels/trimul_inproj/cuda/__init__.py`); an FP8 forward against a prebuilt bundle and an empty JIT cache compiles nothing.
- Measured (graph replay, module, vs the 2.5.9 default): D128 -9 .. -25 % (L256 .. L2048), D256 -4 .. -16 %. The contraction is a serial stage (removing the cuBLAS call removes exactly its time); the K1 overflow guard costs < 1 % (K1 with the amax pointer removed);
  D256 is capped by Amdahl (contraction 30 % of the module, e4m3 1.47x of it) and its FP8 K1 is 2-6 % slower than the bf16 K1.

### FP8 planes at D64 / D384, bidirectional D64 / D384, B > 1 (3.0.0 exploration, branch `fp8x/trimul`, 2026-11-17; numbers in `docs/fp8.md`)

- K1 (`tmn_kernels.cuh`, `TMN_K1_F8` builds only): an e4m3 plane store for the n64 weight blocks (32 plane channels per block, accumulator groups
  q < 4 gate / q + 4 projection): the n128 form's byte exchange on four column groups, staged `[32 ch][64 tok]` (64-byte rows, 64B swizzle), one TMA
  store per block. `h100_b200style_direct.F8_CFG`: D64 takes the long D64 direct tile `(3, 64, 4, 1, 1)` (BJ 64: TMA stores), D384 the D384 direct
  tile of the bf16 route `(2, 64, 2, 6, 1)` (an n128 D384 ring does not fit shared memory). The n64 blocks take unhalved prescaled weights
  (`prescale(..., half=False)`: no `TMN_K1_FOLD`).
- K3: the route's existing `K3_CSCALE` K3; D384 at L % 128 == 0 takes the token-flat K3 (the D384 default tile), else the row form.
- `serves`: widths `WIDTHS = (64, 128, 256, 384, 512)`, 1-16 samples (`MAX_SAMPLES`; B > 1 runs `run_samples`, the one-sample route per sample into one
  output); gates in `MIN_L` (D64 512, D384 128, bidirectional D64 2048, bidirectional D384 1024).
- D512: served (branch `fp8c/if2-d512`, docs/fp8.md "IntelliFold2 D512: TriMul planes"): one direction, L % 128 == 0; K1 = the packed shared-resident `k1ssregtune.cu` built with `F8PLANES` (e4m3 plane store, transposed read for the incoming direction), K3 = `k3reorder.cu` with `K3_CSCALE=2`. Bidirectional D512 is not served.
- Default route: unchanged (the header code is under `TMN_K1_F8`; sha1 of the outputs against the base tree in `docs/fp8.md`).

### Length-64 round 3: D256 L192, D128 incoming L832 (branch `len64-trimul-rest`, 2026-12-15)

Cliff = t(L) / (L^2 * mean of the neighbours' t / L^2), measured in one process with old and new interleaved (10 rounds, the same
weights; both sides use the folded K3 weights).

| case | cliff old | cliff new | time new / old (us) |
|---|---|---|---|
| D256 L192 | 1.146 | 1.052 | 103.9 / 113.2 |
| D256 L320 | 1.074 | 1.072 | 253.5 / 253.6 |
| D128 incoming L832 | 1.054 | 0.999 | 635.0 / 669.4 |
| bidirectional D128 L832 | 1.068 | 1.057 | 1127.8 / 1147.8 (noise: the changes do not touch this route) |

- D256 L192 leaves the packaged tmn unit for the B200-style port (`D256_ODD64_PORT`, `FOLDJET_ENGINE_TRIMUL_D256_L192_PORT`) with the wave-balanced
  ring K1 (`h100_b200style_balance.patch_ring`: ring schedule 6 walks the (z group, weight blocks) units of the balanced schedule; output bit-identical
  to the unbalanced K1 at L192 and L320). Output differs from the packaged unit (different route): accuracy vs fp64 0.00451 (L128 0.00481, L256 0.00465,
  pytorch 0.00627).
- D128 incoming L832 (rowpad form): K1 reads the pair transposed and stores the LN_in statistics at the swapped token (`stats_t`, now also outside
  `TMN_K1_F8` through `TMN_K1_STATS_T`), so the contraction is the NT form. Output bit-identical.
- K3 weight fold is cached per parameter version (`_capture.param_forms`), not launched per call.
- Not reached: D256 L320 (1.072: the excess is spread K1 +10 us, contraction +5 us, K3 +4 us; the contraction is at 61 us against a DRAM floor of about 52 us,
  so an own contraction kernel gains at most about 5 us). Ring balance at L320 / L448 / L704 gives nothing (L704 slower), K3 BN=128 is slower
  (98.8 vs 80.7 us at L320), a row-split cuBLAS contraction is slower, the K1 tile variants are not better. Bidirectional D128 L832 (1.057): the
  contraction costs about 80 us over the interpolation (cuBLAS 128-tile edge waste, LT_BIDIR candidates worse), K1 variants not better.

## Training at the 64-multiple lengths (single direction and bidirectional, D320 - D512; 2026-12-15, H100)

Training step (forward + backward, B = 1, p_drop 0.25, bf16 activations / fp32 masters, warm CUDA graph) cliffs were measured for every width. D64, D128,
D64 with hidden 128, D320 and RF3 are within 1.05 already; D448 (1.08 - 1.13 at L192 / 320 / 448 / 576 / 704), D512 (1.05 - 1.10) and D384 / D256 / bidirectional at
L320 (1.05 - 1.07) were not. Two causes, both fixed without changing a bit of the outputs:

- Wave quantisation of the training kernels, as for the inference K1 / K3: the TMA-saving K3 (`k3d384_tmasave.cu` D320 / D384 / D448, `k3tmasave.cu` D512), the
  backward front `k1wb` (D320 / D448) and the D512 fronts `k1sssave.cu` (forward and backward) run balanced builds (`h100_b200style_balance.patch_k3`,
  `patch_sssave`, `headers(backward=True)`). Switches `FOLDJET_ENGINE_TRIMUL_K3_SAVE_BALANCE=0`, `..._K1_BWD_BALANCE=0`, `..._K1_SAVE_BALANCE=0`.
- torch.mm's heuristic is poor for the D448 backward GEMMs at odd lengths (64 x 512 tile, N = 448: dxn 2.1x, dt 1.9x slower than the best cuBLASLt index).
  `h100_b200style_gemm.SELECTION_ODD` holds 33 (width, role, length) entries picked from a sweep of the heuristic indices, only those that are bit-equal to
  torch.mm and at least 6 % and 8 us faster (`ODD_SELECTION = False` turns them off).

Same-process A/B (old = the unmodified len64-all kernels), step ms, cliff in brackets: D448 L192 1.50 -> 1.20 (1.12 -> 0.90), L320 3.60 -> 2.96 (1.13 -> 0.93),
L448 6.67 -> 5.89 (1.11 -> 0.98), L576 10.97 -> 9.70, L704 17.12 -> 14.58 (1.11 -> 0.96). Remaining cliffs above 1.05 (D512 L320 1.06, bidirectional D512 L320 /
L448 / L704 1.06 / 1.07 / 1.06) come from the legacy 384 / 768 path (`h100_wide_training`), which is faster than the port and is the neighbour in the metric.
D448's backward is run-to-run nondeterministic (atomic column sums of the aux unit, 7 of 12 tensors differ by a few bf16 ulps between two runs of the
plain schedule); the A/B and `test_balanced_training_matches_the_plain_schedule` compare y and dx bit-exactly except for D448's dx and every parameter
gradient within 2^-7 of the maximum.

## D256 inference at L320: dynamic ring K1, and the 64-token K1 that lost (2026-12-15, H100)

- The D256 ring K1 (schedule 6) claims its tiles from a per-launch counter at L320, one and two directions (`h100_b200style_balance.patch_ring_dyn`,
  `DYN_K1`, `FOLDJET_ENGINE_TRIMUL_K1_DYNAMIC=0` turns it off): the CTA's first tile is `blockIdx.x`, later ones are taken from the counter and handed to the
  consumers through an 8-entry shared queue. K1 109.3 -> 100.5 us at L320; module 253.1 -> 248.6 us (outgoing), 252.6 -> 246.4 (incoming), bidirectional
  415.4 -> 413.9. Planes bit-identical to the static schedule (`test_dynamic_ring_k1_is_bit_identical_to_the_static_schedule`). Other lengths (L192 110 vs 104 us,
  L448 - L832) gain nothing, so the claim is on at L320 only. A dynamic K3 gained nothing.
- Per-CTA tracing: a lone K1 tile takes 11 - 12 us, 16 us in a contended wave (L2 weight stream); static striding leaves a 88 - 97 us spread of CTA finish times.
- A native 64-token K1 tile (`NATIVE64`, `FOLDJET_ENGINE_TRIMUL_K1_NATIVE64=1`, off by default: one consumer warpgroup per CTA, two CTAs per SM, n64 weight
  blocks) streams the weights twice per token and is slower than the 128-token ring K1 from L192 on (module, same process): L192 1.03, L256 1.08, L320 1.08,
  L384 1.11, L512 1.14, L768 1.18, L960 1.20 (L64 0.80, L128 1.01). Two warpgroups sharing one ring must run the same weight block, so independent 64-token
  tiles need private rings (the same doubled stream); a multicast cluster is one 128 tile in two CTAs (same wave count), and the 64-granular residual of the
  dynamic claim is about 3.5 us of 248 (100.5 us measured against 800 x 16 us / 132 = 97 us).

### Training at the 64-multiple lengths, second round (2026-12-15)

Same-process A/B on the cells whose cliff stayed above 1.05 (old = the round-one kernels, i.e. `ODD2_SELECTION` / `BMM_SELECTION` off; step = forward + backward,
B = 1, p_drop 0.25, bf16 / fp32 masters, warm CUDA graph, min of 5 round medians; the neighbours L - 64 / L + 64 are the 128-multiples, L = 384 / 768 on the legacy
`h100_wide_training` path, unchanged). Two changes, both bit-identical in y, dx and every parameter gradient (`test_balanced_training_matches_the_plain_schedule`):

- `h100_b200style_gemm.SELECTION_ODD2`: 18 more cuBLASLt heuristic indices for the backward GEMMs (>= 2 % and >= 4 us over torch.mm, bit-equal).
- `h100_b200style_gemm.SELECTION_BMM`: the plane contraction (forward and backward bmm, [P, L, L] x [P, L, L], P = 256 / 384 / 512) through a cuBLASLt index per
  (L, P, a transposed, b transposed) instead of torch.bmm's pick (20 entries at L 320 / 448 / 576 / 704, 2-8 % per call, bit-equal; torch.bmm takes 224 x 64 tiles at
  L448). Training only (`_contract(..., sel=save)`, `_contract_bwd_sel`); inference keeps its route.

| cell | L | step old / new (ms) | cliff old -> new | pytorch (ms) |
|---|---|---|---|---|
| bidirectional D512 | 448 | 10.86 / 10.76 | 1.070 -> 1.061 | 40.8 |
| bidirectional D512 | 704 | 27.11 / 27.08 | 1.057 -> 1.056 | 168.4 |
| bidirectional D256 | 320 / 448 / 704 | 2.106 / 3.786 / 9.423 -> 2.099 / 3.758 / 9.314 | 1.052 / 1.034 / 1.028 -> 1.048 / 1.026 / 1.016 | 9.6 / 19.8 / 78.2 |
| bidirectional D384 | 320 / 448 / 704 | 3.568 / 6.734 / 16.97 -> 3.543 / 6.670 / 16.75 | 1.051 / 1.042 / 1.029 -> 1.044 / 1.032 / 1.015 | 14.6 / 30.0 / 121.5 |
| single D512 | 448 / 704 | 6.320 / 15.77 -> 6.317 / 15.66 | 1.050 / 1.046 -> 1.049 / 1.039 | 29.6 / 140.4 |

Cliffs still above 1.05 (run-to-run spread of the metric about +-0.01): bidirectional D512 L320 1.055-1.064, L448 1.061, L704 1.056; single D512 L320 1.060-1.064;
single D384 L320 1.050-1.051. They are not wave or tile problems: the port's cost per pair token is flat (D512 single L320 / 448 / 512: 32.8 / 31.4 / 31.5 ns) and the
legacy L384 / L768 neighbour is 12-15 % cheaper per token (27.9 ns), so a 64-multiple at the port's efficiency lands at 1.05-1.065 whatever the schedule.
Measured and dropped: a side stream for the independent backward GEMMs (dwp beside dt / output-LN backward / contraction backward, dw beside dxn / input-LN backward):
0.1-0.5 % (the persistent K1 / GEMM kernels leave no resources for co-residency), +3 % at bidirectional D384 L448; the next tile's input load of
`k1sssave` overlapped with the last weight block (per-slice barriers): 0.0 %; backward front configurations (private store, three stages, wait depth 2): 1.5-8 % slower.
The D512 backward front runs at about 51 % of its tensor floor (563 us of 290 us at single D512 L320), the forward front at 65 %: the epilogue is serialised with the
mainloop of both consumer warpgroups (same weight stream), the remaining gap is a ping-pong redesign of `k1sssave.cu`, not done.

### Training at the 64-multiple lengths, third round: a native 64-token D512 front (2026-12-15)

`k1sssave_t64.cu` (`h100_b200style_ss_t64.py`) is a second implementation of the D512 training fronts (forward `k1sssave`, backward `k1sssavewb`) with the tile as 64 tokens by
design, no tail handling: one CTA owns one 64-token tile (the normalised input resident, 64 KB), the two consumer warpgroups take alternate 128-row weight blocks of the tile
(warpgroup w: blocks w, w + 2, ...), each with its own weight ring (4 stages of 16 KB), so one warpgroup's epilogue overlaps the other's mainloop. Every output element is
accumulated by the same MMAs in the same order as the 128-token front: y, dx and every parameter gradient are bit-identical (`test_native_64_token_fronts_match_the_128_token_fronts`).
Route: `FOLDJET_ENGINE_TRIMUL_K1_SAVE_T64` = `bwd` (default: backward front native, forward front the 128-token kernel), `1` (both native), `0` (neither).

Measured in one process (step = forward + backward, B = 1, warm CUDA graph, min of 5 round medians; old = both fronts the 128-token kernels, new = both native, `T64_CLUSTER` off):

| | L320 uni fwd / bwd front (us) | L448 | L512 | L704 | L960 |
|---|---|---|---|---|---|
| 128-token | 432 / 561 | 810 / 1096 | 1044 / 1429 | 2061 / 2699 | 3131 / 5224 |
| native 64 | 448 / 546 | 832 / 1022 | 1080 / 1343 | 2058 / 2541 | 3183 / 4899 |

The backward front is 3-8 % faster at every length from L256 up; the forward front is 0-4 % slower (the per-tile LayerNorm and the input load are not overlapped and there are twice as
many tiles). Whole step new / old over L64..L960 stays within 0.99-1.01 (L64 1.05-1.07); the cliff column does not move (uni D512 L320 1.066 -> 1.067, L448 1.062 -> 1.052, bidirectional
L320 1.068 -> 1.076, L448 1.061 -> 1.057, L704 1.051 -> 1.063): the legacy L384 / L768 neighbours stay cheaper per token, so the target <= 1.05 is not reached by the fronts alone.

Findings that decided the design (uni D512 L320, fronts fwd / bwd, microseconds):
- weight ring depth per warpgroup: 2 stages 757 / 848, 3 stages 535 / 621, 4 stages 444 / 542 (the stream is latency bound; smem allows at most 4 per ring);
- a cluster of two CTAs sharing one multicast weight stream (`T64_CLUSTER=1`, two different tiles) is 2x slower (848 / 1044 at 3 stages against 535 / 621 without): the pair
  runs in lockstep and the remote release of every slot adds a round trip;
- the earlier in-warpgroup variant (two accumulator sets, the next block's first MMAs issued before the epilogue) is rejected by ptxas ("wgmma.mma_async instructions are serialized
  due to non wgmma instructions reading accumulator registers"), so it cannot overlap anything.

### Training at the 64-multiple lengths, fourth round: the preserved plan at odd multiples of 64 (2026-12-16)

The cliff left after the third round was a route boundary, not a tile effect: L384 / L768 train on the preserved wide plan (forward front saves the
gate / projection preactivations, the backward has no front recompute) and every other length on the port, which is 6-13 % dearer per pair token.
The only part of the preserved plan tied to 128-token tiles is the fused contraction + gate backward (`contract_gp_*`, 128 x 128 tiles of a pair
plane). At odd multiples of 64 that step is `contract_gp_t64.cu` (the same fusion on 64 x 64 tiles, one warpgroup a CTA) below L512, and from L576
the plane contraction by cuBLAS with `gp_epilogue_t64.cu` in place (the fused 64-tile kernel loses at L704); all other kernels are the L384 ones
(run-time token count). At L320 the cuBLAS + epilogue pair takes 289 us, the fused 64-tile kernel 218 us. Cells:
`trimul_h100.LEGACY_ODD64_TRAINING` (B = 1; listed where measured faster).

Port against preserved plan, step ms (forward + backward, p_drop 0.25, warm CUDA graphs replayed round-robin, median of 15 rounds),
cliff = (t / L) over the mean of the neighbours' t / L:

| cell | port, ms | plan, ms | port, cliff | plan, cliff | peak GB, port -> plan |
|---|---|---|---|---|---|
| D256 outgoing L192 | 0.621 | 0.541 | 1.069 | 0.931 | 0.35 -> 0.42 |
| D256 outgoing L320 | 1.396 | 1.297 | 1.072 | 0.996 | 0.95 -> 1.16 |
| D256 incoming L320 | 1.397 | 1.295 | 1.064 | 0.986 | 0.95 -> 1.16 |
| bidirectional D256 L320 | 2.132 | 2.009 | 1.066 | 0.998 | 1.55 -> 1.85 |
| D384 outgoing L192 | 0.971 | 0.854 | 1.072 | 0.943 | 0.60 -> 0.64 |
| D384 outgoing L320 | 2.259 | 2.123 | 1.075 | 1.011 | 1.51 -> 1.75 |
| D384 incoming L320 | 2.269 | 2.114 | 1.069 | 1.001 | 1.51 -> 1.75 |
| bidirectional D384 L192 | 1.548 | 1.352 | 1.074 | 0.941 | 0.82 -> 1.32 |
| bidirectional D384 L320 | 3.676 | 3.478 | 1.079 | 1.018 | 2.30 -> 3.13 |
| D512 outgoing L320 | 3.431 | 3.119 | 1.071 | 0.982 | 1.98 -> 2.32 |
| D512 incoming L320 | 3.417 | 3.130 | 1.066 | 0.979 | 1.98 -> 2.32 |
| bidirectional D512 L320 | 5.798 | 5.239 | 1.094 | 0.987 | 3.05 -> 4.24 |
| D512 outgoing L448 | 6.454 | 6.080 | 1.040 | 0.984 | 3.80 -> 4.54 |
| bidirectional D512 L448 | 10.936 | 10.249 | 1.059 | 0.991 | 5.87 -> 7.87 |
| bidirectional D512 L576 | 18.085 | 17.402 | 0.995 | 0.957 | 9.63 -> 12.71 |
| D512 outgoing L704 | 15.851 | 15.431 | 1.041 | 1.018 | 9.24 -> 11.19 |
| D512 incoming L704 | 15.750 | 15.416 | 1.043 | 1.009 | 9.24 -> 11.19 |
| bidirectional D512 L704 | 27.142 | 27.280 | 1.053 | 1.049 | 14.34 -> 18.76 |

The plan keeps the preactivations for the backward, so the peak rises as in the last column. D256 one-direction from L448, D384 one-direction from
L448 and bidirectional D384 from L448 stay on the port (the plan is slower there). The multiples of 128 do not change route.

Against fa8a1a5b6, each tree in its own process, two runs per tree (L256 / 320 / 384 graphs round-robin, 21 rounds): the L320 cliff 1.063-1.098 ->
0.978-1.020 on all nine D256 / D384 / D512 cells (outgoing, incoming, bidirectional), and L256 / L384 within +1.7 % (same route).

Bidirectional D128 keeps its L320 cliff, 1.059 / 1.060 / 1.060 in three processes of 61 rounds. It is one route at L256 / 320 / 384 (no boundary) and
the excess is tile and wave quantization spread over its kernels: K1 and the saving K3 have 800 row tiles at L320 (6.06 waves of 132 SMs, against 3.88 at
L256 and 8.73 at L384: +21 us), `b1_fused` +25 us, b7 +8 us, and the six [128, 320, 320] contractions have no 192-token tiling (~30 us each). Tried:
every cuBLASLt heuristic algorithm for the three contraction layouts (best 31.7-32.6 us against 29.2-30.3 us of the current call), and the
independent contractions on parallel graph branches (cliff 1.058 -> 1.054, not kept). What is left is leftover-tile scheduling, which is not used here.
