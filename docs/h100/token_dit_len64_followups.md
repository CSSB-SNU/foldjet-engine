# H100 token DiT at L % 64: follow-ups (2026-12-22)

Follow-ups of `16d869fb5` (the fused inference block serves L % 64 on an H100: masked last 64-row tile in `attn_fwd.cu` `attn_inf`,
`attn_tf32.cu` `attn_tf32_inf`, `gemm_swiglu_sm90.cu`). Branch `e-ktdit2`. B200 gates are untouched (they stay at what they were).

## 1. The fp32 (TF32) assertion

`tests/gpu/test_token_dit_len64_sm90.py::test_block_accuracy_vs_float64` first asked for GREEN on fp32 and failed three cases
(L = 192 / 448); the assertion was then relaxed after the results were seen. The evidence for the rule it has now
(`tools/bench/token_dit_fp32_sweep.py`; the registry's own measurer, float64 gold, TokenDiTProtenix af3 `d_pair` 128, `token_single`,
fp32, H100, 81 cases = L {64, 128, 192, 256, 320, 384, 448, 512, 576} x samples {5, 16, 48} x seeds {0, 1, 2}):

| | n | err_backend (min / mean / max) | err_pytorch mean | err / err_pytorch (mean, max) | GREEN / YELLOW / RED |
|---|---|---|---|---|---|
| L % 128 == 64 (tail tile) | 45 | 3.39e-4 / 4.06e-4 / 4.74e-4 | 3.92e-4 | 1.039 +- 0.014 (se), 1.267 | 17 / 28 / 0 |
| L % 128 == 0 (controls) | 36 | 3.34e-4 / 3.94e-4 / 4.93e-4 | 3.89e-4 | 1.016 +- 0.013 (se), 1.252 | 16 / 20 / 0 |

Per length the mean error is 3.8e-4 .. 4.2e-4 with no trend; the controls are YELLOW as often as the tails. The tail-minus-control
ratio difference is 0.023 +- 0.019 (1.2 standard errors): not significant. The error is the TF32 floor of both runs (PyTorch's own TF32
block has it too), and "err <= err_pytorch" (GREEN) is a coin flip around it (ratio sd 0.09). **Decision**: the judge's own failing line
(not RED, 5x) is the right bar, tightened by evidence to: not RED, `err < 6e-4` (1.2x the sweep maximum) and `err <= 1.5 x err_pytorch`
(sweep maximum 1.27, controls 1.25: a tail-tile bug would be a jump, not a 20 % wobble). bf16 stays GREEN. The rule and these numbers are
written into the test.

## 2. Dead warpgroup in the tail tile: no gain, not kept

At L % 128 == 64 the last query tile's second consumer warpgroup (rows 64..127) holds only rows past the sample. It was made to skip its
QK / softmax / PV work (still consuming and releasing the stages so the barrier counts hold) in both `attn_fwd.cu` (`attn_inf`) and
`attn_tf32.cu` (`attn_tf32_inf`), behind `SKIP_DEAD` (default 1; `SKIP_DEAD=0` = the reference build). Same-process alternating
CUDA-graph A/B on the whole TokenDiTProtenix block (n = 2, 9 alternations x 30 replays, L2 flushed, cold + 2nd
dropped, median; outputs of the two builds bit-identical in every case):

| dtype | L x samples | no skip (us) | skip (us) | speedup |
|---|---|---|---|---|
| bf16 | 192 x 5 / 320 x 5 / 448 x 5 / 576 x 5 | 122.8 / 173.8 / 215.0 / 270.5 | 124.1 / 174.5 / 215.1 / 275.7 | 0.989 / 0.996 / 1.000 / 0.981 |
| bf16 | 192 x 16 / 320 x 16 / 448 x 16 | 234.7 / 327.6 / 466.9 | 235.4 / 328.3 / 458.9 | 0.997 / 0.998 / 1.017 |
| bf16 controls | 256 x 5 / 512 x 5 / 256 x 16 | 138.9 / 229.4 / 269.4 | 139.4 / 229.6 / 270.2 | 0.997 / 0.999 / 0.997 |
| fp32 | 192 x 5 / 320 x 5 / 448 x 5 / 576 x 5 | 202.8 / 289.2 / 356.1 / 474.8 | 202.3 / 290.9 / 355.6 / 475.6 | 1.002 / 0.994 / 1.001 / 0.998 |
| fp32 | 192 x 16 / 320 x 16 / 448 x 16 | 384.1 / 532.4 / 762.3 | 385.7 / 532.3 / 763.4 | 0.996 / 1.000 / 0.999 |
| fp32 controls | 256 x 5 / 512 x 5 / 256 x 16 | 216.6 / 375.5 / 437.0 | 217.0 / 374.8 / 436.5 | 0.998 / 1.002 / 1.001 |

Every ratio is inside the controls' spread (the L % 128 == 0 controls, where the skip cannot act, move by the same +-0.3 %); the best case
(bf16 448 x 16, 1.017) is inside the repeat spread (up to 1.5 %). The tail CTA is bound by its key / V / bias stage stream and the other
warpgroup's tensor pipe is not the limit, so freeing it buys nothing. The threshold was >= 1.05x: **reverted** (not in the tree; `SKIP_DEAD` does not exist; the patch and the A/B script are kept outside the repo in `~/kw-tdit2/run/skip_dead.patch`, `ab_dead.py`). Not tried: the same skip in the SwiGLU GEMM's second consumer warpgroup (the task named the attention cores).

## 3. Prebuild of the changed sm90a extensions

`python -m foldjet_engine.kernels._prebuild --arch sm90a --only augmented_attention conditioned_transition --match "augattn_sm90_attn_(fwd|tf32)"`:
the plan has 37 `augattn_sm90_attn_fwd*` / `attn_tf32*` extensions (all carry the changed `attn_fwd.cu` / `attn_tf32.cu` in their key), 28 were
absent, **28 built, 0 failed, 0 absent** (about 160-180 s each, 4 at a time, one job plus a 33 s no-op resubmission that confirmed 0 absent).
Real PXDesign inference (`design generate pxdesign -- infer`, the PDL1 quick start, N_sample 5, 40 steps, bf16, real weights in place):
binder length 80 (N_token 196, padded to 256) and 76 (**N_token 192**, the L % 128 == 64 tile): the log line is
`pxdesign: backends: token=cuda, encoder_atom=cuda, decoder_atom=cuda, encoder_pair=cuda, conditioning=cuda, graph=cuda (...; Triton: none)`,
5 CIFs written, and **no** `[foldjet-engine build] compiling` / `waiting for` line in either log: no first-call compile.
The prebuild plan `--list` of this tree against an unmodified `design` tree (`b8f2c1371`), sm80 / sm90a / sm100: the lists are identical
(87 / 631 / 852 lines, only the timing line differs): no artifact added, none gone, 0 "-" (this branch changes no source).

## 4. Judge tokens that now owe a re-measure (by versions; nothing was invalidated)

`python -m foldjet_engine.judge --gpu CARD owed` on this tree against the tree before `16d869fb5` (`af07f4a3c`):

| card | by version (a changed `version` / `backend_versions`) | no token (the new lengths of the requirement rows 103 / 185) |
|---|---|---|
| h100_sm90 | `adapter:cuda` of **TokenDiTProtenix 8 -> 9, TokenDiTBoltz2 9 -> 10, TokenDiTRoseTTAFold3 8 -> 9, TokenDiTChai1 8 -> 9**: every `cuda` case of those four classes (rows 103-106, 112-116, 149-151, 169, 185-193, 266-272, 292; both dtypes; eval and train) | 60 accuracy + 60 speed |
| a100_sm80 | none (`cuda:h100_sm90` is not their key) | 60 + 60 |
| 5090_sm120 | none | 60 + 60 |
| b200_sm100 | none | 60 + 60 |

h100_sm90 owed 2985 -> 3207 (+222 = 60 new + 162 by version; the Chai-1 / RoseTTAFold3 token DiT classes had no owed case before and now
have), a100 1424 -> 1484, 5090 1488 -> 1548, b200 1504 -> 1564 (accuracy and speed each). The new cases are TokenDiTProtenix rows 103 and 185 at
L = 192 / 320 / 448 (float32 and master, eval, backends cuda cueq pytorch triton; external `anthropic` kit on the `.kit` config): they exist
on every card because the requirement rows are card-agnostic. Rows 103 / 185 are the only requirement change of `16d869fb5`. The version-based part
is wider than the inference-only change (the judge compares versions, not modes): the h100 train tokens of the four classes are owed too.

## 5. Boltz-2 / Chai-1 / RoseTTAFold3 users of TokenDiTProtenix

`tests/gpu/test_token_dit_variants_len64_sm90.py` (per variant, bf16 and fp32): the cuda route serves L = 128 / 256 / 192 / 320 (`unsupported`
is None, the measurer records `measured`), and the block against float64 is not RED at all four lengths (bf16 GREEN everywhere; fp32 within
1.5x of PyTorch's TF32 error, Chai-1 fp32 has a higher floor, 5.6e-4 .. 7.3e-4, at the controls too). Bit-identity at L % 128: outputs of the
`cuda` backend dumped from this tree and from `af07f4a3c` (before the L % 64 gates): the 12 L = 128 / 256 cases (3 variants x 2 dtypes x 2
lengths) are `torch.equal`; the 12 L = 192 / 320 cases are served only by the new tree (the old one refused them: `unsupported`). The Boltz-2
up-gate transition (the `UP` GEMM variant) is part of the Boltz-2 case. 62 tests passed (both files, one H100 job).

## 6. Dead consumer warpgroup of the SwiGLU GEMM's tail tile (round 4): fp32 +1.6-2.7 %, bf16 none, not kept

`gemm_swiglu_sm90.cu`: at `M % 128 == 64` the last M tile's second consumer warpgroup (rows 64..127) holds only rows past M. With the
skip it waits on each stage's `full` barrier and releases the stage at once (the producer's `empty` count of 2 holds), runs no wgmma and
no epilogue (its TMA store would have been clipped). `M = samples x L`, so the tail exists for an odd sample count at `L % 128 == 64`
(PXDesign N_sample 5: M = 960 / 1600 / 2240). Same-process alternating CUDA-graph A/B on the whole TokenDiTProtenix block (n = 2,
9 alternations x 30 replays, L2 flushed, cold + 2nd dropped, median; both builds loaded as two extensions, `-DSKIP_DEAD=0` = the
reference; outputs of the two builds `torch.equal` in all 16 cases; the GEMM ran at the stated M in every case, checked at capture):

| dtype | L x samples (M) | no skip (us) | skip (us) | speedup |
|---|---|---|---|---|
| bf16 | 192x5 (960) / 320x5 (1600) / 448x5 (2240) | 115.1 / 166.2 / 206.2 | 115.3 / 167.3 / 207.1 | 0.998 / 0.993 / 0.996 |
| bf16 | 192x3 (576) / 320x7 (2240) | 110.2 / 192.9 | 110.9 / 193.3 | 0.994 / 0.998 |
| bf16 controls (M % 128 == 0) | 256x5 / 512x5 / 448x16 | 125.6 / 223.7 / 460.3 | 126.6 / 223.7 / 463.7 | 0.993 / 1.000 / 0.993 |
| fp32 | 192x5 / 320x5 / 448x5 | 203.7 / 289.8 / 356.4 | 198.3 / 284.7 / 350.9 | **1.027 / 1.018 / 1.016** |
| fp32 | 320x7 (2240) | 328.9 | 323.3 | 1.018 |
| fp32 | 192x3 (576) | 145.3 | 145.5 | 0.999 (no GEMM call: the fused fp32 expand needs M >= 768) |
| fp32 controls (M % 128 == 0) | 256x5 / 512x5 / 448x16 | 216.7 / 376.7 / 763.8 | 217.3 / 379.0 / 767.7 | 0.997 / 0.994 / 0.995 |

Spreads (min-max of 7 kept alternations) are 0.2-1 us for bf16 / fp32 tails (the fp32 tail gains of 5-6 us are outside them, and the controls,
where the skip cannot act, move by -0.6 %), so the fp32 gain is real but small: a dead warpgroup frees its tensor-core share only in one of the
7-18 M tiles, and the GEMM is a small part of the block. The bar is >= 1.05x on the whole block at L = 192 / 320 / 448: **not met (best
1.027); reverted**, nothing in the tree (`SKIP_DEAD` does not exist). Patch kept outside the repo: `~/kw-r4tdit/run/swiglu_skip_dead.patch`,
A/B script `~/kw-r4tdit/run/ab_swi.py`, log `~/kw-r4tdit/logs/ab-100520.log`.

## 7. `smooth_lddt_bwd_triton` "no table entry" on h100_sm90 (round 4)

The warning in `tests/gpu/test_smooth_lddt_weight.py::test_weighted_loss_matches_fp64[200-triton]` is
`no table entry for ('float32', 256, ())` and is raised by all three Triton ops (`prep`, `fwd`, `bwd`), not by `bwd` alone: the test's
200 atoms bucket to `atom_key` rung 256 (the token-length rungs 128..768 sit below the atom ladder 1024..8192). `h100_sm90.json` holds
every op at `float32|L=1024/2048/4096/8192` and `bfloat16+float32|L=...` (the lengths `requirements_module.csv` reaches for `SmoothLddtLoss`:
atom_single 1024..8192), so no real run is missing an entry. The pretuner (`kernels/_pretune.py`) tunes exactly the launches of the requirement
cases, and `lengths:` of its config is "a list intersected with the row's": a 256-atom launch cannot be produced by the procedure, so no
entry was added (hand-writing one would be a table the pretuner never made). The warning is the default config's (64 x 64, 4 warps) at a
length no requirement reaches; Triton is not connected on an H100 in a real run. To make it vanish the requirement row would need an atom
length of 256 (a requirements change that owes the judge tokens of all cards: not decided here) or the test would use 1024 atoms.

## 8. PXDesign real-command profile, L = 192 / 320 / 448 (round 4)

`design generate pxdesign -- infer` (PDL1 quick start, binder length 76 / 204 / 332 = N_token 192 / 320 / 448, N_sample 5, 40 steps,
`--dtype bf16`, real weights, H100, `pxdesign: backends: token=cuda, encoder_atom=cuda, decoder_atom=cuda, encoder_pair=cuda,
conditioning=cuda, graph=cuda (...; Triton: none)`), kernel census of the whole command by `tools/design_measure/kprof.py` (torch
profiler, CUDA graph replays included; one run per length, job 100864). **nsys did not work**: `nsys profile --cuda-graph-trace=node`
(`-t cuda`, and again with the `bg3_measure` flags `-t cuda,nvtx --cuda-event-trace=false --sample=none --cpuctxsw=none
--trace-fork-before-exec=true`, jobs 100605 / 100708) wrote a report with no kernel table (`cuda_api_sum` holds only the 8 init calls of the
launcher process: the inference process is not seen). The pageable `Memcpy HtoD` (1529 copies, 76-79 ms at every length) is the command's weight
upload, not the step, and is left out of the shares below; every kernel runs the **TF32 / fp32 token DiT** (`gemm_swiglu_sm90<true,...>`,
`attn_tf32_fwd_kernel`), also under `--dtype bf16`.

Share of the step (kernel time without the HtoD copies; 271 / 394 / 512 ms for 41 sampler calls x 5 samples):

| group (kernel) | L 192 | L 320 | L 448 | status |
|---|---|---|---|---|
| cuBLAS TF32 projection GEMMs (`sm90_xmma_gemm_f32f32_tf32f32` 128x128x32 / 64x128x32) | 26.9 % | 29.5 % | 27.3 % | cuBLAS GEMM, not a fusable group |
| `gemm_swiglu_sm90<true,128>` (expand + SwiGLU) | 10.3 % | 10.5 % | 10.8 % | engine kernel (section 6: skip tried) |
| `attn_tf32_fwd_kernel` | 7.1 % | 7.7 % | 10.2 % | engine kernel |
| exact-fp32 FFMA cuBLAS GEMMs (`sm80_xmma_gemm_f32f32_f32f32_f32`, 7 per sampler call) | 7.9 % | 7.9 % | 7.6 % | not attributed (see below) |
| `pair_bias_tc_k<16,1,128>` | 3.7 % | 4.9 % | 6.1 % | engine kernel |
| `resgate_adaln_rows` + `adaln_in_rows` + `resgate_out_rows` | 3.3 + 3.2 + 1.9 % | 3.6 + 3.4 + 1.9 % | 4.0 + 3.4 + 2.1 % | engine kernels |
| atom `pre90_fwd` / `post90_fwd` / `h_attn_fwd_tf32` | 3.6 / 3.8 / 3.0 % | 4.0 / 4.9 / 2.4 % | 3.3 / 3.9 / 3.0 % | engine kernels |
| `token_pack_vector_kernel<768,384>` (17.3 us, 624 launches, length independent) | 4.1 % | 2.7 % | 2.1 % | engine kernel |
| ATen `vectorized_layer_norm_kernel` (8 per sampler call: LN of the atom pair `[71, 32, 128, 16]`, 16 channels, 16 / 32 / 53 us) | 2.0 % | 2.8 % | 3.7 % | ATen, no engine kernel |
| rest of ATen (cat, copy, fill, elementwise, index, scatter) | 7.3 % | 7.1 % | 6.8 % | ATen glue, 1-15 small ops, each < 1.2 % |

Decision per item. No non-GEMM group that is not already an engine kernel reaches 3 % at L = 192 and only the ATen layer norm reaches 3 %
(3.7 %) at L = 448. A kernel must give >= 1.05x of the step; removing the whole LN would give 1.038x at L = 448 (1.020x / 1.029x at 192 / 320),
and a real kernel (a 16-channel row LN is bound by launch + 4.65 M-element traffic, about 12 us of the 53) keeps about 75 % of that: **below the
bar at every length, no kernel written**. The same bound closes every other glue group (largest single: the `token_pack_vector` 4.1 % at 192
and the ATen rest, which is 15 unrelated ops). The groups above 5 % are tensor-core GEMMs / attention cores that are already engine or
cuBLAS kernels. Open and not closed here: the seven exact-fp32 FFMA GEMMs per sampler call (7.6-7.9 % of the step at every length):
in a CUDA graph the profiler cannot name their ops (the eager list of job 100939 holds only the warm-up / capture ops), so which module
issues them (`torch.set_float32_matmul_precision("highest")` segments of `models/execution.py`) was not determined; it needs a graph-off
op-level profile (`--no-graph` did not remove the capture in the profiled command) and a decision on precision (TF32 would change the
numerics of a path that is exact fp32 now).
Raw logs: `~/kw-r4tdit/logs/px2-100864.log`, `~/kw-r4tdit/logs/px3-100939.log`; scripts `~/kw-r4tdit/run/px2.sbatch`, `kprof_ops.py`.

## 9. The seven exact-fp32 FFMA GEMMs of the PXDesign step: attributed, and 1.14-1.17x from computing them once (round 5, `r5pxd`)

**Where they come from** (section 8's open item). Graph-off, op-level profile of the real command (`design generate pxdesign -- infer`, PDL1 quick start,
L = 192, N_sample 5 (10 rows: `PAD_WIDTH`), 40 steps, `--dtype bf16`, real weights, H100; FoldJet `tools/design_measure/px_fp32_gemm_ops.py`: the step
graph is switched off with `_GraphedStep._usable`, every `nn.Module.forward` is wrapped in a `record_function` named by the module-class stack through a global
forward hook, the chrome trace is read back and each `sm80_xmma_gemm_f32f32_f32f32_f32*` kernel is followed from its launch (`External id`) to the aten op, its
input shapes and the enclosing modules; job 101550, log `~/kw-r5pxd/logs/ops-101550.log`). They are **upstream's torch `aten::mm` calls of the
noise-dependent single conditioning**, under `torch.set_float32_matmul_precision("highest")` (the engine's TF32 kernels serve the token blocks, nothing sends
these to the engine):

| per step | op / shape | module | kernels | time per step (L 192) |
|---|---|---|---|---|
| 4 | `mm [1920,384] x [384,768]` | `DiffusionConditioning > Transition > Linear` (`transition_s1`, `transition_s2`: expand a and b) | FFMA 128x32x8 | 4 x 37.5 us |
| 2 | `mm [1920,768] x [768,384]` | `DiffusionConditioning > Transition > Linear` (squeeze) | FFMA | 2 x 46 us |
| 1 | `mm [1920,384] x [384,768]` | `DiffusionModule > Linear` (`linear_no_bias_s`, the token embedding of the conditioned single) | FFMA | 37.8 us |

= 7 GEMMs, 11.2 of the 236 ms of kernel time of the 40 steps (4.7 %) at L = 192; each runs at about 62 TFLOP/s, the H100's FFMA peak, so there is no
same-precision GEMM left to win. The rest of the 7.6-7.9 % group is about 20 small atom-encoder / decoder linears (`[12340,128] x [128,768]` 3.1 ms, K = 1 / 3 / 16
pair MLPs 3.0 ms, ...), each below 1.5 %. 1920 = 10 rows x 192 tokens: the 10 rows are the 5 samples plus the stand-in rows of `PAD_WIDTH`.

**What is redundant.** The sampler builds `t_hat` as one scalar expanded over the sample axis (`t_hat.reshape(1).expand(*batch, width)`), so the noise
embedding, and with it the whole conditioned single (the two transitions, `linear_no_bias_s(layernorm_s(.))`), is the same for all 10 rows: it was computed 10x.
FoldJet `design/pxdesign/core.py` now computes it on ONE row (`t_hat_noise_level[..., :1]`, only inside the sampler's denoiser call:
`_same_noise_level()`; off with `FOLDJET_PX_ONE_NOISE=0`); the consumers broadcast it (`a_token + linear(...)` broadcasts, `_engine_forward`
`s.expand(...)`). Same precision (exact fp32, the same torch ops, the same weights), only 1/10 of the rows.

**A/B** (the real command, first sampler CUDA-graph capture; `tools/design_measure/px_cond_ab.py` captures the SAME step four times, `ten` = shipped, `one` = one
noise row, `ten_tf32` / `one_tf32` = torch matmul precision "high" while capturing, then replays the four graphs alternating in the process: 9 alternations x
20 replays, 256 MiB L2 flush before every block, cold + 2nd dropped, median of 7 and min-max; job 101559 for L 192/320/448, job 101565 repeat with the noise
floor below; logs `~/kw-r5pxd/logs/ab-*.log`):

| L (tokens) | ten (us / step) | one (us) | one/ten | ten_tf32 (us) | ten_tf32/ten | one_tf32/one |
|---|---|---|---|---|---|---|
| 192 | 6722.7 (6683.6-6731.5) | 5918.1 (5862.7-5923.9) | **1.136** | 6449.8 | 1.042 | 1.014 |
| 320 | 9749.6 (9744.8-9751.6) | 8383.5 (8378.7-8387.6) | **1.163** | 9340.7 | 1.044 | 1.013 |
| 448 | 12441.8 (12436.8-12444.3) | 10609.7 (10606.6-10612.3) | **1.173** | 11969.2 | 1.040 | 1.011 |

Repeat at 192 / 448: 1.138 / 1.171. The gain is larger than the 7 GEMMs (4.7 %) because the transitions' LayerNorm, SwiGLU, residual and the token-embedding
LN also ran on 10 rows.

**TF32 would not pay, so it is not applied** (the optimisation order: same precision first; precision is the user's decision, nothing lowered): putting every
torch GEMM of the step on TF32 gives 1.040-1.044x on the shipped path and only **1.011-1.014x on top of the one-row path**, below the 1.05x bar, and costs
accuracy: the conditioned single against an fp64 evaluation of upstream's own modules on this step's inputs (relative rms / relative max):

| L | exact fp32, 10 rows | exact fp32, one row | TF32, 10 rows | TF32, one row |
|---|---|---|---|---|
| 192 | 2.9e-7 / 5.7e-7 | 1.7e-7 / 2.7e-7 | 2.9e-4 / 4.9e-4 | 2.4e-4 / 4.3e-4 |
| 320 | 2.0e-7 / 3.5e-7 | 1.7e-7 / 3.0e-7 | 2.9e-4 / 5.6e-4 | 2.4e-4 / 4.2e-4 |
| 448 | 2.7e-7 / 5.8e-7 | 1.9e-7 / 3.5e-7 | 3.0e-4 / 5.6e-4 | 2.5e-4 / 4.2e-4 |

(one row is as accurate as ten, 1.7-1.9e-7 vs 2.0-2.9e-7). Step output (denoised coordinates, rms of the coordinates 8.4 / 9.6 / 10.1 A), difference to the
shipped step: one row 4.7e-3 / 5.6e-3 (7.9e-3 at 448 in the repeat) rms, TF32 1.1e-2 - 2.5e-2 rms; the noise floor of the step, the shipped graph replayed on an
x_noisy moved by 6e-8 relative (1 ulp), is 4.9e-3 (192) / 6.8e-3 (448) rms: the one-row path sits at the floor, TF32 is 2-4x above it. (The TF32 cuBLAS projection
GEMMs of the token blocks make any 1-ulp change show up at that level.)

**Whole command**: the 5 designs of two runs of the SAME setting differ from each other by 0.05-0.14 A rms per sample (L 192; up to 4 A rms for one sample at
L 448: the 40-step sampler is chaotic over the TF32 token path), and one-row vs shipped differ by 0.04-0.13 A: the same size. Steady window (`window.py`,
N_sample 50, 2 runs each): 100.0 % for both settings at L 192 and 448 (windows 1.0-2.4 s; job 101577; the 5-sample run-to-run job 101566).

## 10. PXDesign step: nothing left to share on the conditioning side; what a replay still re-ran is hoisted (1.34-1.37x, round 6, `r6pxd`)

**Question** (section 9's open hypothesis): the token DiT's conditioning-side projections (AdaLN / gate GEMMs, 27-30 % of the step) read `cond`, which is the
same on every sample row -- run them on one row and broadcast. **Answer: they already are.** The engine's blocks take a conditioning with a stride-0 sample axis
as ONE table (`token_inference`: `shared = cond.shape[0] == 1 or cond.stride(0) == 0`, `P = L` rows), and FoldJet's `_engine_forward` hands them the broadcast
single (after the one-noise-row change of section 9, the single is one row). Graph-off op-level profile of the real command (job 101602, L 192, N_sample 5 = 10
rows, `tools/design_measure/px_fp32_gemm_ops.py` with `GEMM_PAT=""`): the cond-derived GEMMs are `aten::addmm [3072] [192,384] x [384,3072]` 5.76 ms of 204.9 ms
kernel time over 40 steps (2.8 %, 192 rows = one row), the cond LayerNorm rows `cond_rows_kernel` 0.75 %, `cond90_split` 1.1 %, the conditioning transitions
(`mm [192,384]x[384,768]` ...) 1.6 % -- all on one row. Everything else in the token blocks (qkvg / out / squeeze GEMMs 9.1 / 4.5 / 7.1 %, SwiGLU 13.8 %, attention
9.5 %, the row kernels) reads the per-sample activation `a`, so it cannot be shared. The "27-30 %" were the cuBLAS TF32 GEMMs of the per-sample activations, not
cond-side. No engine change was needed (no `cond_rows=1` option: the stride-0 form exists); no kernel, no prebuild change.

**What was found instead**: a replay-level kernel profile (`tools/design_measure/px_replay_kernels.py`: torch profiler around 5 replays of the captured step, job
101609) shows the graph re-running, every replay, work that does not depend on the step:

| per replay (L 192) | kernels | us | share |
|---|---|---|---|
| token weight pack `token_pack_vector` x16 | 16 | 292 | 5.1 % |
| token pair bias `pair_bias_tc_k` x16 (L 448: 802 us, 7.7 %) | 16 | 258 | 4.5 % |
| atom packs / `h_pair_bias` / atom pair LayerNorm / key-order int ops / fills / memcpys | ~100 | ~500 | ~9 % |
| the atom encoder's `c_l` / `p_lm` (trunk single / pair LN, projections, 3-layer pair MLP, `index`, `mul`, `clamp_min`, copies) | ~17 launches | ~330 (eager: 0.3 ms/step) | ~6 % |

1. **The capture ran without the engine's `static_weights()` / `static_inputs()`** (`_GraphedStep._capture` called `capture_graph` bare), so by the engine's capture
   scoping (`kernels/_capture.py`: an entry made in a capture is recorded and re-run at every replay) every replay repacked all 16 + 8 blocks' weights and rebuilt the
   trunk pair's bias. The weights and the trunk pair are fixed for the life of a step graph (a new sampler call re-captures), and a tensor made inside the step
   (the conditioning) is never served from an eager entry (the engine keys it on the storage and drops entries whose input is gone). FoldJet now captures under
   `static_weights()` + `static_inputs()` (FoldJet `core._GraphedStep._capture`, `FOLDJET_PX_STATIC=0` off).
2. **The atom encoder's `c_l` and `p_lm` do not depend on the noisy coordinates or the noise level** (Algorithm 5: reference features + trunk single + trunk pair),
   yet upstream's encoder rebuilt them at every step -- and because `p_lm` was a new tensor every step, the atom blocks' pair LayerNorm / bias and conditioning tables could not be
   hoisted either. FoldJet's `_one_sample_encoder` now keeps them from the first step of a call (upstream's own encoder builds them there) and runs the rest of the encoder on
   them (`FOLDJET_PX_ENCODER_ONCE=0` off). With the kept tensors persistent, point 1's hoists apply to the atom blocks too.

**A/B** (real command, first sampler graph capture, three graphs of the SAME step captured and replayed alternating in the process: `tools/design_measure/px_hoist_ab.py`,
11 alternations x 20 replays, 256 MiB L2 flush before every block, cold + 2nd dropped, median of 9 and min-max; merged `design` code, job 101724; before it job 101630/101645 gave
the same):

| L (tokens) | off (us / step) | hoist (static_*) | hoist/off | + encoder once (us) | enc/off | enc/hoist |
|---|---|---|---|---|---|---|
| 192 | 5908.7 (5900.1-5910.9) | 4961.2 (4955.7-4967.7) | **1.191** | 4302.1 (4295.4-4306.2) | **1.373** | 1.153 |
| 320 | 8370.1 (8366.2-8386.7) | 7196.3 (7186.3-7207.7) | **1.163** | 6232.9 (6229.8-6249.2) | **1.343** | 1.155 |
| 448 | 10410.7 (10397.5-10603.2) | 8980.5 (8970.3-9135.9) | **1.159** | 7804.5 (7792.4-7907.7) | **1.334** | 1.151 |

(kernels per replay 554 -> 466 -> 327; kernel time 5725 -> 4827 -> 4174 us at L 192, 10416 -> 9000 -> 7781 at 448.)

**Accuracy**: the hoists change no arithmetic (same kernels on the same values; `c_l` / `p_lm` bit-equal to the whole encoder, `tests/design/test_pxdesign.py`
`test_the_encoders_trunk_terms_are_built_once_a_call`). The step output differs between variants by the step's own run-to-run floor (the same graph replayed twice on the same
inputs differs by 1.8e-2 - 1.2e-1 A max, 2.3e-2 - 4.9e-2 typically: atomics in the aggregation / `scatter_add_` and split-K, amplified by the TF32 token path), checked at four
noise levels (t scale 1.0 / 0.7 / 1.9 / 0.31, a stale hoisted cond table would show at the lowest one) and 4 inputs: every off-vs-hoist and off-vs-enc difference sits inside that floor,
and each variant is 3-11e-4 relative rms from the eager step, as the shipped graph was. fp64 reference: the conditioning single of section 9 is untouched (1.7-1.9e-7).

**Whole command, steady window** (`window.py`, N_sample 50, flags 0 = all hoists off / 1 = on, 2 runs each, job 101713): `wsteady` 100.0 % for 7 of 8 runs, 99.3 % for one off run
(windows 0.8-2.4 s); command wall 7.0 / 6.6 s (off) vs 6.1 / 6.2 s (on) at L 192, 7.8 / 8.2 vs 7.2 / 7.1 s at L 448. Designs (N_sample 5, job 101717): new vs old differ by 0.06-1.4 A
rms per sample at L 192 and 0.06-1.5 A (one sample 1.5 A) at L 448, the same size as two runs of the SAME setting (0.05-4.8 A: the 40-step sampler is chaotic over the TF32 token path, as in section 9).

**Remaining groups** (replay, job 101633, after both changes; 4290 us at L 192 / 7895 us at L 448): per-sample engine kernels (token GEMMs 18.9 / 10.8 / 3.1 %, SwiGLU 16.5 %, attention 11.1 %, atom blocks
`pre90_split` / `post90_fwd` / `h_attn` 16 %, row kernels ~8 %), none cond-shareable. Below the 3 % bar: the atom pair ATen LayerNorm 0.9 % (L 192) / 0.8 % (448) -- no kernel; `token_pack_vector`
0 (hoisted); `direct_copy_kernel` 16 launches 1.9 % / 1.7 %; the cond-side `[192,384]x[384,3072]` GEMMs ~3 % at L 192 (a side stream could hide them: they do not read the activation; <= 3 %
of the step, not done); the exact-fp32 FFMA GEMM of the encoder `linear_no_bias_q` 1.9 %.

**Open / candidates**: the 5 stand-in rows of `PAD_WIDTH` = 10 at N_sample = 5 are computed by every per-sample kernel (half of the step at N = 5; kept for the "a sample's bits do not depend on N" rule);
other samplers whose rows share conditioning: see FoldJet report (AlphaProtein-novo `apnovo` sampler, RFD4 flow).
