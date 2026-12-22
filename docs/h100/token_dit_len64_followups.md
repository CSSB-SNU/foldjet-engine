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
