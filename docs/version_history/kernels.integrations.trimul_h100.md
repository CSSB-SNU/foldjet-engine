# kernels/integrations/trimul_h100.py

Dates of the measurements quoted in the code comments (moved out of the code).

## module

- (2026-10-13): ``_LEGACY_TRAINING_WIDTHS`` / ``_LEGACY_BIDIR_INFERENCE_CELLS``: preserved native path vs the B200-style port on H100
  (bf16, FP32 masters, B1).
- (2026-10-13): ``_native_buckets_enabled``: D64 / D128 native buckets 1.2-2.4x over the Triton fallback.
- (2026-10-19): the chunking working-set coefficients (peaks of one batched call, H100 80GB).
- (2026-10-19): ``PER_SAMPLE_LEGACY_TRAINING``: CUDA graph, B 4 / 16 / 48, H100 80GB (docs/gpus/h100/trimul "Batched samples").
- (2026-10-30): the any-L ROWPAD form for one-sample D256 / D384 inference: 0.81-0.84x Anthropic's time at L200-1500 where the packaged
  K1 / K3 ran 0.99-1.01x (record trimul_h100_vs_anthropic_15pct_20261030.md).
- (2026-10-31): ``ROWPAD_FROM`` measurements (record trimul_h100_vs_anthropic_15pct_20261030.md); D256 record
  trimul_h100_d256_20261031.md.

## inference-only widths 448 / 320 (Mol-1)

- (2026-12-14): `_b200style_serves(inference=True)` takes pair = hidden = 448 / 320 in one direction (`_INFER_WIDTHS`); training refuses them.

## 64-token buckets (len64)

- (2026-12-15): ``LENGTH_GRANULE`` = 64: inference on the port (D256-D512, D320 / D448 included) and on the D64 / D128 native K1 / K3
  takes every L % 64 == 0 (one direction and both). Training takes multiples of ``TRAINING_GRANULE`` (128); 128 is also the pad length of
  ``_padded_inference`` (B samples at an L the kernels do not take). No change at L % 128 == 0 (same dispatch, same kernels, same keys). The token-flat
  K1 / K3 kernels already tile 64-token plane chunks of one pair row (L^2 % 128 == 0 whole 128-token tiles); one-sample inference at
  L % 128 == 64 runs them (``ROWPAD_ODD64`` / env ``FJ_TM_ROWPAD64=1``: the any-L row form instead, A/B), D512 and the bidirectional wide widths
  included (previously: unsupported / padded to the next 128).
## unpadded row-padded training (ROWPAD_UNPADDED)

- (2026-12-23, r5trimul): `update_rowpadded` runs the row-padded D256 training form on the unpadded pair (no pad / cut copies; masked-tail
  kernels in `h100_b200style_unpad`): ef2inv captured gradient step (L 215 complex, one CUDA graph, same process, alternating) 184.25 -> 164.85 ms
  median (9 reps, cold + 2nd dropped; per-rep paired speedup median 1.118x, min 1.092x); outputs / dx / parameter gradients bit-identical to the copies.

## D128_GRANULE_64 / D64_GRANULE_64 (`training_granule`)

- (2026-12-23, k2trimul): the one-direction native D128 / D64 training kernels take every multiple of 64 (`h100_single.Plan` gate `n % 64`;
  the 2026-12-14 refusal was that gate): module fwd+bwd, one CUDA graph, alternating arms, 7 warm reps: D128 L192 / 320 / 448 / 576
  405 -> 225 / 855 -> 493 / 1471 -> 879 / 2283 -> 1398 us; D64 169 -> 95 / 335 -> 186 / 590 -> 321 / 915 -> 513 us. Mosaic captured step at design
  bucket 64 (L 192), same process: 212.3 -> 180.5 ms (1.176x); steady util 99.99 / 100.0 %. Outputs / dx bit-identical to the 128-grid
  padding, parameter gradients equal up to fp32 accumulation order (`tests/gpu/test_trimul_granule64.py`).

- (2026-12-23, h3cf): `update_rowpadded_d128` runs COPY-FREE by default inside the `ROWPAD_D128` flag (`ROWPAD_D128_UNPAD`, env `FJE_TRIMUL_ROWPAD_D128_UNPAD=0` = g3pad's padded plane): `h100_single.single_trimul_unpad` reads / writes the unpadded pair, so the pad and cut copies are gone; the plane's pair mask [R, Lp] and ones dropout scale are shared per (L, Lp, R) for an unmasked call (not cached under graph capture). Without the copies the plane also serves R == Lp (`ROWPAD_D128_UNPAD_MAX_FILL = 1.0`; the padded plane keeps 0.9). Details in `kernels.trimul_inproj.cuda.h100_single.md`.

- (2026-12-23, e3tm): ``update_rowpadded`` shares one token mask per (L, Lp) for an unmasked call (``FROZEN_FORMS_KEEP``) and runs R = L rounded up to a multiple of 8 pair rows.

- (2026-12-23, g3pad): `rowpad_d128_serves` / `update_rowpadded_d128` / flag `ROWPAD_D128` (env `FJE_TRIMUL_ROWPAD_D128=1`, default off) /
  `ROWPAD_D128_ROWS = 8` / `ROWPAD_D128_MAX_FILL = 0.9`: the one-direction D128 training block at a length L off the 64 grid runs as the plane
  `[1, R, Lp, 128]` through `update_padded` (dropout 0 only) instead of the Lp x Lp square. Details and measurements in
  `kernels.trimul_inproj.cuda.h100_single.md`.
## SHARED_KEEP (`FJ_TM_SHARED_KEEP`)

- (2026-12-23, g1ef2): the padded token mask of ``update_rowpadded`` for a (1, L) bool mask is built once per capture and (L, Lp) through ``shared_form`` instead of once per TriMul module (96 modules per ef2inv step); about 6 tiny kernels per module fewer. Outputs bit-identical; ef2inv step (same process, alternating) see `kernels.transition.cuda.fused_wide_sm90a.md` for the combined number.
## `_d128_forms` shared per capture (masked calls)

- (2026-12-24, n3bd1): a MASKED call of the row-padded D128 form (the design step hands one `[1, L]` mask to its N blocks) built the plane mask `[R, Lp]`
  (zeros, slice copy, bool outer product, bf16 cast) and the dropout ones `[Lp, 128]` in every TriMul call: 5-6 tiny kernels x 136 calls per BoltzDesign1 step.
  It now goes through `kernels._capture.shared_form` (built once per capture per mask, like `update_rowpadded`'s keep). Forms and outputs bit-identical
  (`tests/gpu/test_trimul_rowpad_d128.py::test_masked_plane_forms_are_shared_inside_a_capture_and_equal_the_per_call_forms`).
  BoltzDesign1 (binder 100, pdl1, real 229 tokens, extent 240, FINE + ROWPAD_D128), captured step, process-alternating 5 reps: 1.026x SLOWER than
  the bucket-64 step (A 126.14 / C 129.45 ms) -> 0.997x (A 124.98 / C 125.42 median; A 123.4-124.98, C 123.8-125.4): the 4-6 ms of per-call elementwise
  kernels are gone. No kernel source change (no prebuild change); the route / flag defaults are unchanged.

## AF2_ROWPAD (`FJE_TRIMUL_ROWPAD_AF2`)

- (2026-12-24, q1af2): AlphaFold 2's biased training call (`af2_update_padded`) at a length that is not a multiple of 64 (a caller's tight extent: the AF2 design connector's 16-row extent) runs on the copy-free
  row-padded plane (`af2_update_rowpadded` -> `h100_single.single_trimul_af2_unpad`: R x Lp tokens, R = L rounded to 8 rows, Lp = next 64; the biased K1 / save-K3 / B1 / B7 `_unpad` members, no pad / cut copy)
  instead of the Lp x Lp square padding. Same kernels, same tokens, rows past L skipped: outputs, dx and all 16 parameter gradients are bit-identical to the square padding (pytest `test_rowpadded_plane_*`,
  with live row dropout, `residual=False` and the frozen-weights `_nowg` backward); accuracy vs float64 as the padded route (y 3.0e-3, worst gradient 6.9e-3 relative rms, bf16). One sample, bf16, d128, any L > 16 with
  R <= Lp. Default ON, switch `FJE_TRIMUL_ROWPAD_AF2=0` (read at call time); no `.cu` touched, no prebuild key changes, no `backend_versions` bump (the judged AF2 TriMul cases are at multiples of the granule and do not reach it).
  Module fwd+bwd (CUDA graph, 5 rounds): L176 1.27x, L200 1.31x, L208 1.31x, L224 1.29x, L240 1.26x (both directions, design and train weight modes).

## BoltzDesign1 at extent 240 (z2bd1, 2026-12-24)

- (2026-12-24, z2bd1): BoltzDesign1 (binder 100, pdl1, real 229 tokens, extent 240 = FINE + ROWPAD_D128) against the bucket-64 step (extent 256), captured step. Two engine changes since n3bd1:
  the MSA stack pads its MSA once (`modules.msa.md`: `stack_tile_shape` / `run_msa_stack`) and the granule-16 attention's LSE / delta padding rows come from chunks filled once per capture
  (`FJE_TRIATTN_NOFILL`, `kernels.triangle_attention.cuda.h100_up64.md`). Process-alternating (A / C / C+NOFILL, 6 reps each, the step's median of 152 replays; the A arm moves between 123.2 and 124.7 ms from process to process):
  A 124.69-124.74 (123.16 once), C (FINE + ROWPAD_D128 + MSA stack padded once) 122.33-122.35, C + NOFILL 121.67-121.70 ms. Same-process alternating (`tools/design_measure/mosaic_extent_ab.py`, `AB_MODEL=boltzdesign1`, 7 reps, first two dropped):
  old (64 bucket) 122.859 ms (spread 122.836-122.943) vs new 120.679 ms (120.661-120.706) = **1.018x**, short of 1.05x. Where the rest is: Transition (10 ms of kernels at extent 256) gains 0 at 240 (another agent's, 64-row tile);
  the D128 row-plane kernels B1 / K3 / K1 (9.7 / 4.4 / 4.8 ms) gain 0.7 / 0.3 / 2.3 % where 6.25 % of rows is cut: their grids are persistent over 128-token tiles, 2 x 240 = 480 tiles against 2 x 256 = 512 on 132 SMs is 4 waves either way
  (3.64 vs 3.88 waves), so a row cut between 199 and 264 rows does not shorten them (needs a finer tile split, a new kernel variant, not done). Other lengths (binder 68 / 132 / 196 = 197 / 261 / 325 tokens, extents 208 / 272 / 336
  against 256 / 320 / 384): 1.17x / 1.165x / 1.18x (process-alternating, one rep each; 197 also same-process: 1.167x).

## Flat tight-extent D128 TriMul

- (2026-12-24, e-b1bd): `update_flat_d128` (inside `rowpad_d128_scope`; `FJE_TRIMUL_FLAT_D128=0` off): a one-direction D128 training call at L % 16 == 0, L >= 128, L % 64 != 0 runs on the pair's own L x L tokens (no plane, no key padding); `_d128_forms(ds_extra=64)`.
  BoltzDesign1 229 tokens (extent 240) against the 64 bucket: 122.895 -> 118.702 ms = 1.035x (plane form 1.018-1.023x); 197 (extent 208) 1.203x; 261 (extent 272) 1.19x. Test `tests/gpu/test_trimul_flat_d128.py`. See `docs/h100/trimul.md`.
