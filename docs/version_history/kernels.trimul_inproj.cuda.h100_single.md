# Version history: `foldjet_engine.kernels.trimul_inproj.cuda.h100_single` (with `h100_single_output`, `h100_single_b7`)

- (2026-12-23, h3cf): COPY-FREE row-padded plane. `Plan(plane=(R, Lp))` takes the UNPADDED pair x / cotangent dy `[1, L, L, 128]` and makes y / dx unpadded: K1 (`h100_native.Front(plane=)`) and save-K3 (`h100_single_output.Output(plane=)`) only get pair / output tensor maps over the real extents (dims `[128, L, L]`; TMA zero-fills the padded tokens and rows on load and drops their stores; no cubin change); B1 (`single_output/kernel_unpad.cu`, `kernel_nowg_unpad.cu`) loads dy and B7 (`single_b7/joint_unpad.cu`, `joint_nowg_unpad.cu`, new `Params.lp`) loads x / dy and stores dx through 3-D maps (box = 64 tokens of one row, coordinates (token mod Lp, token div Lp)). NEW files (copies with three loads / one store changed): the existing cubins are byte-identical. Entry `single_trimul_unpad` / `_TrainingUnpad` (opaque ops `trimul_h100_single_stream_train_{fwd,bwd,bwd_frozen}_unpad`; the plane is the shape of the pair mask `[R, Lp]`). Reached only through `trimul_h100.update_rowpadded_d128` (flag `ROWPAD_D128`, default OFF; `ROWPAD_D128_UNPAD` / env `FJE_TRIMUL_ROWPAD_D128_UNPAD=0` selects g3pad's padded-plane form). y, dx and every parameter gradient are BIT-EQUAL to the padded-plane form (`tests/gpu/test_trimul_rowpad_d128.py`, all cases, full and frozen, with and without a partial mask); accuracy vs float64 equal to the square padding. Module fwd+bwd, same-process CUDA graph, alternating arms, 7 warm reps: copy-free / square 0.67-0.75, copy-free / padded plane 0.74-0.83 (frozen L133 170 us vs 243 / 211, L325 578 vs 834 / 780). No `backend_versions` bump: the flag is off for every judged case and no existing cubin changed.
- (2026-12-23, g3pad): ROW-PADDED plane `[1, R, Lp, 128]` (R = L rounded up to 8 rows, Lp the next multiple of 64): `Plan` takes `x.shape[1] != x.shape[2]` (one sample, no AF2 bias): K1 / save-K3 take `rows = R` (their `rows` parameter, already carried for batched samples), B1 / B7 are token-flat over `R Lp` tokens, the dropout scale has Lp rows, the plane contractions run on the real R x R block through `_h100_bmm_rect` (key strip zeroed). Square calls are untouched (same arguments). Reached only through `trimul_h100.update_rowpadded_d128` (flag `ROWPAD_D128` / `FJE_TRIMUL_ROWPAD_D128=1`, default OFF; used when R <= 0.9 Lp). No `.cu` changed, no `backend_versions` bump: the flag is off for every judged case. Accuracy `tests/gpu/test_trimul_rowpad_d128.py` (y, dx, every parameter gradient and the frozen form against float64, vs the square padding: equal rms / max). Module device time vs the square padding, eager profile: L133 0.87-0.90, L157 0.91-0.92, L197 ~0.90, L261 0.90-0.91, L325 0.94 (the two pad / cut copies of the plane cost ~50 us of it; a copy-free form needs B1 / B7 variants that read the unpadded pair).
- (2026-12-23, o5frozen): frozen-weights backward of the single-direction D128 TriMul. A call in which no parameter requires grad
  (`ctx.needs_input_grad[2:12]` false: a design run descends the pair only) runs `backward_frozen`: B1 (`single_output/kernel_nowg.cu`,
  members `single_b1_nowg` / `single_b1_c1_nowg`) and B7 (`single_b7/joint_nowg.cu`, `b7_joint_nowg` / `_c1_nowg` / `_c1u_nowg`) -- NEW files, copies
  of `kernel.cu` / `joint.cu` with every weight-side result removed (no dW_og / dW_o accumulation, no dW of the front, no LayerNorm-affine or bias
  partials, no reduction kernel, no 14 MB partial memset). The derivative planes dG / dT, the ring, the consumers and dx are the same instructions,
  so dx is bit-equal to the full backward's (`tests/gpu/test_trimul_h100_frozen_weights.py`: outgoing / incoming, bf16 / fp32-master parameters,
  L 128 / 192 / 256). Switch: `FJE_TRIMUL_FROZEN_BWD=0` / `h100_single.FROZEN_BWD`. Mosaic captured step (bucket 192, 175 tokens): b7_joint 9.30 ->
  8.67 ms, single_b1 7.15 -> 6.24 ms, single_reduce 0.70 ms and mw_aux_zero_bytes 0.71 ms gone; step 94.5 -> 91.1 ms (1.037x on top of the
  Transition change, 1.067x together). The AlphaFold 2 (biased `_c1`) members are built and tested but OFF by default
  (`FJE_TRIMUL_FROZEN_AF2=1` / `h100_single.FROZEN_AF2`): the BindCraft2 captured step (L 215, 100 binder residues) gains only 1.017x (220.9 -> 217.2 ms),
  below the 1.05x a change must give. No judged case runs this path, so no `backend_versions` bump.

## Frozen weights: wide Transition and B200-style TriMul (o5frozen)

- `kernels/transition/cuda/fused_wide_sm90a.py`: with no parameter requiring grad (D != 64), the backward skips the `dws` / `dwab` split-K GEMMs and the casts and returns `dx` only. `dx` is bitwise equal to the full backward. Switch: `FJE_TRANSITION_FROZEN_BWD=0`.
- `kernels/trimul_inproj/cuda/h100_b200style.py` (D256, ESMFold2): the `dwp` / `dw` GEMMs and xn emission are skipped when frozen. Switch: `FJE_TRIMUL_FROZEN_BWD=0`.
- ef2inv (ESMFold2-fast, 5o45 chain A, BL 60), same-process alternating CUDA graph, 6 warm reps: off 137.0 ms (spread 0.3), frozen 119.7 ms (spread 0.2) = 1.144x.
- No `backend_versions` bump: the judged train cases make every parameter require grad, so the frozen path is never judged.

- (2026-12-24, r1bd1): the row-padded plane's key strip is no longer zero-filled in a design (frozen) run. `Plan._rect_contract` (tri) and `_rect_contract_bwd` (dl, dr) ran a strided `zero_()`
  of `[128, R, Lp - R]` per call (3 per block, 408 fill kernels per BoltzDesign1 step). With no parameter requiring grad (`FROZEN_BWD`, `forward_unpad(..., nofill=True)` /
  `backward_frozen_unpad`) every kernel reads the strip per element and drops it on store (no weight gradient reduces over it), so it stays unwritten. Not taken when any parameter needs a gradient.
  Outputs / dx bit-identical (`tests/gpu/test_trimul_rowpad_d128.py`, the copy-free vs padded-plane equality at frozen=True). BoltzDesign1 229 tokens: elementwise kernels 574 -> 166 calls, 0.74 ms of the
  123.6 ms kernel time. No `backend_versions` bump (bit-identical; no judged token changes).
## AF2 on the row-padded plane

- (2026-12-24, q1af2): `Plan` no longer refuses a bias with `plane` (the `_unpad` K1 / save-K3 / B1 / B7 members already had the biased instantiations); new `forward_af2_unpad`, `backward_af2_unpad`,
  `backward_frozen_af2_unpad`, `_TrainingAF2Unpad`, `single_trimul_af2_unpad` (the unpadded pair [1, L, L, 128], plane = the pair mask [R, Lp], dropout scale [Lp, 128]). Used by
  `trimul_h100.af2_update_rowpadded` (see `kernels.integrations.trimul_h100.md`, AF2_ROWPAD). Python only: no `.cu` change.

## Flat tight-extent form

- (2026-12-24, e-b1bd): `Plan` takes `n % 16` (instead of `n % 64`) for a plane-free call, `flat_d128_on()` (`FJE_TRIMUL_FLAT_D128`, default on, read at trace time): the pair of L % 16 == 0 rows runs on its own L x L tokens
  (B1 / B7 tiles may straddle a pair row; used by `trimul_h100.update_flat_d128`). Python only: no `.cu` change, no new extension, no `backend_versions` bump; calls at a multiple of 64 and the unpadded plane form are unchanged.
