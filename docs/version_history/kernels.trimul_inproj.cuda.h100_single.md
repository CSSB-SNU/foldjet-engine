# Version history: `foldjet_engine.kernels.trimul_inproj.cuda.h100_single` (with `h100_single_output`, `h100_single_b7`)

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
