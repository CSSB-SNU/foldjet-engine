# Version history: `foldjet_engine.kernels.transition.cuda.af2_sm90a`

Each entry: `- **N** (date): text`. `_REVISION` names the built extension, so a bump rebuilds it.

## `_REVISION`

- **v1** (2026-12-14, 2nd entry -- the name is unchanged; the extension is keyed on its source content, so the edit below rebuilds
  it): `db_1 = colsum(dpre)` folded into the `A_GATE` epilogue (`af2_gemm_kernel<BN, MODE, BT, COLSUM>`): the tile's column sums are
  reduced over the eight lanes of a column by a `__shfl_xor` butterfly, over the four warps through a `[4][NW]` shared scratch, and
  accumulated into the warpgroup's own row of a `[2 * grid][HID]` fp32 buffer the CTA zeroes at entry -- fixed order throughout, no
  atomic, no memset launch; `colsum_reduce_kernel` closes it on the parameter-gradient stream (`bias_grad_reduce`). `dpre` is no
  longer read a third time. `colsum_kernel`, left to `db_2 = colsum(dy)`, now reads 8 columns (16 bytes) a thread on four CTAs per SM.
  L 215 / d 128 n 4: `colsum` 167.5 -> 8.7 us, the gate 46.3 -> 53.6 us, the step 0.373 -> 0.245 ms.
- **v1** (2026-12-14): new build. The sm_90a AlphaFold 2 pair transition (`modules.TransitionAF2`): `af2_90.cuh`'s
  `af2_gemm_kernel<BN, MODE, BT>` (the generic Transition's producer / two-consumer-warpgroup wgmma skeleton from
  `generic_sm90a/tr90.cuh`, trimmed to bf16, with the bias + ReLU, bias + residual, ReLU-mask and plain epilogues), the shared
  `tr90::ln_fwd_kernel` / `ln_bwd_kernel` / `reduce_cols_kernel`, and `colsum_kernel` / `colsum_reduce_kernel` for the two bias
  gradients. `tr90.cuh` itself is unchanged: the generic Transition's own instantiations and numbers are untouched.
