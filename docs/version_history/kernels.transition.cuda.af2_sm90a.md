# Version history: `foldjet_engine.kernels.transition.cuda.af2_sm90a`

Each entry: `- **N** (date): text`. `_REVISION` names the built extension, so a bump rebuilds it.

## `_REVISION`

- **v1** (2026-12-14): new build. The sm_90a AlphaFold 2 pair transition (`modules.TransitionAF2`): `af2_90.cuh`'s
  `af2_gemm_kernel<BN, MODE, BT>` (the generic Transition's producer / two-consumer-warpgroup wgmma skeleton from
  `generic_sm90a/tr90.cuh`, trimmed to bf16, with the bias + ReLU, bias + residual, ReLU-mask and plain epilogues), the shared
  `tr90::ln_fwd_kernel` / `ln_bwd_kernel` / `reduce_cols_kernel`, and `colsum_kernel` / `colsum_reduce_kernel` for the two bias
  gradients. `tr90.cuh` itself is unchanged: the generic Transition's own instantiations and numbers are untouched.
