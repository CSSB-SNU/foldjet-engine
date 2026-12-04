# kernels/bias_only_dit/cuda/bwd_fused.py

## tail_mode / pbfin_on

- (2026-11-17): `tail_mode` "off" is the default since 2026-11-17.
- (2026-11-17): since 2026-11-17 the fused backward step no longer reads `pbfin_on`: it runs pair_bias_bwd early (side stream)
  and finalize after the weight gradients.
