# kernels/swa_dit/dispatch.py

## _h100_global_composed
- (2026-11-12): A 1 x B 48, 1024 atoms, master training 2.19 ms on the native stages (six row passes and cuBLAS GEMMs per
  direction) against 1.997 for the "triton" backend.

## _tf32_bwd_ready
- (2026-10-07 / 08): the first sm_100a TF32 backward (different gradients for identical steps, faults on poisoned memory) was
  removed and the backward rebuilt.
- (2026-11-16): B200 serves fp32 training through ``cuda/sm100/tf32_bwd``.
