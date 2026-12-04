# kernels/swa_dit/cuda/sm100/__init__.py

## module
- (2026-11-17): PDL_BWD (backward kernels as programmatic dependents); DW_MAX_SPLIT measured; ``_gattn`` split mode measured
  (SPLIT_GAIN); the native global attention forward measured (``_tools/gb.py``); FA4's deterministic backward on B200; the _st builds
  store dmod for A <= 8.
- (2026-11-17, round 3): the modulation on many rows through cuBLAS.
- (2026-11-17, round 3 part 3): NATIVE_TRAIN_FWD (the native gattn_fwd.cu as the B200 training forward option).
- (2026-11-18, round 3 part 12): PAIR1T (qkvg_fwd1t on two CTAs per tile).
