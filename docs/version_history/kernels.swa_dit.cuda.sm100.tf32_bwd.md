# kernels/swa_dit/cuda/sm100/tf32_bwd.py

## DwTf32
- (2026-11-17, round 3 part 4): MINROWS 256 -> 64.
- (2026-11-18): CLUSTER -1 (4 CTAs a cluster up to 2048 rows, 8 above) measured on B200.

## module
- (2026-11-17, round 3): the global attention's five casts and three zero fills in one launch (gattn_tf32.cu).
- (2026-11-17): the modulation backward from dmod, its dc and dW chains on side streams.
- (2026-11-17, round 3 part 4): the few-tile backward (at most one 128-row tile per SM).
- (2026-11-18, round 3 part 12): KSPLIT_DX / KSPLIT_DC (K-split batched GEMMs of the few-tile backward).
