# kernels/integrations/augattn_sm80.py

## module
- (2026-10-04): `_OPS_MIN_WORK = 2_000_000` measured on the A100 (`bench.py target=augmented_attention`, the `projected_attention` rows).
- (2026-11-23): token bias hoist enabled on the RTX 5090 (same sources, sm_120a); 5090 measured, `cuda:5090_sm120` bumped.
