# kernels/layernorm/cuda/b200.py

Dates and run labels moved out of the code comments (the measurements themselves stay in the code).

## SLOWER

- (2026-11-16): the refusals measured (measure.speed, CUDA graph, L2 flushed; docs/b200/transition.md).
- (2026-11-17, part 2): bf16 256 served from 65 536 to 147 455 rows, bf16 128 up to 262 143 rows.
- (2026-11-17, round 6): fp32 D 64 training served again (row kernels with the round-6 backward launch).
- (2026-11-23): bf16 64 / 128 inference served at every size (lean forward with early affine loads); bf16 384 measurements.

## SM100_ROWS / SM100_EVAL_FROM

- (2026-11-17, round 3, graph timing): fp32 768 at every size; D 128 / 256 from 16 384 rows tried and dropped.
- (round 6, graph timing): `SM100_EVAL_FROM` row counts measured.

## SM100_SKEW

- (2026-11-17): the skewed-row kernels (sm100/ln_skew_sm100.cuh) added for the bf16 267 / 651 pair streams.
- (2026-11-17, part 2, cuda:b200_sm100 4): fp32 267 / 651 and the 451 / 831 / 833 token streams (both dtypes) train on them
  (docs/b200/transition.md, round 3 part 2).
