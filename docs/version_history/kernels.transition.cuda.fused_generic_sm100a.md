# kernels/transition/cuda/fused_generic_sm100a.py

## FUSED_H16_WIDTHS
- (2026-11-17, round 3): the one kernel ``tg_fused_h16`` replaced the TF32 ``tg_fused_f32`` for fp32 inference.

## D 256 row cap of tg_fused_h16
- (2026-11-17, round 3 part 4): the D 256 cap of 2^20 rows is gone: with the L1 h bound tg_fused_h16 had measured YELLOW
  1.050 / 1.161 x tol at 1536^2 / 2048^2 rows (H100 token 1.040 / absent, Triton 1.000 / 1.002); with the Cauchy-Schwarz bound
  (``H16_BOUND_L2``) GREEN 0.9998 / 0.9995.

## DW_MAX_F32_ELEMS
- (2026-11-17 night): 2^22 -> 2^21 with cuBLAS over 8 row slabs (WGRAD_SPLIT): fp32 [16 384, 256] n 2 training step 204.8 -> 194.6 us
  (tg_dw 59.9 + tg_wsum 10.2 + the dy split 10.1 against two slab bmm 22.7 + 16.4, tg_round_tf32 8.2); D 128 at 16 384 rows (2^21)
  keeps tg_dw (96.2 either way).

## _AB_F32_MIN_D
- (S90, 2026-11-18): module training step, graph, L2 flushed, us, recompute -> keep a, b: D 512 n 2 [16 384 / 65 536 / 147 456 /
  262 144 / 409 600 / 589 824, 512] 533 / 1800 / 3923 / 7078 / 11015 / 15583 -> 440 / 1432 / 3074 / 5384 / 8354 / 12093; D 256 n 2
  (with the TF32 forward instead of the fp16 one, `_train_h16`) 196.6 / 612.4 / 1243.2 / 3297 -> 188.5 / 563.2 / 1157.3 / 3087.
  D 128 keeps the fp16 forward and the recompute (keep a, b + TF32 forward: 276 -> 303 us at 65 536 rows).

## TRAIN_H16 (F32_TRAIN_SHAPES)
- (2026-11-17, round 3 part 7): the fp32 training forward on the inference's fp16-operand build with saves.

## WGRAD_SPLIT
- (2026-11-17 night, round 3): the fp32 (TF32) weight-gradient GEMMs on cuBLAS over row slabs.
