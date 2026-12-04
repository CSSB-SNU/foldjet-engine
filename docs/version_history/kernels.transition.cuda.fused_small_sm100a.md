# kernels/transition/cuda/fused_small_sm100a.py

## module
- (2026-11-17): added in B200 optimisation round 3.

## CELLS_H16
- (2026-11-17, round 3 part 4): D 768 above 8 tiles kept on TF32 for YELLOW 1.0054 / 1.0067 x tol, which is inside the engine
  standard (the accuracy rule since 2026-11-17 evening: GREEN or YELLOW pass).
- (2026-11-17, round 3 part 7): D 768 up to 12 tiles (row 37 float32 L 1536: TF32 45.1 -> 26.6 us; above it the three-launch generic
  fp16 forward is faster: L 2048 55.3 -> 38.9, the chain 43.0).

## H16_MIN_TILES
- (2026-11-17, round 3 part 4): fp32 [1, 128, 384] kept on one tile of the TF32 chain.
- (2026-11-17, round 3 part 7): none (fp32 [1, 128, 384]: TF32 18.0 -> 14.3 us, YELLOW 1.0014 x tol, inside the standard).
