# kernels/transition/cuda/fused_generic_sm90a.py

## _PREFER_GENERIC_ROWS
- (2026-11-10): D 768 training at 128 - 768 rows (the train rows) 59 - 84 us generic.
- (2026-11-17): D 768 inference measured on H100 (CUDA graph): the wide build took 1.6 - 2.1x the generic kernels.
- (2026-11-18): D 384 / 512 training step measured on H100 (CUDA graph): generic ties or beats the wide build from 16384 rows; D 768
  training step (forward + backward) 1.2 - 1.85x faster generic at 1024 - 32768 rows.

## _F32_CUBLAS_MIN_D
- (2026-11-10): measured on H100 (graph, training step, n 4).
