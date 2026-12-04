# kernels/triangle_attention/cuda/h100_sm90_generic.py

## module

- (2026-10-20): ending node out-projection: one GEMM + the residual kernel's transposed store measured slower except at d_pair 64 L128.
- (2026-11-13): `_FRONT_L_COMPACT` (module: L1024 2.61 -> 2.31 ms, L1536 7.5 -> 6.9 ms, L2048 17.4 -> 16.5 ms).
- (2026-11-14): `FRONT_Y16_SHORT`: numeric difference of the fp16-exact front vs the bf16 front measured in the 2026-11-14 report.
