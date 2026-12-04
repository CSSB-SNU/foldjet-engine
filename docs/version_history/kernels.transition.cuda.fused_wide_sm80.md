# kernels/transition/cuda/fused_wide_sm80.py

## config pick (rows / res)
- Config 7 (256 x 128 / 8 warps) was taken from 5e10 multiply-adds on; the interleaved A-B-A-B of 2026-11-19 (D 256 .. 512 at
  65 k .. 2 M rows) has config 2 1-4 % faster everywhere.
