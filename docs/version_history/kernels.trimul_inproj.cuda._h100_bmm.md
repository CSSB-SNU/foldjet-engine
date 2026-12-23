# kernels/trimul_inproj/cuda/_h100_bmm.py

## LT_CONFIGS

- (2026-10-31): lengths measured twice in separate processes (record docs/records/trimul_h100_d256_20261031.md).

## LT_CONFIGS

- (2026-12-15, len64): 18 additive entries for odd multiples of 64 (192 / 448 / 576 / 704 / 832 / 960) at planes 256 / 320 / 384 / 448 / 512 (two separate-process sweeps agreeing on the configuration, ratio <= 0.96, outputs bitwise equal to the default pick; no existing key touched). L832 incoming: the default heuristic pick is 1.7-2x slower than algorithm 66 (0.51-0.61); the module's incoming cost at 832 fell to the neighbours' interpolation.
