# kernels/trimul_inproj/cuda/sm80_wide.py

## module

- (2026-10-30): `_FUSE_STATS_WIDE`: in-loop input statistics in k1w at D = 256 / 384 measured 4-8 % slower than ln_stats_rows (A100), kept off.
- (2026-11-13): `_FUSE_STATS_WIDE_SM120`: the RTX 5090 takes them (1-5 % faster there).
- (2026-11-13): `_SM120_DXN`: alternatives measured with ``gsweep`` (L2 flushed, median, two sweeps).
- (2026-11-14): `_TR64_MIN_L`: A100 module medians: hidden 64 L 1024 / 2048 -3 / -2 %, L 768 +6 %; hidden 128 L 512 - 2048 -0.5 .. -1.7 %,
  L 384 +4 %.
- (2026-12-08): `HIDDEN_NE_SM120`: pair 384 / hidden 256, one direction, bf16, RTX 5090 (RFD4-Proteina); `_SM120_DXN` b4 at L 256 / 384 /
  512. No other shape changes route.
