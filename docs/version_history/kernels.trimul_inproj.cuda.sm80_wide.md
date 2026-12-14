# kernels/trimul_inproj/cuda/sm80_wide.py

## module

- (2026-10-30): `_FUSE_STATS_WIDE`: in-loop input statistics in k1w at D = 256 / 384 measured 4-8 % slower than ln_stats_rows (A100), kept off.
- (2026-11-13): `_FUSE_STATS_WIDE_SM120`: the RTX 5090 takes them (1-5 % faster there).
- (2026-11-13): `_SM120_DXN`: alternatives measured with ``gsweep`` (L2 flushed, median, two sweeps).
- (2026-11-14): `_TR64_MIN_L`: A100 module medians: hidden 64 L 1024 / 2048 -3 / -2 %, L 768 +6 %; hidden 128 L 512 - 2048 -0.5 .. -1.7 %,
  L 384 +4 %.
- (2026-12-08): `HIDDEN_NE_SM120`: pair 384 / hidden 256, one direction, bf16, RTX 5090 (RFD4-Proteina); `_SM120_DXN` b4 at L 256 / 384 /
  512. No other shape changes route.
- (2026-12-14): `ODD_WIDTHS` 320 / 448 (Mol-1), one direction, hidden = D, bf16 inference, A100 only (the RTX 5090 gate keeps refusing them):
  the width-generic k1w / k3w with the LN statistics kernels at 320 / 448 in a separate extension (`sm80/wide_stats_odd.cu`,
  `trimul_sm80_wide_odd`; wide_ops builds unchanged). Module vs pytorch (A100, CUDA graph): 448 4.5-6.1x (L256-1024), 320 5.1-6.8x
  (L256-2048); L512 dense-bf16 rate 448 / 320 157 / 126 TFLOP/s vs 384 / 256 150 / 124.
- (2026-12-14): `ODD_WIDTHS` training (A100): the backward's gate / LN_in / apply bindings at 320 / 448 in the odd-width extension (`_stats`
  routes them); every gradient within the pytorch bf16 error at L256; step vs pytorch (CUDA graph) 448 3.9 / 5.8 / 7.8x, 320 3.8 / 6.0 / 7.9x
  (L256 / 512 / 768); D384 L512 for comparison 14.8 ms (448: 18.7, 320: 11.8).
