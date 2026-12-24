# kernels/trimul_inproj/cuda/h100_inference.py

## _Kernels.plans

- (2026-10-30): a fresh dict per call re-encoded every descriptor and argument pack on the host (~0.2 ms of the ~0.5 ms a call took).

## _select_config

- (2026-11-17): the nearest cell's tiles measured up to 1.2x the module time of the length's own kernel default between the grid lengths
  (single direction L144 / 176 / 304 / 1104; bidirectional D64 L912 / 1104 1.08 - 1.09x, D128 L144 / 176 1.06 - 1.07x).

- (2026-12-15, len64): the single-direction contraction of pair 64 / hidden 128 takes ``LT_UNI`` (planes 128), as the hidden-128 D128 route does: its L832 incoming product with the default pick ran 1.7x slower.
