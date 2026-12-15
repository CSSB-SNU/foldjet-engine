# kernels/transition/cuda/fused_sm90a.py

## T64 / R64_MIN_ROWS (native 64-row inference forwards)
- (2026-12-15): D128 n = 2 inference, r64 (resident weights, every warpgroup streams its own 64-row units): bit-identical to the 128-row kernel,
  0.89 - 0.95 of its time from 102 400 rows (L 320) to 921 600 rows (L 960), 1.00 at L 192, 1.06 / 1.10 at L 128 / 256 (hence the 90 000-row
  default threshold). Staging gamma / beta in shared memory and prefetching the next unit's x into L2 took it from 1.15x slower to the above
  (ncu: barrier / long_scoreboard stalls of the exposed x load and the per-unit global gamma / beta loads).
- (2026-12-15): not adopted, selectable only: t64 (hidden-split 64-row tile, streamed ring; 3 - 4x slower: L2 weight traffic per row doubles),
  c64 (n = 4, cluster of two CTAs each holding half of the hidden chunks, DSMEM partial exchange; correct, 1.3 - 1.5x slower: the old n = 4
  kernel is compute-bound at about 50 % tensor activity and the exchange sits on every unit's critical path), weight multicast across a CTA pair
  (slower at every length), warpgroup-skewed chunk order (slower), GEMM-1 / SwiGLU software pipelining (slower).
