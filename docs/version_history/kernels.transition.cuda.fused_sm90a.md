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
- (2026-12-15): s64 (n = 4, selectable with `T64 = "s64"`, not adopted): every warpgroup streams its own 64-row units through its own two-slot
  ring over the eight hidden chunks, no cluster. Bit-identical to the 128-row kernel; 1.07 - 1.17x its time at every length from L 64 to 960
  (L 192 1.13, L 320 1.10, L 512 1.10, L 960 1.17). ncu at L 512: L2 to SM traffic 1.68 GB against 0.88 GB (twice per row), L2 throughput 56 %
  of peak against 27 %, gmma stall 0.73 against 0.27 per issued instruction, 244 us against 213 us. A chunk order rotated by half a unit for
  the second warpgroup changes the accumulation order (not bit-identical) and was no faster (1.08 - 1.23x).
