# kernels/transition/cuda/fused_wide_sm90a.py

## FROZEN_D256_BWD (`FJE_T256_FROZEN_BWD`)

- (2026-12-23, g1ef2): the D256 (n 4 / n 2) frozen-weights backward (`wgrad=False`) runs its own extension `transition_wide_sm90a_d256_frozen_bwd_c{ctas}_n{n}_v1` (new files `wide/bind_d256_frozen.cu`, `wide/dxln_frozen.cu`, `wide/kernels/dxn_lnbwd_frozen.cu`): the gate kernel does not write h, the dxln kernel has no dgamma / dbeta partials. dx bit-identical to the full backward (`tests/gpu/test_transition_h100_frozen_weights.py`). ef2inv step kernel time of the Transition family 24.9 -> 22.4 ms. Existing extensions untouched; prebuild plan lists the new ext (no backend_versions bump; judge owed 0 / 0).
- Whole-step A/B (fair_ef2inv foldjet, alternating, 3 designs per process): see FoldJet design notes (squeeze(0), shared planes, `ef2staticw`).

## Frozen D256 backward: dxln schedule experiments (2026-12-23, j2trans; all NEGATIVE, nothing shipped)

H100, M = 43264 (ef2inv pair rows), graph, same-process alternating, dx compared with the shipped `dxln_frozen.cu` build:
- Per-module kernel times (frozen training step, D256 n4): d256 fwd 133 us (3 rounds of ~44 us, 2.56 waves of 128-row tiles), `gate_noh` 140 us (2704 tiles of 128 x 128: only ~2.5 % quantisation, not 15 %), `dxln_frozen` 115-120 us (676 tiles of 64 rows = 5.12 waves -> 6 rounds of ~20 us). Only the fwd and dxln lose to wave quantisation; row-granular re-tiling cannot help at 43264 (64-row units: 676 / 132 -> 6 rounds either way), only splitting a tile's K / hidden range (stream-K) would.
- dxln is not quantisation- but epilogue-bound first: mainloop alone (`ABL_NOEPI`) 80 us of 114, so ~34 us of exposed LayerNorm-backward epilogue; ABL_NODX (no dx stores) 114 us (stores are free).
- 128-row tiles, one m64n256 warpgroup per 64 rows, x in smem (`COLS 1, XSM 1`): 181 us (not bit-identical: row-sum order).
- 2-CTA cluster, W_ab^T slab multicast (each rank loads half the B box): bit-identical, +7 % slower at every M (123.6 vs 115.8 us at 43264).
- Ping-pong of two single warpgroups over whole 64-row tiles (m64n256 each, hand-off named barriers, row sums added in the two-warpgroup order): bit-identical, 147 us (692 B spills at the 232-register ceiling for 128 accumulators + x prefetch).
- Four consumer warpgroups (two pairs of the shipped COLS 2 split, 640 threads): setmaxnreg 120 deadlocks (register pool), at 96 registers it is bit-identical but 168 vs 124 us.
