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

## Frozen D256 backward: dedicated epilogue warpgroups (2026-12-23, k4epi; opt-in `FJE_T256_FROZEN_EPI=1`, default OFF, not wired by default)

New additive variant `wide/dxln_frozen_epi.cu` + `wide/kernels/dxn_lnbwd_frozen_epi.cu` (`_frozen_ext(ctas, n, epi=True)`, own extension `..._epi_v1`; the shipped `dxln_frozen.cu` build is untouched). Two m64n128 consumer warpgroups run only the mainloop and dump their fp32 accumulators to shared memory (`[row half][column group][thread]` float2), two epilogue warpgroups (640 threads, 4 stages, 230.5 KB smem) run the LayerNorm backward + residual and write dx. dx is bit-identical to `dxln_frozen.cu` (row sums accumulated per consumer half in the shipped order, then added); rms/max vs an fp64 reference equal (0.003223 / 0.06135, M = 43264). Test: `test_frozen_dxln_epilogue_warpgroup_variant_bit_identical`.
H100, graph, same-process alternating, 12 warm reps (median, [min-max]), `dxln` only: M 43264 114.3 -> 110.8 us (1.03x), 49152 123.3 -> 116.0 (1.06x), 68224 177.5 -> 167.6 (1.06x). Below the 1.05x rule at the ef2inv row count, so not enabled and no whole-step A/B was run.
What was learned (ablations at M = 43264):
- Mainloop + accumulator dump alone: 82 us (shipped mainloop alone 80), so the dump is cheap; 4 stages are essential (3 stages: 94.6 us, 5 stages: 82.0) -- the smem budget decides the design: 4 x 40 KB stages + 64 KB accumulator buffer leaves no room for a dx staging tile (dx is staged warp-privately over the warp's own, already-read accumulator chunks and stored with coalesced 16-byte st.global rows; TMA store + stmatrix over the accumulator buffer needed spilling pk registers and cross-warpgroup barriers: 193 us).
- One epilogue warpgroup: 0.97-0.98x (epilogue-throughput bound); two epilogue warpgroups with 3 stages: 0.97x (the 3-stage mainloop costs the gain back); two epilogue WGs with 4 stages: 1.03-1.06x.
- Remaining exposed epilogue 29 us: no x / dy loads 100.7 us, no dx read-back / store 104.6, no pass 2 94.2: spread over loads, math, stores -- the kernel is close to HBM-bound (243 MB per call, 2.2 TB/s).
- Negative: L2 prefetch of the next tile's x / dy rows (0.95x), one-slab release lag `wgmma_wait<1>` (0.99x), batching pass 2 by 8 groups per `__syncwarp` (1.02-1.04x).
- Register pool: 640 threads launch at 96 registers; `setmaxnreg.inc` can only draw on registers released by `dec` (not on unallocated ones): a 136-register request for two epilogue warpgroups deadlocks.

- (2026-12-24, n1ef2): the epilogue-warpgroup dxln (``FJE_T256_FROZEN_EPI=1``) on the real ef2inv step (kernel table of 4 replayed steps, H100): ``wide_dxln_frozen_kernel`` 6.02 -> ``wide_dxln_frozen_epi_kernel`` 5.83 ms per step (-0.19 ms = 0.17 % of the 110 ms step, 1.03x on the kernel; the other Transition kernels unchanged). Bit-identical but below the 1.05x rule on the kernel and negligible on the step: left default OFF.

## D256 training on non-128-multiple rows: zero-padded fused route (2026-12-24, z1trans; opt-in `FJE_T256_PAD128=1`, default OFF)

- `pad128_applies(d, rows)` / `transition_wide_sm90a`: a D256 call that needs grad on a row count that is not a whole number of 128-row tiles (previously rejected by `supported()` and served by the generic multi-kernel path) runs the shipped fused forward + backward (incl. the frozen `gate_noh` / `dxln_frozen` chain) on the rows zero-padded to the next multiple of 128; output sliced, dy rows of the padding are zero. Python only: no `.cu` change, no new extension, no backend_versions bump, existing routes and judged cases untouched (switch default off). Rows are independent, so valid rows of y / dx / (zero-row-exact) weight gradients are bit-identical to the padded on-grid run (`tests/gpu/test_transition_h100_pad128_training.py`, 9 passed).
- H100, graph, same-process alternating, frozen weights, fwd+bwd of one module (median [min-max], 12 warm reps): M 40000 544.2 [542.6-546.9] -> 428.3 [427.1-429.5] us (1.27x); 43328 606.4 -> 463.6 (1.31x); 57664 767.4 -> 602.4 (1.27x); 28224 411.8 -> 317.1 (1.30x). On-grid reference M 43264 is 425 us: the two pad copies (x, dy) cost ~38 us.
- Measured NEGATIVE for the 64-row-tile fwd idea (inference kernels, graph, same process): one-warpgroup 64-row `d256_t64.cu` is 0.68-0.69x of the 128-row kernel at M 43264 / 49152 / 57600 / 65536 (the 128-row wave loss, 15 %, is smaller than its 1.45x per-row cost); `rt96` 0.86-0.91x. The dual-warpgroup 64-row route is the same kernel as the 128-row one on whole tiles (1.00x).
