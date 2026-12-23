# kernels/transition/cuda/fused_wide_sm90a.py

## FROZEN_D256_BWD (`FJE_T256_FROZEN_BWD`)

- (2026-12-23, g1ef2): the D256 (n 4 / n 2) frozen-weights backward (`wgrad=False`) runs its own extension `transition_wide_sm90a_d256_frozen_bwd_c{ctas}_n{n}_v1` (new files `wide/bind_d256_frozen.cu`, `wide/dxln_frozen.cu`, `wide/kernels/dxn_lnbwd_frozen.cu`): the gate kernel does not write h, the dxln kernel has no dgamma / dbeta partials. dx bit-identical to the full backward (`tests/gpu/test_transition_h100_frozen_weights.py`). ef2inv step kernel time of the Transition family 24.9 -> 22.4 ms. Existing extensions untouched; prebuild plan lists the new ext (no backend_versions bump; judge owed 0 / 0).
- Whole-step A/B (fair_ef2inv foldjet, alternating, 3 designs per process): see FoldJet design notes (squeeze(0), shared planes, `ef2staticw`).
