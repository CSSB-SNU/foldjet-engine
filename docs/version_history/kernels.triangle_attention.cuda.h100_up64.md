# kernels/triangle_attention/cuda/h100_up64.py

## module

- (2026-12-23, k1triattn): new. The H100 fused d_pair = d_hidden = 128, 4-head TriangleAttention training step at a length that is a
  multiple of 64 and not of 128, without padding the pair to the next 128 multiple: front / tail / gate backward / head backward /
  weight gradients (`triattn_front_up_sm90.cu`), the bf16 training forward core (`triattn_t64_up_sm90.cu`) and the backward kernels
  (`triattn_bwd_up_sm90.cu`) with the 64-wide tail tile handled (the sources are the existing front / core / backward sources with
  the tail edits of the len64 training work, kept as separate files; the original .cu files are untouched, so no existing prebuild key
  changes). The native 64-key-step forward and key-side backward of that work measured 1.006-1.020x the tail-tile kernels at the module
  level (L 192 / 320 / 448 / 576): below the 1.05 bar, not kept.

- (2026-12-23, o7triattn): the query-side backward (`triattn_bwd_q8_sm90`, `triattn_bwd_up_sm90.cu`) at the Mosaic step's L = 192 ran 96 CTAs of 132 SMs (12 (b, h,
  tile) units x 8 slabs of 3 groups of 8 pair rows, 0.73 waves) at 14 % tensor-pipe utilisation. Groups of 6 rows (`TB_RW=3`, three rows a warpgroup; the Q / dO row
  buffers doubled so the next group's rows load during the current group's last steps) with 11 slabs fill all 132 SMs with the same 3 groups (18 rows instead of 24
  on the critical path); `q8_plan` picks (rows per group, slabs) by a microsecond cost model (waves x groups x rows x per-row cost + slab-sum cost, fitted to measured points) and falls back to the 8-row groups where they win. The
  dbias slabs are written by their first group (TMA store: no zero fill of the slabs or of dbias) and summed by one kernel in slab order (`triattn_slab_sum_kernel`: no
  torch reduction + add); the backward gets the forward's bf16 weight packs (w4, wo16: saved tensors) instead of packing again. Switches: `FJE_Q8_RW` (auto / 3 / 4),
  `FJE_FRESH_DBIAS=0`, `FJE_UP64_SHARE_PACK=0`. The input gradient is bitwise the 8-row groups' (the dQ rows keep their order; the dbias slab sums differ in fp32
  rounding only); an experiment (switch removed) running the multiples of 128 on these kernels measured 1.053x at L384 and 0.986-0.998x at L256 / L512: not kept.

- (2026-12-23, t3af2): AlphaFold 2 flavour (gate bias + out-projection bias, update-only form) at a length that is a multiple of 64 and not of 128: served
  by these kernels (`train_forward` / `train_backward` take `gate_bias`, `out_bias`, `update`; no change to a `.cu` file, so no prebuild key changes). The
  gate bias is added to g after the front (fp32, one rounding, in place), the out bias goes to the tail's existing `bo` (fp32 before the dropout scale), the
  update-only form runs the tail on a zero residual pair and seeds the input gradient with zeros; d gate bias and d out bias are torch column sums
  (dg; dy o drop). Before: these modules took the width-generic path padded to 128. Module level (CUDA graph, same process): 1.7-2.4x at L 192 / 320 / 448.
- (2026-12-23, f3tri): two opt-in additions, both default OFF, no existing `.cu` touched, no `backend_versions` bump. (1) `FJE_TRIATTN_AF2_FUSED_128=1`: the AF2 flavour at
  multiples of 128 takes this route (`af2_route`, `af2_form`); the gate-bias add is a K=2 addmm (bit-identical to fp32 add then round) and d gate bias a 4-D column sum.
  Module fwd+bwd, CUDA graph: L256 1.33x, L384 1.33x (frozen 1.12-1.14x). (2) `FJE_TRIATTN_FINE=1`: granule-16 copies (`triattn_{front,t64,bwd}_ug_sm90.cu`, artifacts
  `*_g16`) serve L % 16 == 0, L % 64 != 0 (`fine`, `served`); lse/delta rows padded to ceil64(S). Boltz flavour L160 254 us (up route at the 192 caller granule: 304 us), L224 415 us (pad128 548 us).
  Known: ptxas C7520 on the ug `triattn_bwd_kv` (ceil query-step count; four source forms tried).
- (2026-12-23, f3b): the granule-16 backward key-side kernel (`triattn_bwd_ug_sm90.cu`, `triattn_bwd_kv`) loops over the floor(S / 64) query steps and runs the ragged last step (first half only) after the loop; with the ceil'd step count in the loop bound ptxas serialised the kernel's wgmma (C7520, source-form independent: ceil, `S/BQ + 1`, a kernel parameter all did it; the `if (s + 1 < QS)` and the pipeline-count ceil are fine). Compile: C7519 only, spills unchanged. Module fwd+bwd, ug vs up kernels at L192 (same process): 248.0 vs 243.8 us frozen, 308.9 vs 305.4 non-frozen. Opt-in route only; prebuild artifacts `*_g16*` only.

- (2026-12-24, q1af2): `fine_granule(level=1)`: a context manager that runs its block with the granule-16 kernels on (`FINE` and the `FJE_TRIATTN_FINE` switch, scoped; the default stays OFF, so judged routes and every other
  caller keep the padded-to-128 route). The AlphaFold 2 design connector (`foldjet.design.connector.af2_fine_kernels`, entered by `design.af2.connect`) uses it on an H100, together with the 16-row design extent
  (`af2_extent`). AF2 flavour at 144 / 176 / 208 / 224, both directions, residual and update-only, fwd+bwd, CUDA graph: 2.7 / 2.4 / 1.85 / 1.78x over the padded route; relative rms vs float64 of y and of the worst
  gradient 1.9e-3 / 7.1e-3 (the padded route 2.0e-3 / 7.7e-3): not worse. `tools/af2_pad/triattn_fine_acc.py`.

- (2026-12-24, z2bd1): `FJE_TRIATTN_NOFILL` (`h100_up64.nofill()`, default OFF, read at trace time; new sources `h100_sources/triattn_front_ugn_sm90.cu`, `triattn_t64_ugn_sm90.cu`, `nofill.cuh`; extensions `triattn_h100_front_up64_g16n_v1`, `triattn_h100_core_up64_g16n_v1`):
  the granule-16 forward's LSE rows (padded to 64 with +inf) and the gate backward's delta rows (padded with 0) were `torch::full` / `torch::zeros` in the `*_ug_sm90.cu` sources: one fill launch per call (about 270 per BoltzDesign1 step).
  The `_ugn_` files include the unchanged `_ug_` sources with those two calls redirected to `nofill::filled`, which inside a CUDA-graph capture slices consecutive 256-byte-aligned ranges out of a 64 MiB chunk
  filled ONCE per capture (one fill node per chunk; the kernels write every real column, the pad columns keep the value); outside a capture it is the plain `at::full`. The existing `_ug_` / `_up_` sources are not edited
  (prebuild keys of existing artifacts unchanged; two new cubins added). Output, input gradient and every parameter gradient are bit-identical to the plain fine route (pytest
  `test_fine_granule_nofill_variants_are_bit_identical_inside_a_graph`). The design connector's `boltz_fine_kernels` turns it on for Mosaic / BoltzDesign1 captures. BoltzDesign1 (binder 100, pdl1, real 229 tokens, extent 240) captured step:
  fill launches 459 -> 191 per step, kernel time -0.3 ms (see `kernels.integrations.trimul_h100.md` for the combined step numbers).
