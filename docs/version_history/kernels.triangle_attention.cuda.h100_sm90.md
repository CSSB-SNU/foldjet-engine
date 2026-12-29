# kernels/triangle_attention/cuda/h100_sm90.py

## module

- (2026-10-20): `BWD_Q_WAVE`: a launch of many samples measured slower per sample than launches of a few (B48: 1.07-1.55x over
  H 4-16 and L128-768).
- (2026-11-13): `INFERENCE_TAIL_GATE`: the tail projects the gate from x itself (one [R, 128] bf16 store and its load fewer).
- (2026-11-15): `FP8_PV_UNFUSED_MIN_S` measured (docs/fp8.md).
- (2026-11-17): EXPERIMENTAL q / k on e4m3 (``FP8_QK``) added on branch fp8x/triattn.
- (2026-12-23, o4mos): the fused d_pair = d_hidden = 128 training backward (`h100_sm90.train_backward`, and `h100_up64.train_backward` at L % 64 == 0)
  takes `wgrad=False`: `tri_wgrad` (the weight gradients, with its `tri_grad_reduce` / `tri_param_finish` passes) does not run and the parameter
  gradients come back empty. `triattn_h100_sm90` passes it for a call in which no parameter requires grad (the `NOWG` variant, which only the generic
  path honoured so far; switch `FJE_TRIATTN_FUSED_NOWG=0` / `triattn_h100_sm90.FUSED_NOWG`). The input gradient is bitwise the full backward's
  (`tests/gpu/test_triattn_h100_frozen_weights.py`). A call whose parameters want gradients runs exactly what it ran. Mosaic step at 175 tokens
  (bucket 192): 103.5 -> 97.2 ms (1.065x). No result of a judged case changes (the judged training cases give the parameters gradients), so no
  `backend_versions` bump.

- (2026-12-23, o8cycle): the query-side backward at lengths that are multiples of 128 (`triattn_bwd_q_sm90`, 128-query tiles below S = 512, and `triattn_bwd_q8_sm90`): the dbias slabs are written
  by their first group (TMA store: no zero fill of the slabs or of dbias, `FRESH_DBIAS`, switch `FJE_FRESH_DBIAS=0`) and summed by one kernel in slab order (`triattn_slab_sum_kernel`); the backward
  reads the forward's bf16 weight packs (`SHARE_PACK`, `FJE_SHARE_PACK=0`; two more saved tensors of the fused op); L2 eviction hints (`BWD_L2H`, `FJE_TRIATTN_L2H`, kernel argument `l2h`): Q / dO / K / V / bias
  loads evict_first and the dbias reduce-adds / stores evict_last while the P slabs together are <= 27 MB (the slabs then stay in L2 against the streaming K / V reads; above that the hints measured slower).
  Input gradients bit-equal to the zero-filled form on the tested inputs, parameter gradients differ in fp32 summation order only: no `version` / `backend_versions` change (see `docs/h100/triangle_attention.md`).
  Experiment knobs (not used by the default route): `BWD_DEFS` (-D list of the backward build), `BWD_Q_SLABS`.

- (2026-12-28, cfp-b5): `triattn_bwd_q8_sm90` (query-side backward, S >= 512): the dbias staging tile is [col block of 8][row][8 floats] with a 3-D no-swizzle TMA reduce-add (was a 128B-swizzled [row][32] tile with 2-way STS.64 / LDS.64 bank conflicts), Q / dO are SS wgmma operands (no A fragments in registers), the padding-row mask is one int; gradients bitwise unchanged.
