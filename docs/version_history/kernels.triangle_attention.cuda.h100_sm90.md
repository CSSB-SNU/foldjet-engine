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
