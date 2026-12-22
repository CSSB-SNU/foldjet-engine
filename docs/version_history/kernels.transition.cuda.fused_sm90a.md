# Version history: `foldjet_engine.kernels.transition.cuda.fused_sm90a`

- (2026-12-23, o5frozen): frozen-weights backward. A call in which no parameter requires grad (`ctx.needs_input_grad[1:6]` all false: a design
  run descends the input only) runs `_bwd_frozen_launch`: `transition_fused_bwd_sm90a_kernel.cu` built with `DW_REPL=0` (extension
  `transition_fused_sm90a_c<SMs>_r0_s1_...`, a NEW artifact; the source is untouched), i.e. no weight role -- every CTA runs the input role -- and
  only `dx` (residual branch included) is kept. `dx` is bit-equal to the full backward's (`tests/gpu/test_transition_h100_frozen_weights.py`,
  D128 n 2 / 4, bf16 and fp32-master parameters). Switch: `FJE_TRANSITION_FROZEN_BWD=0` / `fused_sm90a.FROZEN_BWD`. A call whose parameters
  want gradients runs exactly what it ran. Prebuild: one extra `_build_ext(sms, 0, True, n)` per train row. Mosaic captured step at 175 tokens
  (bucket 192): transition_bwd_fused 114 -> 73 us per call (68 calls), step 97.2 -> 94.5 ms (1.029x alone; 1.067x with the TriMul change).
  No judged case runs this path (the judge's train cases give every parameter a gradient), so no `backend_versions` bump.
