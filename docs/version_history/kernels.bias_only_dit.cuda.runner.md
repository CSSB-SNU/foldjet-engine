# kernels/bias_only_dit/cuda/runner.py

Dates and measurements moved out of the code comments.

## Runner

- (2026-10-19): `_gemm_swiglu`: cuBLAS + the SwiGLU rows where gemm_swiglu_sm90 under-fills the SMs (measured 2026-10-19).
- (2026-10-19): `_H100_COND1` / `_H100_COND1_ROWS` measured 2026-10-19.
- (2026-10-19 record): `_H100_SQ_RESOUT` off: 1.1-1.5x slower.
- (2026-11-17): B200 pack in ONE launch per block: r104 L128 S5 pack 36 / 42 us (docs/b200/bias-only.md).
- (2026-11-19): the hoist logits are EXACT fp32 (user rule 2026-11-19, bias-only DiT, every dtype); `hoist_bf16` is the engine's
  bf16 hoist before 2026-11-19, kept as the `"bf16"` logits mode.
