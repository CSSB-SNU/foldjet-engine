# kernels/integrations/bias_only_dit_hoist.py

Dates moved out of the code comments.

## module

- (2026-11-12): H100, as engine 2.4.4 served it: the PyTorch fold hands out head-major views of a [1, L, L, N] product, which the H100
  block copies to [H, L, L] on every call (5.5 ms of 9.8 ms in a 24-block L 768 stack).
- (2026-11-19): user rule: THE BIAS IS fp32 AND EXACT (the logits are 1e3..2e5 with a key spread of ~500; bf16 resolves 32..1024 there
  and broke the peptide bonds). The bf16 hoist (``pair_bias_all_bf16``-style: LN0 / W'_all rounded to bf16, bf16 GEMM output) is the
  one the engine ran before 2026-11-19.
