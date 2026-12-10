# kernels/augmented_attention/triton/main.py

History moved out of the code comments.

## TritonAugmentedAttentionHeadMajor

- (2026-11-17): added as the B200 token DiT blocks' Triton backend: the default (a sum over A = 1 and a transposing copy of the
  [1, H, L, L] accumulator, plus the `to_bias` backward on the (B, L, L, H) copy) was the 3-5 % by which the fp32 training step
  trailed the PyTorch block.

## _attn_fwd

- (2026-12-08): `prune=_fits_fp32_bias`. A bf16 call with an fp32 bias has the same table key as the all-bf16 one; the 64 x 128 rank 1
  of the RTX 5090 table (L 384 .. 768) does not fit the SM's shared memory with the fp32 bias (OutOfResources). Only that dtype
  combination drops those tiles; no other launch changes.
