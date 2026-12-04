# kernels/augmented_attention/triton/main.py

History moved out of the code comments.

## TritonAugmentedAttentionHeadMajor

- (2026-11-17): added as the B200 token DiT blocks' Triton backend: the default (a sum over A = 1 and a transposing copy of the
  [1, H, L, L] accumulator, plus the `to_bias` backward on the (B, L, L, H) copy) was the 3-5 % by which the fp32 training step
  trailed the PyTorch block.
