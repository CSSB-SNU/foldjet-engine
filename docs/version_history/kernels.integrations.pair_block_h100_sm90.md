# kernels/integrations/pair_block_h100_sm90.py

## forward
- (2026-12-27): new. The ending-node TriangleAttention tail + the pair Transition in one kernel for the PairformerBlock (H100, bf16,
  d_pair 128, inference, L a multiple of 128); bitwise the two modules' composition.
- (2026-12-28): the starting-node tail + the ending-node front in one kernel too (`FUSE`, fusion "C"; the tail + Transition is "D"),
  and L % 128 == 64 served by both; bitwise the modules' composition.
