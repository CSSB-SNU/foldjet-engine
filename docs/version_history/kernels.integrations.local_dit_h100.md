# kernels/integrations/local_dit_h100.py

## module
- (2026-11-18): `FP8_UP_MIN_N = 2048` measured (H100, CUDA graph, A = 5): the e4m3 block 4 % slower at 512 / 1024 atoms, 24 / 16 / 18 %
  faster at 2048 / 4096 / 8192.

## _pack8_on
- (2026-11-23): the e4m3 pack kept in the bf16 pack dict (eager AF3 FoldBench, 2400 calls per forward: ~0.06 s of host time at 28
  tokens).
