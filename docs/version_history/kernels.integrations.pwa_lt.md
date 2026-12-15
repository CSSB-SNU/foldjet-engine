# kernels/integrations/pwa_lt.py

## LT_PWA

- (2026-12-15, len64 round 3): 33 entries (N 512..2048, S C 12288 / 16384 / 32768 / 65536) of the MSAPairWeightedAveraging key contraction on H100. Candidates:
  every tile / custom option / cluster shape / cta swizzling of algorithm 66 that passes cublasLtMatmulAlgoCheck (tools/v6/ltall.py); kept when bitwise equal to `torch.bmm`
  and <= 0.94 of it (>= 8 us) in two separate-process CUDA-graph A/Bs (tools/v6/abgraph.py). Module A/B (S 384, warm graph): N 576 0.948, 704 0.929, 832 0.912, 896 0.940, 960 0.937 of the shipped route (lt picks + gate64)
  with the native gate kernel on top (docs/h100/pair_weighted_averaging.md).
