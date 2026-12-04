# kernels/transition/cuda/route_sm100a.py

## GENERIC (D 384 bf16 inference)
- (round 3 part 8, 2026-11-17): the small-M chain's squeeze (one 64-column block per CTA) loses there (graph, L2 flushed, us,
  chain -> generic: [1, 1024 / 1536 / 2048, 384] n 4 20.5-22.4 / 24.5 / 28.7 -> 18.5 / 20.4 / 24.4, [1, 2976 / 3968, 384] n 4
  32.6 / 34.7 -> 28.6 / 30.6 (generic with the RESID squeeze 38.8 / 40.8, wide 59.2 / 55.2); n 2 L 2048 20.4 -> 18.4; kept on the
  chain: n 4 L 512-768 16.4-18.2 against 18.4, n 2 L 768-1536 14.3-16.4 against 16.4-18.4).
- (part 18): fused_small_sm100a.INFER_CELLS takes n 4 8-12 tiles and n 2 16 tiles (and D 768 n 2 7-12 tiles) on the chain with the
  CTA-pair squeeze.
