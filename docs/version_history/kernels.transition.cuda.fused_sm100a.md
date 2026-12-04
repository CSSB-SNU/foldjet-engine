# kernels/transition/cuda/fused_sm100a.py

## DW_REPL_LARGE / DW_REPL_LARGE_TILES
- (S90, 2026-11-18): 10 replicas from DW_REPL_LARGE_TILES row tiles ([409 600 / 589 824, 128] n 4 step, graph, L2 flushed:
  654.0 / 942.2 -> 647.2 / 913.4 us; 262 144 rows 426.0 -> 430.1 us, so not below; 12 is 1149 us).
