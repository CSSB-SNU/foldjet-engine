# kernels/transition/cuda/fused_wide_sm100a.py

## REPL_TILES
- (S90, 2026-11-18): step (graph, L2 flushed, us) at [65 536 / 147 456 / 262 144 / 409 600 / 589 824, 128] n 2, 14 -> new:
  98.1 / 186.4 / 309.2 / 475.0 / 673.8 -> 96.1 (15) / 182.3 (15) / 292.9 (16) / 436.2 (16) / 616.2 (16); (64, 4) 20 -> 19 at
  [16 384 .. 589 824, 64]: 32.7 = 32.7, 65.5 / 114.7 / 194.5 / 395.3 -> 63.5 / 112.6 / 190.5 / 385.1.

## T_FORMS
- (round 3 part 8, 2026-11-17): training from fp32 masters at D >= 256 makes the bf16 forms and the backward's transposed weights in
  one forward launch.
