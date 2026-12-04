# Version history: `foldjet_engine.modules.token_pair_init`

Moved out of the source comments of `src/foldjet_engine/modules/token_pair_init.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`.

## TokenPairInit

### version

- **1**: current value (no dated entry recorded).

### cuda:a100_sm80 / cuda:5090_sm120

- **(no number)** (2026-11-10): the sm_80 build of the H100 kernels.
- **(no number)** (2026-11-12): its sm_120a build.
- cuda:a100_sm80 **2**: current value (no dated entry recorded).

### cuda:5090_sm120

- **2** (2026-11-19): persistent forward grid, plain stores (bitwise the same z).
- **3** (2026-11-20): short calls (B L <= SMs, L 128) keep one-row CTAs (the 64-column work units cost 2 us at L 128); bitwise the same z.

### cuda:b200_sm100

- **1** (2026-11-16): the B200 sm_100a kernels (kernels/token_pair_init/cuda/sm100: tpi_fwd / tpi_bwd, the one-launch tpi_fwd_w).
- **2** (2026-11-17, round 3: B200 >= 1.5x H100): tpi_fwd_w reads bf16 left / right as they are, issues every load one step ahead (the
  first item's before the table is staged) and adds three table rows per pair (the chain / entity / bond rows combined once per CTA); a
  training step on fp32 weights runs it as its forward and tpi_bwd_w (the ids as they are, one zero fill) as its backward.
- **3** (2026-11-17, round 3 part 2): the backward bitwise repeatable and faster (tpi_bwd / tpi_bwd_w: streams with private class tables
  and row / column partial sums, no atomics, + tpi_bwd_red: the partials added in a fixed order); tpi_fwd_w stages the weights by bulk
  copies and adds TWO table rows per pair (merged residue x token rows), a branch-free item path where the grid has two warps per item.

## Notes

- The forward's widening of bf16 left / right inside the kernel (exact): the two casts were ~8 of 24 us at L 128 (2026-11-17).
