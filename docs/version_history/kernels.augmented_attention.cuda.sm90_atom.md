# kernels/augmented_attention/cuda/sm90_atom/__init__.py

History moved out of the code comments.

## cond90 split

- (until 2026-11-12): grid.y 2 at 132 .. 263 row tiles (8448 .. 16832 rows) gave the out gates so / st of LN(c); since then
  grid.y is 4, 8 or 16, never 2.
