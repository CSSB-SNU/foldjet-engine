# kernels/trimul_inproj/cuda/contract_sm80.py

## SM120_TILES

- (2026-11-12): every listed shape 1.0-3.0x faster than cuBLAS bmm (all 90 measured shapes).
- (2026-11-13): the inference lengths 1024 / 1536 / 2048 (modes 0 / 1): 1.09-1.19x faster than cuBLAS bmm (220-229 TF against 190-200).
- (2026-11-19): hidden 128 (the D64 / D128 inference at L 128 / 256): the 64 x 64 tile of the modes 0 / 1 (in-module kernel times, us:
  L 256 32.7 -> 28.4 outgoing, 32.5 -> 27.0 incoming; L 128 6.8 -> 6.1); the 128 x 128 tile is 512 tiles on 170 SMs (3.01 per SM); every
  config was swept at L 128 .. 512, L 384 / 512 keep theirs.
