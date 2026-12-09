# kernels/trimul_inproj/cuda/contract_sm80.py

## SM120_TILES

- (2026-11-12): every listed shape 1.0-3.0x faster than cuBLAS bmm (all 90 measured shapes).
- (2026-11-13): the inference lengths 1024 / 1536 / 2048 (modes 0 / 1): 1.09-1.19x faster than cuBLAS bmm (220-229 TF against 190-200).
- (2026-11-19): hidden 128 (the D64 / D128 inference at L 128 / 256): the 64 x 64 tile of the modes 0 / 1 (in-module kernel times, us:
  L 256 32.7 -> 28.4 outgoing, 32.5 -> 27.0 incoming; L 128 6.8 -> 6.1); the 128 x 128 tile is 512 tiles on 170 SMs (3.01 per SM); every
  config was swept at L 128 .. 512, L 384 / 512 keep theirs.
- (2026-12-09): 256 channels at the 32-step lengths 160 .. 448 (RFD4's padded shapes, until now cuBLAS). The kernel takes lengths its tile
  edges do not divide (zero-filled partial tiles; the exactly dividing lengths keep their code). Contraction 1.14-2.6x faster than cuBLAS
  bmm (L2 flushed, median of 15; n 352 incoming 346 -> 148 us), outputs bit-identical to it; RFD4 trunk in a CUDA graph, ms: n 288
  18.30 -> 17.22, 352 27.35 -> 25.01, 448 44.55 -> 39.92. Other channel counts are not listed at these lengths yet.
- (2026-12-09): the same lengths for 64 / 128 / 384 / 512 channels. All 84 shapes 1.10-2.71x faster than cuBLAS bmm, every config's output
  bit-identical to it. TriangleMultiplication in a CUDA graph (inference, n 448, outgoing / incoming): D64 1.34 / 1.63x, D128 1.23 / 1.50x,
  D384 1.16 / 1.29x, D512 1.15 / 1.22x, bidirectional D128 1.42x; training step (n 352) 1.11-1.21x. No shape slower, outputs and input
  gradients unchanged bit for bit.
