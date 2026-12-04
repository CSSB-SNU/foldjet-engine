# kernels/integrations/opm_sm100.py

History moved out of the code comments.

## module

- (2026-11-17): ``_norm``: until 2026-11-17 the count_offset table came from a cuBLAS GEMM of the mask + clamp / add: three launches
  more, the same fp32 values.
- (2026-11-17): the fused OPM kernel measured against cuBLAS + the count table + the epilogue (B200, GPU 1, CUDA graph, L2 flushed).
- (2026-11-17): ``_S_ALIGN`` 128 measured against 256 at S 384.
