# kernels/trimul_inproj/cuda/h100_b200style_unpad_dxnln.py

## module

- (2026-12-24, y1ef2): the frozen unpadded D256 backward's dxn GEMM (K = 1280, live tokens) with the LN_in backward in its epilogue, as an additive unit
  (``FJ_TM_DXNLN``, default **off**; ``h100_b200style._frozen_wcat_t`` caches the K-major weight). Persistent wgmma kernel (2 consumer warpgroups m64n256, TMA producer,
  3-stage ring, accumulators rounded to bf16 into a padded smem tile, then the ``lnin_bwd`` row arithmetic with 16-byte accesses). y / dx bit-identical to the
  FJ_TM_MEMBWD route (``test_frozen_dxnln_is_bit_identical``; the dxn GEMM matches cuBLAS bitwise).
  NOT kept as default: module harness (L208, CUDA graph, alternating): unfused 500.4 us/iter, fused 522.7 (GEMM only, epilogue removed: ~480-526 depending on node, i.e. the GEMM
  alone is ~15 us slower than cuBLAS 128x208 2x1-cluster dxn at 63 us because it re-reads the weight tile per CTA from L2 (no cluster multicast), and the non-overlapped
  epilogue costs ~40 us). Needs cluster B-multicast + an epilogue overlapped with the next tile's MMA to pay (estimated ceiling ~17 us = 3 % of the module).
