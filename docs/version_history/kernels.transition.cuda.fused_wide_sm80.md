# kernels/transition/cuda/fused_wide_sm80.py

## config pick (rows / res)
- Config 7 (256 x 128 / 8 warps) was taken from 5e10 multiply-adds on; the interleaved A-B-A-B of 2026-11-19 (D 256 .. 512 at
  65 k .. 2 M rows) has config 2 1-4 % faster everywhere.

## extra widths D 192 / 320 / 448 (2026-12-14, Mol-1)
- A100 inference only (``XWIDTHS``): ``transition_xw_sm80.cu`` (``ln_fwd_xw``: one warp per row, lanes over the 24 / 40 / 56 16-byte
  chunks; the arithmetic of ``ln_fwd_kernel``, whose lane groups need a power-of-two chunk count), then this module's ``dual_swiglu`` and
  the squeeze on the 128 x 64 tile (config 3: N = D is not a multiple of 128). Tile probe (A100, CUDA graph, L2 flushed, L 256 .. 1024,
  dual 0 / 2 / 5 / 9 / 14 x squeeze 3 / 8 / 12): (0, 3) best or within 1 % of the best. The existing widths' builds are unchanged
  (``transition_wide_sm80.cu`` is not edited; the new row pass is its own extension). The RTX 5090 does not take these widths.
- Training at the extra widths (same day): ``ln_fwd_xw`` with saved statistics and ``ln_bwd_xw`` (one row per warp, the arithmetic of
  ``ln_bwd_kernel``, the shipped ``ln_finalize_kernel`` for dgamma / dbeta); the gate backward, dWa / dWb / dWs and d_xn as the other widths.
- D 192: the squeeze on a full-width 128 x 192 tile (``gemm_res_xw`` config 3, 8 warps, 4 slices; A100 msa rows S 1024 x L 256 .. 1024:
  1-2 % faster than the 128 x 64 tile, the same bits). A folded-LayerNorm dual GEMM (the RTX 5090 fold built for the A100) was measured
  5-9 % slower at D 192 / 320 / 448 and is not used.
