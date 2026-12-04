# kernels/swa_dit/cuda/sm100/tf32_fwd.py

## module
- (2026-11-17, round 3): GlobalGlue (gattn_tf32.cu), the global attention glue cubin.
- (2026-11-17, round 3 part 4): few-tile builds (-DROWS=64 / 32, ROWS_STEMS).
- (2026-11-17, round 3 part 7): ``block_fwd_tf32_c`` (modulation kernel beside the MODF qkvg stage).
- (2026-11-17, round 3 part 11): FFN_PAIR (few-tile FFN stages on a CTA pair per tile).
- (2026-11-17): F32IO_MAX_ROWS measured (`_tools/ab4.py`); ``_forms`` cached per weight version (9.5 us of an fp32 L 1024 block);
  ``_modf_groups`` measured (`_tools/modf.py`).
- (N2, 2026-11-18): the modulation's weight gradient dWmod on the cluster dW kernel's one-problem build (``dw_tf32_cl8_r32g_dwm``).
