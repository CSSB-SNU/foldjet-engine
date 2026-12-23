# kernels/trimul_inproj/cuda/h100_b200style_unpad.py

Dates of the measurements quoted in the code comments.

## module

- (2026-12-23, r5trimul): the masked-tail form of the row-padded D256 training TriMul (K1 / K3 on 3-D maps over the real extents, gate and
  LN_in backward rows remapped from the padded token row to the unpadded address; every kernel is an existing source with a text patch,
  no existing .cu changed). Outputs bit-identical to the pad / cut copies; ef2inv captured step 184.25 -> 164.85 ms (1.118x, 9 reps).

- (2026-12-23, e3tm): frozen-weight form of the unpadded row-padded training TriMul (design runs, no parameter requires grad): a separate additive
  unit ``_unit_skip`` (``mw_unpad_gate_256_skip`` / ``mw_unpad_lnin_256_skip`` / ``mw_unpad_lnout_skip``: the existing row kernels with the dead pad
  tokens, key >= R, not loaded, computed or stored, and no weight-gradient sums); the existing unit is unchanged. Module (CUDA graph, alternating
  arms) L160 -3.9 %, L208 -0.3 %. R (the pair rows of the planes) is L rounded to a multiple of 8 (``h100_b200style.unpad_rows``).
