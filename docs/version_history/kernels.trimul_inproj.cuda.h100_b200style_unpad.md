# kernels/trimul_inproj/cuda/h100_b200style_unpad.py

Dates of the measurements quoted in the code comments.

## module

- (2026-12-23, r5trimul): the masked-tail form of the row-padded D256 training TriMul (K1 / K3 on 3-D maps over the real extents, gate and
  LN_in backward rows remapped from the padded token row to the unpadded address; every kernel is an existing source with a text patch,
  no existing .cu changed). Outputs bit-identical to the pad / cut copies; ef2inv captured step 184.25 -> 164.85 ms (1.118x, 9 reps).
