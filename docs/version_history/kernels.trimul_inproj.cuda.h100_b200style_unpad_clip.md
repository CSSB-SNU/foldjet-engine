# kernels/trimul_inproj/cuda/h100_b200style_unpad_clip.py

- (2026-12-23, f1tm): frozen unpadded D256 backward K1 ``mw_b200style_k1wb_d256_dplpipe_unpad``: dplane loads and dcat stores through 3-D maps whose key extent is
  the R live keys (the dead pad keys are zero-filled on load, dropped on store), no xn emission (weight-gradient operand only). Also the forward plane
  store map ends at R columns (``h100_b200style_direct.front(clip_cols=)``). ``FJ_TM_CLIP=0`` restores the previous kernels. y / dx bit-identical at L160 / 195 / 208 / 224;
  K1wb L208 117 -> 103 us (eager profile), module (CUDA graph, alternating arms) L208 631.9 -> 620.1, L160 435.4 -> 420.9, L195 605.3 -> 600.2, L224 -> 650.7 (clip arm) us/iter.
