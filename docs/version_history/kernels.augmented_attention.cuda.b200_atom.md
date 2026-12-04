# kernels/augmented_attention/cuda/b200_atom/__init__.py

Dates moved out of the code comments.

## module

- (2026-11-17): `KERNELS_VAR`: the B200 variant path's forward builds (Boltz-2 / RoseTTAFold3 / Chai-1 on
  `integrations/local_dit_b200`) added.
- (2026-11-17, round 3 part 5): `_quarters`: the fused kernels' quarter units when the quarters of every tile fit one wave.
- (2026-11-17, round 3 part 7): `KERNELS_ESM_TRAIN`: the AdaLNs with the raw scale tables (`-DRAWSC=1`) added.
- (2026-11-17): `KERNELS_FUSED32_VAR`: the B200 variant-path builds of the fused kernels added.
