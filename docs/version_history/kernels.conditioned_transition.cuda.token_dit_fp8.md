# kernels/conditioned_transition/cuda/token_dit_fp8.py

Measurement dates and labels moved out of the code comments.

## module

- (2026-11-17): `MIN_ROWS_PER` measured on H100, CUDA graph (docs/fp8.md).
- (2026-11-18): `MIN_ROWS_UP`: Boltz-2's up-gate block in a CUDA graph measured on H100, A = 5.
- (2026-11-19, agent E): `B200_RF3`: RoseTTAFold3's parallel non-identity block on a B200 added (docs/b200/fp8.md).
- (agent E): `B200_UP`: Boltz-2's up-gate expand on tcgen05 added.
- (2026-11-23): `MIN_ROWS_SCOPED` / `MIN_ROWS_SCOPED_RF3` from the H100 module A-B in a CUDA graph.
