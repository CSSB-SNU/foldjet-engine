# kernels/augmented_attention/cuda/b200_atom_local/__init__.py

History moved out of the code comments.

## module

- (2026-11-23): slide.cuh: the TAIL (the query windows of padding atoms, which read the last 128 real keys) moved onto the tensor
  cores in groups of 4 windows (slide_ngroups); before: CUDA cores in the one group-1 CTA per head, ~114 ms dQ + dK / dV at
  N = 4096, 2,048 real atoms, 48 samples.
- (2026-11-17): `_load_pdl_fwd`: `local_attn_fwd` built `-DLATTN_PDL` and launched as a programmatic dependent (the B200 variant
  path) added.
