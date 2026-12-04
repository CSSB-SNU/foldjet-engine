# kernels/pair_embed_geom/cuda/sm100/__init__.py

## module
- (2026-11-16): the B200 build ``pair_embed_geom_sm100.cu`` (the A100 source built for sm_100a + the tcgen05 table gradient).
- (2026-11-16): CA_CPS measured (measurer timing, CUDA graph + L2 flush).
- (2026-11-17, round 3): the B200 kernels of both builders from the module's own inputs (pe_geom_sm100.cuh, pe_ln_sm100.cuh);
  GEOM_G / GEOM_CPS / LN_CPS measured.
- (2026-11-17, round 3 restart): LN_G_SMALL measured.
- (2026-11-17): ``forward`` gt 2 for int64 indices (two cast kernels fewer per training step); ``_eval_table`` made once per weight
  version; the decoder forward making the table in shared memory rejected.
