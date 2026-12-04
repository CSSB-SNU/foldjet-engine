# kernels/integrations/local_dit_esm_b200.py

## module
- (2026-11-17, B200 round 3 part 4): Q / K leave the projection kernel normalised and rotated (`-DQKROPE=1`): one launch fewer. The
  q / k norm + rotary inside atom_pre_tf32's epilogue was measured slower (3072 atoms 71.7 -> 86.0 us with the silu GEMM A phase; the
  pre kernel alone 13.6 -> 18.5 us against the 2.8 us esm_qkrope32 launch).
- (2026-11-17, round 3 part 7): training routed onto the tcgen05 block (`_EsmBlock` / `_EsmBlock32`, `ROUTE_TRAINING`): the AdaLNs on
  raw scale tables (`-DRAWSC`, forward and backward), the packs in one launch (`b200_atom.esm_pack`, bf16 / master and fp32
  `_esm_train_packs32`), the q / k norm + rotary inside the projection kernel and side-stream forks (`MW_ESM_FORK`) took bf16 1024
  atoms 246 -> ~150 us (the sm_80 path 229).
- (round 3 part 10 / 11): the transposed RMSNorm kernels (`pre_rms_t`, `post_rms_t`, ...); `dh_swiglu_bwd32` in one launch, dh in TMEM.
- (round 3 part 12): fp32 inference: the pair bias as the programmatic dependent of pre32, beside it (`esm.esm_bias_early`; it ran
  serially between the table GEMM and pre32: 5.9 us at 1024 atoms, 8.2 at 2048).
