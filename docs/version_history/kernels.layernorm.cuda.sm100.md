# kernels/layernorm/cuda/sm100/__init__.py

Dates and run labels moved out of the code comments (the measurements themselves stay in the code).

## module

- (2026-11-17): skewed rows (`ln_skew_sm100.cuh`) added.
- (2026-11-17, part 2): the skewed kernels take fp32 rows too and the 451 / 831 / 833 token streams (`SKEW_FWD` / `SKEW_BWD`).
- (2026-11-17, round 6): `BWD_LAUNCH` backward launches measured.
- (2026-11-18, round 8): fused backward (`FUSE_K`) added; measured in docs/b200/transition.md round 8.
