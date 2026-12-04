# kernels/trimul_inproj/cuda/b200_train.py

History and measurements moved out of the code comments (B200). "S90", "pass N", "part N" and "round N" were labels of the
optimisation rounds that introduced a change.

## module switches

- (2026-10-30): `_front_ctas` caps measured on L128-L768 (kernel alone; b1s at B4).
- (2026-10-30): `_b7_source_groups`: 18 x 4 one direction, 12 x 8 bidirectional, measured on L128-L768 after the hand-over /
  consumer-pair changes.
- (2026-11-17, pass 2): `B1V` (unified B1 at H = 128) instead of the ring b1s.
- (2026-11-17, pass 2): `CGB_MAX_L`: plane gradient of the D64 / D128 backward in one launch up to this L, cuBLAS above.
- (2026-11-17, part 3): `B1W` (unified B1 at C = 128) up to `B1W_MAX_L`.
- (2026-11-17, part 3): `DROP_IN_FORMS`: the row-dropout scale made by the forms' launch instead of a separate ``drop_scale`` launch;
  `forms_drop_op`: one launch fewer per training call.
- (2026-11-17, part 3): `kernel_forms` ``drop``: the scale made by the forms' launch when it runs, else by ``drop_scale_op``.
- (2026-11-17): `kernel_forms`: an eval-mode no-grad call under capture is served the eager entry, so an inference graph replays no
  ``trimul_forms`` launch.
- (2026-11-17): `forms_rf3_op`: one launch for what the factor took ~7 (mask sum, casts, reciprocal, the weight product) plus an
  uncached forms launch.
- (2026-11-17, part 6): `B7M_XR`: extra CTAs sum the B1 kernel's parameter gradient partials while b7m's tiles run.
- (2026-11-17, part 6): `PHILOX_IN_FORMS`: the draw inside the forms launch instead of a torch.rand launch before it
  (`forms_philox_op`: the draw's own launch removed).
- (2026-11-17, part 6): `GRAPH_RNG_WRITER`: the RNG prologue served by one programmatic launch instead of two ordinary ones
  (``kernels/_graph_rng_sm100.cu``, shared with TriangleAttention since part 7).
- (2026-11-17, round 3 training part 4): `TRAIN_CTR_CELLS` (graph, A / B in one process, three rounds): bidirectional L128 D64 72.8 ->
  68.8 us, D128 141.0 -> 136.4; one direction L128 at 128 contracted channels (D128, D64 hidden 128) 95.3 -> 93.4 / 70.8 -> 69.3.
- (2026-11-17): `_backward_body` gradient pack: one launch, was ten copies + four elementwise launches.
- (2026-11-17): the D256+ backward keeps wide_fold_prep on the bf16 forms (Wp' = trimul_forms' wpf measured neither better nor worse
  over four input seeds at L384 / L640).
- (2026-11-17): `_kernel_leaves`: folding Wp / Wg from the fp32 masters measured no better over four input seeds at D256 L384 / D512
  L640; the casts became one ``wide_forms`` launch (was six cast launches, plus four cat / two copy launches for [W1; Wg] in every
  backward).
- (2026-11-17): custom op renamed `trimul_b200_train_bwd_g1` when the gradients became one buffer (wide_grad_pack) and the leaves gained
  the packed [W1; Wg] form; `trimul_b200_train_small_bwd_smf2`: wl_scale added (RoseTTAFold3's length factor).
- (2026-11-18, S90 part 5): `_B7_SG4` one-direction b7g source groups (graph medians of L128-L1024 at 16-22 groups; the 18 of
  2026-10-30 predates the consumer-pair stream; L128-L256 flat, L384 -1.7 %, L512 -2.1 %, L768-L1024 -1.5 to -3 %).
- (2026-11-18, S90): training k3w LN_out statistics in-kernel; `wide_colsum3` in one launch; the weight-gradient GEMMs and ln_apply on a
  side stream; the draw and its scale in the forms launch (`wide_forms_philox_op`).
- (2026-11-18, part 8): `k1wt` (training front from the fp32 masters, ``b200_sources/k1wt.cu``) before the forms launch
  (`forms_philox_gs_op` beside it); `K1WT` measured level (D64 L128 0.0555 -> 0.0553 ms, hidden 128 0.0676 -> 0.0676).
- (2026-11-18, round 3 training part 11): `TRAIN_TF`: the D64 one-direction hidden-64 L128 one-sample training forward in one cluster
  launch.
- (2026-11-18, part 12): `K1WT_AF` (k1wt after a small wait-first forms launch), `TFT_MASTER` (tft from the fp32 masters) and the
  `TFTC` chain (tft as the step's first kernel) — all measured level or slower, off.
- (2026-11-19, n1-trimul): `B1W_MAX_L` 128 -> 256: D128 L256 one-direction step 0.1931 -> 0.1848 ms (graph median, 3 rounds); L384+
  keeps the ring b1g (L384 +0.7 %).
