# kernels/triangle_attention/cuda/b200_triattn.py

History and measurements moved out of the code comments (B200; us unless stated). "S90", "round N", "part N" and "training tails
round N" were labels of the optimisation rounds that introduced a change; `cuda:b200_sm100 N` is the backend version.

## schedule

- (2026-09-29): per-length schedule of the attention core from a sweep of every registered L (triattn.md "Schedule per length"): two
  pair rows per forward task up to L = 384 (more tasks for the 148 SMs; -15 % at L256), four above.
- (2026-10-20): the core's forward in launches of a few samples: L640 B48 26.7 -> 25.8 ms, d_pair 256 L768 B16 29.5 -> 29.0 ms;
  training +0.5-1.7 %.
- (2026-10-29): cuBLAS 12.9's bf16 split-K kernels drop the last K % 64 rows of a long reduction on B200 for some K (`_mm32`).
- (2026-11-17): three rows (`G3`) from L = 384 on: L384 94.4 -> 90.3 us, L512 201.0 -> 193.0, L768 625 -> 583, L2048 10.90 -> 10.66 ms
  (4 heads); L128 / 256 keep two (10.3 / 32.9 vs 12.4 / 34.9).
- (2026-11-17, round 3 part 3): at L256 the three-row build wins once there are enough tasks -- 12 heads 96.0 -> 91.4 us, 8 heads
  65.0 / 65.8 (even), 2 / 4 heads 20.6 / 32.9 vs 22.7 / 34.9 (core, graph).

## training

- (2026-11-17): `DETERMINISTIC_WGRAD` on by default.
- (2026-11-17): `SIDE_STREAMS` added (parallel graph branches of the fused d_pair 128 training step).
- (2026-11-17): `_pack` drop_scale: the draw was five torch launches a step.
- (2026-11-17): `GATE_BIAST` (no tri_bwd_pre launch at L128, one sample); `BWD_PRE` (one launch instead of three).
- (2026-11-17): `TALLK_MAX_ROWS`: measurer, training, L128 d_pair 64 -5 to -7 %, d_pair 256 -1 to -4 %; at L >= 256 (+2 to +3 %) and
  d_pair >= 384 (+2 to +8 %) cuBLAS's split-K GEMMs are faster.
- (2026-11-17): one launch for every pack (tri_wpack): as torch statements ~50 us of a 140-170 us step at L128.
- (2026-11-17): the core's bias^T and zeroed dbias accumulator in the dy_s launch (head dim 32).
- (2026-11-18, training tails round 8): `L128_TRAIN` (fused training forward at L = 128); `L128_TRAIN_D128` opt-in: module step 113.8 ->
  117.8 us, the wide path's d_pair 64 rows 83.4 -> 77.5 us, 99.8 -> 92.4; `CORE_PDL`.
- (training tails round 9): `HW_SPLIT` (tri_hw_bwd), module training step (graph, d_pair 128, starting / ending): L256 294.7 -> 287.9 /
  298.0 -> 290.6 (nh 60), L384 645.0 -> 633.4 / 653.3 -> 639.9, L512 1229.8 -> 1218.4 / 1247.6 -> 1232.6 (nh 64); L640 / 768 within
  0.7 %; L128 111.6 -> 109.9-113.3.
- (training tails round 10): `WFOLD` = 2, module training step (graph, d_pair 128, off -> on): L128 113.5 -> 111.9 (starting), 114.0 ->
  112.4 (ending), L256 286.4 -> 285.2, L384 634.0 -> 632.3, L512 1213.6 -> 1212.1, L640 within noise.
- (S90 training, cuda:b200_sm100 67): `KVQ_BRANCH`, step graph, off -> on: d_pair 64 x 2 L128 77.5 -> 73.5, L256 189.7 -> 184.8, L512
  739.4 -> 722.4; 64 x 4 L128 90.4 -> 89.5, L512 1242 -> 1210; 256 x 8 L128 191.7 -> 186.9, L512 2588 -> 2534; 384 x 12 L512 4082 ->
  4019.
- (S90 training, cuda:b200_sm100 69): `DBROWS_FUSED`, step graph, off -> on: d_pair 64 x 2 L128 73.6 -> 71.2, L256 184.7 -> 178.0, L512
  722.4 -> 689.5, L768 1879 -> 1801; 64 x 4 89.6 -> 88.4 (L128), 268 -> 261 (L256), 1209 -> 1180 (L512), 3331 -> 3257 (L768, ending);
  256 x 8 187.7 -> 186.0 / 576 -> 569 / 2537 -> 2517 / 6870 -> 6809; 384 x 12 L512 4021 -> 4008.

## inference

- (2026-11-17): at L128 the 4-output front + tri_tail stay (d_pair 128 L128 eval 34.7 vs 36.7 us).
- (2026-11-18, round 3 part 7): `L128_FUSED` (tri_l128).
- (2026-11-18, round 3 part 9): `HB_INFER`: core, 4 heads: L1024 1436 -> 1386 us, L2048 10.79 -> 10.45 ms, L512 -1 %.
- (2026-11-18, round 3 part 10): `D16_INFER`; `POLY_INFER`: core, 4 heads, graph (off -> on): head dim 32 L256 31.9 -> 30.9 (4 of 16),
  L768 582 -> 561 (2), L2048 level (2); the 16-channel core (TA_D16) L256 30.8 -> 28.8 (4), L768 555 -> 529-535 (2), L2048 9502 ->
  9162-9202 (2); 6 of 16 slower everywhere.
- (2026-11-18, round 3 part 11): `D16C_INFER` (compact 16-channel heads).
- (2026-11-18, round 3 part 14): `HB64_INFER` (head-dim-64 core's HB build).
- (2026-11-19): `QS_INFER` (q pre-scaled by scale * log2 e).
- (S90): bias-only inference update at L % 128 == 0, B = 1 as three launches around a cuBLAS PV.
