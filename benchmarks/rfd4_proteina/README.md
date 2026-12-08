# RFD4-Proteina on the engine (H100)

RosettaCommons/RFD4-Proteina's flow-model training step (release recipe `configs/releases/flow/2026_10_19_hero_pretrain.yaml`) with
its trunk on engine CUDA kernels. Branch `rfd4-proteina-2` (on main 2.5.11, fe5dbb5a4). Not in any registry / requirements row, no
judge tokens: an opt-in adapter layer (`bench/rfd4_engine.py`, `bench/rfd4_tok.py`, `bench/rfd4_ae.py`, `bench/rfd4_graph.py`) that
patches the upstream modules in place; state-dict keys and parameters stay the upstream ones.

The scripts here are snapshots; they run from the scratch layout `~/miniworld-engine-scratch/rfd4-proteina/{bench,gap}` next to `wt`
and `upstream` (an upstream clone at 6805869). Every script imports `bench/_isolate.py` first (the env's editable install would load
the main checkout's `foldjet_engine` otherwise). Jobs: `bench/e2e2.sbatch`, `gap/run.sbatch` (`SCRIPT=... ARGS=...`), 1 H100, 10 min.

## Engine pieces (src/foldjet_engine/kernels)

| piece | where | what |
|---|---|---|
| TriMul pair 384 / hidden 256, one direction | `trimul_inproj/cuda/h100_b200style*.py`, `h100_sources/b200style/k3pipe.cu` | hidden != pair on the B200-style sm90 family (main serves hidden != pair only on portable Triton). K1 unified ring + one-FMA gate (`k1_uring`), fused hadamard pair write into the outgoing K1 (`pairwrite`), software-pipelined K3 (`k3pipe`), backward: k1wb dpl pipeline, warp-per-row gate / LN_in, dt GEMM + LN_out backward (`dtl`), gate backward fused into a K3 build (`GATE_FUSED`, `k3gate`: P / G not kept), masked-row tile skipping (`mskip`, adapter flag `skip_masked_rows`, exact because the adapter freezes the LN biases at 0), P / G regeneration (`REGEN_PG`, only used when the fused gate is off) |
| attention pair bias | `rfd4_pair_bias/cuda/attn_bias_tc.cu`, `attn_ops.py` | RMSNorm + projection + both masked fills in one pass (mma.sync); the two blocks between pair updates share one pass over z; the z gradient of the other consumers is added in the backward store |
| attention token side | `rfd4_token/cuda` | AdaLN / q-k norm / gates / residual row kernels, mma.sync pair-bias attention, cond-only Linears of all blocks (`CondMods`), bf16 weight cache per parameter version |
| PairTransition | `rfd4_pair_transition/cuda` | LN folded into GEMM1, dxn GEMM + LN backward (`lnb`), masked-tile skip with zeroing inside the kernels |
| frozen AE encoder | `rfd4_ae/cuda` | the 12 LayerNorm token blocks, inference only |

Fused optimizers do not bump `param._version` (the key of every weight cache): `rfd4_engine.install_fused_optimizer_hook()` (installed
by the adapters) calls the engine's `weights_changed` after a fused step.

## Numbers (B 4, N 256 with 240 real tokens, bf16-mixed, H100 80 GB, one GPU)

Training step = AE encoder + features (stand-in) + 2.05 no-grad trunk passes + 1 grad trunk pass + heads + optimizer (`bench/e2e_engine.py`):

| | step | vs release |
|---|---|---|
| release (upstream modules, per-block torch.compile, TriMul cuEquivariance 0.12) | 222.0 ms | 1.00x |
| engine | 129.5 ms | 1.72x |
| engine + CUDA graphs (`rfd4_graph.GraphedTrunk`) | 124.2 ms | 1.79x |

- Real recycle loop (`gap/loop_speed.py`: upstream `_run_trunk` verbatim, Poisson(3) recycles, AE + heads, Muon + Adam + clip + EMA):
  release 234.7 ms, engine + graphs 138.5 ms (1.69x, 2026-11-11, before the last TriMul round).
- Inference trunk pass, B 1: 2.5x (N 256, graphs) to 3.0x (N 512).
- Largest training batch at N 256 on 80 GB: release 8, engine 14 (16 with P / G not kept: `GATE_FUSED` / `REGEN_PG`).
  Gradient accumulation 8 x 2 runs at the same speed per sample as a single batch of 16 with 23 GiB less memory.
- Accuracy: whole trunk vs an fp64 gold (`gap/trunk_acc.py`): engine / upstream-bf16 error ratio worst 1.4-1.8 over 54 tensors; the
  worst ratio moves between runs because the upstream compiled bf16 path itself is not run-to-run deterministic. The engine path is.
- CUDA graphs of the real recycle loop (`gap/graph_trunk_check.py`): s / z bitwise equal to eager on every step (n_recycle 1..9,
  optimizer steps between), 539 / 540 parameter gradients bitwise, `z_cycle_norm.weight` within 2e-7 (fp32 reduction order).

## Open

- Multi-GPU DDP with the graphed trunk: not verified.
- The paper's 16,000 H200 GPU-hours imply ~352 ms per GPU step; the single-GPU step above lacks DDP communication, real featurization,
  data loading, losses, validation: on a cluster the engine's gain is estimated at ~1.4x, not 1.8x.
- No requirements rows / judge tokens; the release baseline uses cuEquivariance 0.12 (its inference TriMul segfaults at 384 / 256, so
  the release no-grad passes run the torch TriMul).
