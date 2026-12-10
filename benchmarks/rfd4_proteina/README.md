# RFD4-Proteina on the engine (H100)

RosettaCommons/RFD4-Proteina's flow-model trunk (release recipe `configs/releases/flow/2026_10_19_hero_pretrain.yaml`: pair 384,
TriMul hidden 256, 14 token blocks, 7 pair updates) on engine CUDA kernels, training and inference. Not in any registry /
requirements row, no judge tokens: an opt-in adapter layer (`bench/rfd4_engine.py`, `bench/rfd4_tok.py`, `bench/rfd4_ae.py`,
`bench/rfd4_graph.py`) that patches the upstream modules in place; state-dict keys and parameters stay the upstream ones.

Running: `run.sbatch` (1 H100, 10 min) with `SCRIPT=bench/... ARGS=...`; an upstream clone (6805869) must sit at `./upstream`
(a symlink, ignored by git). The environment is only read.

## Engine pieces (src/foldjet_engine/kernels)

| piece | where | what |
|---|---|---|
| TriMul pair 384 / hidden 256, one direction | `trimul_inproj/cuda/h100_b200style*.py`, `h100_sources/b200style/k3pipe.cu` | hidden != pair on the B200-style sm90 family: unified-ring K1, hadamard pair write inside the outgoing K1, pipelined K3, fused gate backward, masked-row tile skipping (adapter flag `skip_masked_rows`, exact because the adapter freezes the LN biases at 0) |
| attention pair bias | `rfd4_pair_bias/cuda` | RMSNorm + projection + masked fills in one pass over z, shared by the two blocks between pair updates; **fp32 logits in training (module.training), bf16 in eval** |
| attention token side | `rfd4_token/cuda` | AdaLN / q-k norm / gates / residual row kernels, pair-bias attention (bf16 or fp32 bias), cond-only Linears of all blocks; calls without autograd keep the attention residual in fp32 |
| PairTransition | `rfd4_pair_transition/cuda` | LN folded into GEMM1, dxn GEMM + LN backward, masked-tile skip |
| frozen AE encoder | `rfd4_ae/cuda` | the 12 LayerNorm token blocks, no grad |

Fused optimizers do not bump `param._version` (the key of the weight caches): `rfd4_engine.install_fused_optimizer_hook()` (installed
by the adapters) calls the engine's `weights_changed` after a fused step.

## Numbers (H100 80 GB, bf16-mixed, 2026-12-08)

Release = upstream modules, per-block torch.compile, TriMul cuEquivariance 0.12 where it runs.

Training step, B 4, N 256 (240 real):

| | release | engine + CUDA graphs | |
|---|---|---|---|
| `bench/e2e_engine.py` (AE + features + 2.05 no-grad passes + grad pass + heads + fused AdamW) | 223.7 ms | 125.3 ms (eager engine 133.6) | 1.79x |
| `gap/loop_speed.py` (upstream `_run_trunk`, Poisson recycles, Muon + Adam + clip + EMA) | 227.0 ms | 137.0 ms | 1.66x |
| its peak memory | 38.6 GiB | 20.5 GiB | |

Inference trunk pass (`bench/infer_trunk.py`):

| B x N | release (compile) | release + graph | engine + graph | vs release |
|---|---|---|---|---|
| 1 x 256 | 13.1 ms (cuEq) | 10.7 ms | 6.6 ms | 2.0x |
| 2 x 256 | 21.2 ms (torch) | 20.0 ms | 11.1 ms | 1.9x |
| 4 x 256 | 38.2 ms (torch) | 36.7 ms | 19.9 ms | 1.9x |
| 1 x 384 | 32.5 ms (torch) | 31.0 ms | 12.3 ms | 2.6x |
| 1 x 512 | 60.6 ms (torch) | 59.1 ms | 19.7 ms | 3.1x |

cuEquivariance 0.12 inference TriMul segfaults at 384 / 256 on every shape here but B1 N256, so the other release rows use upstream's
torch TriMul. Graph replays equal the eager calls bitwise.

## Accuracy vs an fp64 gold (`gap/trunk_acc.py`, whole trunk, B 1, N 256; `SEED`, `EVAL=1`)

- Inference (s), 5 seeds: engine / release rms error 0.99-1.00.
- Training (54 gradient tensors), 6 seeds: rms-error ratio median 0.94-0.98, worst tensor 1.05-1.27. Max-error ratio median
  0.93-1.02, worst tensor 1.37-1.85 (a different tensor from seed to seed).
- Real recycle loop on graphs (`gap/graph_trunk_check.py`): s / z bitwise equal to eager, 539 / 540 parameter gradients bitwise,
  `z_cycle_norm.weight` within 1.1e-7.

## Open

- Multi-GPU DDP with the graphed trunk: not verified.
- Training needs N a multiple of 128 (TriMul); the token kernels take N a multiple of 64 up to 512, the bias kernel a multiple of 128.
- The harness's features, heads and losses are stand-ins; data loading and DDP communication are not in the step.
- The engine's own RMSNorm was checked for the recycle norms: same time as upstream's compiled one, not used.
