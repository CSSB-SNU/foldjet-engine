# tools/

Developer scripts. Nothing here is part of the wheel; every Python script runs on a compute node (a GPU node for the benchmarks).

The directories below the first four are measurement rounds: each was written for one question, run by hand from its own sbatch
file, and kept for the records it produced. They are exempt from a few lint rules (`pyproject.toml`, `tools/**`), never imported
by the package, and may be deleted once their question is closed.

| path | what |
|---|---|
| `check.sh` | the repository gate: ruff, pyright and the CPU tests (`tools/check.sh`), the GPU tests (`tools/check.sh gpu`); `pixi run check` calls it |
| `slurm/cycle.sh` | one judge cycle on a Slurm cluster: plan the owed cases, prebuild, measure, issue tokens ([docs/judge.md](../docs/judge.md)) |
| `env_switches.sh` | regenerates [docs/env_switches.md](../docs/env_switches.md) from the `FOLDJET_ENGINE_*` reads under `src/`; `--check` (run by `check.sh`) fails when the page is stale |
| `module_reference.py` | regenerates [docs/module_reference.md](../docs/module_reference.md) from the classes of `foldjet_engine.modules`; `tests/cpu/test_module_reference.py` fails when the page is stale |
| `bench/` | one-off timing helpers for kernel work: `ab_cells.py` (same-process A-B timing of variants of one cell), `prof_cell.py` (per-kernel time of one cell), `cublas_kernel_names.py`, `contract_bounded_sm80.py` / `trimul_masked.py` (A100 bounded TriMul contraction), `pwa_long_bench.py` (A100 PWA past L 2048) |
| `audit_h100.py` | read-only H100 audit pack: ptxas `-v` diagnostics of the prebuild (C7512 serialisation, spills), ncu bank-conflict / throughput sweep and nsys gap census of one graph replay of PairformerBlock / TokenDiT cells ([docs/audit_h100.md](../docs/audit_h100.md)) |
| `release/repack_kernels_wheel.py` | repack a released kernels wheel under a new name / version with every payload file byte-identical and the current licence files (foldjet-engine 1.0.0 = the miniworld-engine 3.0.12 kernels, [release notes](../docs/release-notes/RELEASE_NOTES_1.0.0.md); 1.0.2 = the 1.0.0 / 1.0.1 kernels with the current licences, [release notes](../docs/release-notes/RELEASE_NOTES_1.0.2.md)) |
| `fp8_train/` | FP8 training step-time benchmarks ([docs/fp8_training.md](../docs/fp8_training.md)): `opm_step_bench.py` (OuterProductMean), `pwa_step_bench.py` + `run_pwa_step_bench.sbatch` (MSA pair-weighted averaging), `tokendit/` (token DiT; `pin.py` pins the package to a tree given by `PIN_TREE`) |
| `len64v5/` | the 64-token TriAttn bucket work (current): `ab.py` / `acc.py` (same-process A-B of the base h16 t64 core against the n64 / o64 core, accuracy vs fp64), `module_table.py` and `module_prof.py` (per-length module tables), `build*.py`, `sass.sh`, `ncu*.sh`, `opcodes.py` (SASS and profiles), with its own `cpu.sbatch` / `gpu.sbatch` |
| `len64v4/` | the previous round of the same work, kept for its records; `len64v5/` supersedes it file for file |
| `v5/` | the native 64-row PWA forward (`pwa_fwd64`) against the old padded-to-128 route: bit equality against `pwa_fwd3`, tile and pipeline tables (`tiles.py`, `table.py`, `ptxas.py`) |
| `rowpad/` | the TriMul row-padded route against the default route on H100, with `final_results.jsonl` and the judge / key sbatch files it was measured through |
| `pad_bound/` | how much of a cell's time is the padding itself: a same-process A-B over the lengths, min of per-round medians |
| `af2_pad/` | AF2-shaped padding questions: TriangleAttention at a 16-row extent (granule-16 vs padded-to-128 vs float64) and the TriMul row-pad accuracy |
| `f2tok/` | the tight-extent token artifacts (`attn_fwd_tl`, `gemm_swiglu_tl_sm90`): a CPU-node build step and the A-B / profile drivers that use it |
| `ef2_trimul/` | a module-level harness of the ef2inv trunk TriMul (frozen weights, the row-padded unpadded form, forward and backward) |
| `n2rpa/`, `k3rpa/` | ReducedPairAttention: same-process A-B of the CTA row count and accuracy against fp64 on the valid rows |

The measurers that produce judge results are not here: they are `python -m foldjet_engine.measure.<kind>` ([docs/measure.md](../docs/measure.md)).
Older commits and records name the previous locations `tools/bench_opm_fp8_train.py`, `tools/fp8_train_bench/` and `pwa_long_bench.py` (repository root).
