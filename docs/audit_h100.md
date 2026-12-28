# H100 kernel audit (`tools/audit_h100.py`)

A read-only measurement pack for the engine's `sm_90a` kernels. It changes no kernel source, flag, version or token; its only outputs are
logs and tables. It applies three audit recipes that found multi-millisecond wins in other H100 code bases to every kernel the engine ships.

| audit | question | tool |
|---|---|---|
| ptxas | which kernels do not get the schedule they were written for? `C7510..C7520` (wgmma serialised, `warpgroup.wait` injected, ...), register spills, register count, per **instance**: the kernel name plus its template configuration (for a generated `extern "C"` entry the `using C = K1Cfg<...>` it instantiates) plus the build's `-D` defines | the prebuild with an `nvcc` shim that appends `-Xptxas -v` only |
| ncu | per kernel of one CUDA-graph replay: **excess shared-memory wavefronts** (source counters, `L1 Wavefronts Shared Excessive`: wavefronts beyond what the access sizes need, i.e. real bank conflicts), tensor / DRAM / L2 / L1 / SM throughput %, registers, grid. Low tensor **and** low DRAM / L2 = latency-bound | `ncu --profile-from-start off --graph-profiling node --section SourceCounters`, cuBLAS kernels excluded |
| nsys | idle time between the graph's own nodes inside one replay (union over streams), top gaps, and the (previous kernel -> next kernel) pairs ranked by microseconds per block: where PDL (programmatic dependent launch) or fusion would pay | `nsys --cuda-graph-trace=node`, sqlite |

Cells (L 512, `master` dtype = bf16 activations, B = 1 unless stated): `pf_eval` / `pf_train` = `PairformerBlock` (AF3 d_pair 128, hidden 128,
tri-attention hidden 32); `dit_eval` / `dit_train` = `TokenDiTMiniWorld` (d_single 768, d_pair 128, n = 2 blocks), 5 samples eval, 48 samples
train (the requirements row; `--samples` overrides). They are built with `measure.config` / `measure.speed.make_step` exactly like the judge's cases;
the profiled region is one graph replay between `cudaProfilerStart` / `Stop`.

## Run (Slurm only; never on a login node)

```sh
# one CPU job writes the sbatch templates and the nvcc shim
python tools/audit_h100.py templates --audit-dir AUDIT --worktree REPO
sbatch AUDIT/build.sbatch [--reverse | --only FAMILY ...]     # CPU, 10 min, own XDG cache, resumable; repeat until "done: ... 0 still absent"
sbatch AUDIT/ncu.sbatch CELL SLICE [N=40]                      # GPU 1x, ncu of kernels [SLICE*N, (SLICE+1)*N) of the replay
sbatch AUDIT/nsys.sbatch CELL                                  # GPU 1x, 3 replays, writes gaps_CELL.json
sbatch AUDIT/report.sbatch                                     # CPU, parses everything into AUDIT/REPORT_tables.md
```

The prebuild runs with `FOLDJET_ENGINE_HOST_CXX` / `CXX` set to the cluster's GCC 12.4 (the system `c++` does not know `-std=c++20`) and
`CUDA_HOME` pointing at a directory of symlinks to the real toolkit whose `bin/nvcc` is the shim; the shim execs the real nvcc with `-Xptxas -v`
appended and keeps each invocation's output in `AUDIT/ptxas_sm90a2/`. The content keys of the artifacts are unchanged by the shim.

## Caveats

- ncu kernel durations are inflated by kernel replay: use them for ranking. Structural metrics (conflicts, throughput %, registers) are reliable.
- nsys graph-node tracing adds some per-node overhead; a gap measured there is an upper bound of the gap in an untraced replay. The replay's event
  time (printed by `cell`) and the span of the busy intervals are both reported so the difference is visible.
- ptxas warnings are attributed by the function name in the message (`... in function 'NAME'`). One kernel name covers many builds (the TriMul `extern "C"` entries, the
  `-D` variants of the attention cores), so a profiled launch is matched to its ptxas row by name, then by the content keys of the artifacts the
  cell loaded (`loaded_CELL.json`), then by register count; builds that remain and disagree are printed as `ambiguous`, never merged. (The first
  version merged them: the 648 B spill it gave the D128 `mw_b200style_k1_direct_bal` belongs to the `K1Cfg<448,224,...>` build.)
- Bank conflicts are ranked by excess wavefronts only. The aggregate `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}` counters, printed
  as the last column for reference, also count the extra wavefronts that every 128-bit `lds` and `stmatrix` needs: kernels with 10-20 % there have
  0 excess wavefronts (`tri_wgrad_sm90`, `transition_bwd_fused`, `width_k1`, `mw_b200style_k1_direct_bal`). An excess is a cost only when the kernel is
  not bound by something else: removing it from `pair_bias_fwd_k` / `pair_bias_bwd_k` (DRAM-bound) changed no time.
- The gap census takes graph nodes only. An activity with an empty `graphNodeId` ran eagerly before the graph (the `graph_rng_scalar_write` seed writes
  of the replay prologue); the hole after it is the host's graph-launch latency, hidden when the stream has queued work. Such activities are listed
  as "left out".
- The tables rank candidates; they do not prove a kernel is slow. A kernel below 20 us is only worth basic optimisation (repository rule).
