# Contributing to foldjet-engine

Thanks for your interest in contributing to `foldjet-engine`!

## Development setup

```bash
git clone https://github.com/CSSB-SNU/foldjet-engine.git
cd foldjet-engine
pixi install
```

See [docs/architecture.md](docs/architecture.md) and [docs/install.md](docs/install.md) for layout and build instructions.

## Before opening a pull request

Run the repository verification gate (on a compute node if working on a Slurm cluster):

```bash
bash tools/check.sh          # ruff, docs/env_switches.md freshness, pyright report, CPU tests
bash tools/check.sh gpu      # GPU accuracy & backend tests (requires an NVIDIA GPU)
```

- **Do not add `src/foldjet_engine/__init__.py`**: `foldjet_engine` must remain a namespace package so prebuilt kernel wheel extras (`[h100]`, `[a100]`, `[rtx5090]`, `[b200]`) install cleanly into `foldjet_engine/_prebuilt/`.
- Every CUDA/Triton kernel must pass accuracy verification against the float64/float32 reference oracle and `compute-sanitizer` checks before benchmarking.
