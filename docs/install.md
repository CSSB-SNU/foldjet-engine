# Installing foldjet-engine

## Requirements

| | |
|---|---|
| OS / CPU | Linux x86_64 |
| Python | >= 3.10 (the prebuilt kernels: CPython 3.12 only) |
| PyTorch | >= 2.8 with CUDA 12.x (the prebuilt kernels: torch 2.13 + CUDA 12.9, i.e. the `cu129` wheel) |
| GPU | H100 (sm_90a), A100 (sm_80), RTX 5090 (sm_120a), B200 (sm_100a): CUDA kernels (prebuilt wheels for CPython 3.12 / torch 2.13 cu129, else JIT-built on first use) and Triton backends. Other GPUs: Triton / PyTorch backends only |
| NVIDIA driver | one that runs your torch build's CUDA; for the prebuilt kernels (CUDA 12.9) R575 or newer |
| To JIT-build kernels | a CUDA toolkit whose release matches `torch.version.cuda` (`nvcc`), a host `g++` 9 - 13 (nvcc 12.x cannot parse GCC 14's libstdc++; `ninja` comes with the install); network access once (or the alternatives below) for the CUTLASS / MathDx headers |

The PyTorch backend of every module (the reference) needs only torch.

## Install

```sh
pip install foldjet-engine                      # from PyPI; the kernels of your GPU are downloaded on first use
pip install "foldjet-engine[rtx5090]"           # ... or installed with it: h100, a100, rtx5090, b200, or all
pip install .                                    # from a checkout
```

The PyPI default torch wheel may target a newer CUDA than your driver supports; take torch from the matching PyTorch index, e.g.

```sh
pip install --extra-index-url https://download.pytorch.org/whl/cu129 foldjet-engine
```

Extras: `baselines` (cuEquivariance, for the external comparison backend `cueq`; the `anthropic` backend needs Anthropic's release
checked out at `third_party/anthropic/upstream` or `FOLDJET_ENGINE_ANTHROPIC_ROOT`), `flash` (FlashAttention-4, the global-attention
path of the SWA atom transformer's `cuda` backend; a prerelease: `pip install --pre flash-attn-4`), `dev` (ruff, pyright, matplotlib).
Anthropic's esmfold2 kit also needs a transformers fork, which PyPI metadata cannot carry (a git dependency); pip users install it
by hand: `pip install "transformers @ git+https://github.com/huggingface/transformers.git@ef32577f55da19a4989cd7b22e004dc43a4998cb"`
(the pixi environment pins it already).

Developers of the repository use the pixi environment in `pyproject.toml` (`pixi install`, then `pixi run fix-te-cu12`).

## Prebuilt kernels vs JIT

Every hand-written CUDA artifact is identified by a content key (its sources and the headers they reach, the flags, torch / CUDA /
Python versions, the CUTLASS / MathDx release; `kernels/_codegraph.py`). An artifact is looked up, in order, in

1. `foldjet_engine/_prebuilt/` -- filled by the kernels wheels, when installed: `foldjet-engine-kernels-sm90-cu129` + `-sm90-cu129-part2` (extra `h100`; split in two since 1.0.5),
   `-sm80-cu129` (`a100`), `-sm120-cu129` (`rtx5090`), `-sm100-cu129` + `-sm100-cu129-part2` (`b200`; split in two for PyPI's 100 MiB
   per-file limit), or all of them with `all`. They hold the builds for CPython 3.12 / torch 2.13 / CUDA 12.9 (one directory,
   content-keyed paths: no per-arch subdirectory). Before 1.0.0 these wheels were `miniworld-engine-kernels-*`.
2. the kernels fetched on first use, `$XDG_CACHE_HOME/foldjet_engine_kernels/<version>/<arch>/` (default `~/.cache/...`;
   `FOLDJET_ENGINE_KERNEL_CACHE` moves it). When an artifact is found nowhere, the wheel of the current GPU is not installed and the
   platform is the one above, the engine downloads that wheel from PyPI (A100 39 MB, RTX 5090 36 MB, H100 109 MB, B200 106 MB), checks
   its SHA-256 against the value pinned in `kernels/_kernel_wheels.py` and unpacks it there, once per machine and cache. Another CUDA
   GPU takes the A100 wheel for the few architecture-independent kernels. `FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD=1` turns this off. A
   download that is off or fails (no network) prints the extra to install and is not retried in that process; kernels then compile
   locally if a CUDA toolkit is present, and otherwise the call raises `KernelBuildError` naming the extra.
3. the JIT cache, `$XDG_CACHE_HOME/foldjet_engine_jit` (default `~/.cache/foldjet_engine_jit`; an existing pre-1.0.0 `miniworld_engine_jit` cache keeps being used
   while the new one does not exist).

A key found in none of them is compiled on first use into the JIT cache, under a file lock (one process builds, the others wait). Each build
prints one line when it starts and one when it ends (`[foldjet-engine build] ...`); a run that prints nothing reused every artifact.
A build failure raises `KernelBuildError` (`from foldjet_engine.modules import KernelBuildError`, like `BackendUnsupported`); nothing falls back to another backend silently.

What that means in practice:

- **H100, A100, RTX 5090 or B200, CPython 3.12, torch 2.13 cu129**: everything the requirement lists need is prebuilt; nothing compiles, no toolkit or headers
  needed.
- **These cards with another Python / torch / CUDA version**: the keys differ, so the CUDA kernels JIT-build on first use (minutes per
  family; once per machine and cache). Needs the build requirements above.

Prebuild ahead of time (a CPU node is enough, no GPU): `python -m foldjet_engine.kernels._prebuild --arch sm90a` (or `sm80`, `sm120a`, `sm100a`),
`--list` to see the plan and what is missing. Triton kernels compile in seconds on first use and are cached by Triton.

## CUTLASS and MathDx headers

Some CUDA kernels compile against CUTLASS v4.2.0 / CuTe (the H100 TriangleAttention front, the A100 OuterProductMean GEMM and
AugmentedAttention, ...); MathDx (cuBLASDx) headers are resolved the same way for builds that include them. Only a build needs them.
Where the headers are taken from, first hit wins (`kernels/_headers.py`):

| | CUTLASS | MathDx |
|---|---|---|
| 1. environment | `CUTLASS_PATH` = a CUTLASS checkout (`$CUTLASS_PATH/include/cute/tensor.hpp`) | `FOLDJET_ENGINE_MATHDX_HOME`, `MATHDX_HOME` or `NVIDIA_MATHDX_HOME` = a mathdx root (`include/cublasdx.hpp`) |
| 2. installed distribution | `nvidia-cutlass==4.2.0.0` (its `cutlass_library/source/include`) | `nvidia-mathdx` (`nvidia/mathdx`) |
| 3. header cache | `<cache>/cutlass-4.2.0.0` | `<cache>/mathdx-25.6.0` |

`<cache>` is `$FOLDJET_ENGINE_HEADER_CACHE`, else `$XDG_CACHE_HOME/foldjet_engine_headers` (default
`~/.cache/foldjet_engine_headers`). When a build needs headers that none of the three provides, the pinned wheel is downloaded from
PyPI (`nvidia-cutlass` 4.2.0.0: 6.4 MB; `nvidia-mathdx` 25.6.0: 23 MB), its SHA-256 checked against the value pinned in
`_headers.py`, and only the header tree unpacked into the cache. The `nvidia-cutlass` 4.2.0.0 wheel carries the complete `include/` tree
of the CUTLASS v4.2.0 release, file for file identical to the v4.2.0 git tag the prebuilt kernels are built with.

The headers are not a pip dependency on purpose: most installs (prebuilt kernels) never read them, and `nvidia-cutlass` depends on
`cuda-python`, whose current release pulls `cuda-bindings` 13 and the CUDA 13 runtime wheels into the environment.

The artifact keys do not depend on where the headers come from (an include directory is keyed by its library version), so a checkout,
the installed wheel and the cache give the same keys -- and the same prebuilt artifacts are found. A `CUTLASS_PATH` to another CUTLASS
release is honoured for builds; a prebuilt artifact of the pinned release is still used when present.

Machines without network access (e.g. offline cluster compute nodes), any one of:

```sh
python -m foldjet_engine.kernels._headers fetch            # on a node with network access, into a cache the build nodes share
pip download --no-deps nvidia-cutlass==4.2.0.0 -d wheels/    # elsewhere; then, on the offline machine:
python -m foldjet_engine.kernels._headers fetch cutlass --wheel wheels/nvidia_cutlass-4.2.0.0-py3-none-any.whl
pip install --no-deps nvidia-cutlass==4.2.0.0 nvidia-mathdx==25.6.0   # into the environment (no cuda-python pulled in)
export CUTLASS_PATH=/path/to/cutlass-v4.2.0                  # or point at a checkout
```

`foldjet-engine doctor` (or `python -m foldjet_engine.doctor`) checks the detected GPU, prebuilt kernel wheels, JIT toolchain,
and available backends; `foldjet-engine headers` prints what CUTLASS / MathDx headers are found (`--fetch` downloads them into
the local header cache), and `foldjet-engine wheels` lists every prebuilt bundle and its install/cache state.
`FOLDJET_ENGINE_NO_DOWNLOAD=1` forbids the download (a build that needs missing headers then fails with the options above).

## Environment variables

| variable | effect |
|---|---|
| `CUTLASS_PATH` | CUTLASS checkout for builds (overrides the pinned headers) |
| `FOLDJET_ENGINE_MATHDX_HOME` / `MATHDX_HOME` / `NVIDIA_MATHDX_HOME` | mathdx root for builds |
| `FOLDJET_ENGINE_HEADER_CACHE` | where fetched headers are kept |
| `FOLDJET_ENGINE_KERNEL_CACHE` | where kernels fetched on first use are kept |
| `FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD` | `1`: never download the prebuilt kernels |
| `FOLDJET_ENGINE_NO_DOWNLOAD` | `1`: never download anything (headers and prebuilt kernels) |
| `XDG_CACHE_HOME` | base of the JIT cache (`foldjet_engine_jit`) and the header cache; a cache under the pre-1.0.0 names (`miniworld_engine_jit`, `miniworld_engine_headers`) keeps being used while the new one does not exist |
| `CUDA_HOME` / `CUDA_PATH` | CUDA toolkit for builds (an `nvcc` in the Python environment's `bin/` is preferred, then this, then `PATH`, then `/usr/local/cuda*`; the one matching `torch.version.cuda` wins) |
| `FOLDJET_ENGINE_HOST_CXX` | host compiler for nvcc (default: the first `g++` that compiles a CUDA probe) |

The per-card kernel routes, tiles, thresholds and experiment toggles (about 370) are **not** environment variables: they are development
switches of `foldjet_engine._switches` (set in the process, `pytest --switch NAME=VALUE`), listed in [env_switches.md](env_switches.md).
None is needed to use the engine; only the FP8 / logit-precision names (`FOLDJET_ENGINE_FP8`, `FOLDJET_ENGINE_*_FP8`,
`FOLDJET_ENGINE_BIAS_LOGITS`) are a user interface and are still read from the environment.

## Troubleshooting

- **`CutlassMissing: ... is not prebuilt, and the pinned headers could not be fetched`**: no network on this machine. Use one of the
  offline options above.
- **`cuBLASDx headers not found`**: as above, for `mathdx`.
- **Every first call compiles on a supported card**: the prebuilt kernels are absent or do not match. Look for a `[foldjet-engine]` line
  saying why they were not fetched, or install them (`pip install "foldjet-engine[h100]"`; a100 / rtx5090 / b200 likewise). Check
  `torch.__version__` (2.13), `torch.version.cuda` (12.9) and the Python version (CPython 3.12).
  `python -m foldjet_engine.kernels._prebuild --arch sm90a --list` shows `have` / `todo` per artifact of the installed wheels.
- **`nvcc fatal: Unsupported gpu architecture`** or a toolkit mismatch: set `CUDA_HOME` to a toolkit of the same release as
  `torch.version.cuda`.
- **Host-compiler parse errors in libstdc++ headers** (`__is_array`, `0.0bf16`): GCC 14 with nvcc 12.x; install GCC <= 13 and/or set
  `FOLDJET_ENGINE_HOST_CXX`.
- **`ImportError: ... libstdc++.so.6: version 'CXXABI_1.3.15' not found`** (or `GLIBCXX_...`) when a kernel loads: an older system
  `libstdc++` (e.g. a cluster GCC module on `LD_LIBRARY_PATH`) shadows the Python environment's, which the kernels are built and
  shipped against. Put the environment's `lib/` first (`export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH` for pixi / conda);
  a GCC module is needed only as `nvcc`'s host compiler (`FOLDJET_ENGINE_HOST_CXX`), not at run time.
- **A build seems to hang**: another process holds the build lock of the same artifact (the waiter prints a line a minute). A killed
  build leaves no lock behind.
- **`CUDA driver version is insufficient`**: the torch build or the prebuilt kernels need a newer driver; install a torch wheel for your
  driver's CUDA (`--extra-index-url https://download.pytorch.org/whl/cu1xx`) -- the CUDA kernels then JIT-build for it.
