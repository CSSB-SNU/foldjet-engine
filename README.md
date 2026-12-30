# foldjet-engine

[![CI](https://github.com/CSSB-SNU/foldjet-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/CSSB-SNU/foldjet-engine/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/foldjet-engine)](https://pypi.org/project/foldjet-engine/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-green.svg)](LICENSE)

> Latest version and changes: [Releases](https://github.com/CSSB-SNU/foldjet-engine/releases) · [CHANGELOG.md](CHANGELOG.md).
> To reproduce the FoldJet bioRxiv preprint, use [foldjet-engine 1.0.2](https://github.com/CSSB-SNU/foldjet-engine/releases/tag/foldjet-engine-v1.0.2) with [FoldJet v0.1.0](https://github.com/CSSB-SNU/foldjet/releases/tag/v0.1.0).

GPU kernels for the building blocks of AlphaFold 3-style structure-prediction models: the pair stack (triangle multiplication and
attention, outer product mean, MSA pair-weighted averaging, transitions, layer norms), the token and atom diffusion transformers of
several model families, the diffusion sampler's glue, the smooth-lDDT loss, and ProteinMPNN. Each op is a PyTorch module with a
**PyTorch reference** and interchangeable backends: the engine's own hand-written **CUDA** kernels, its portable **Triton** kernels,
and two external baselines (Anthropic's released kernels, NVIDIA cuEquivariance). The repository also holds the tooling that says
what each module must serve (requirements tables), measures accuracy against a float64 gold and speed under CUDA graphs, and decides,
from human-managed version numbers, which results are current (the judge).

Formerly **miniworld-engine** (3.0.12 = foldjet-engine 1.0.0): import `foldjet_engine` directly; legacy `MINIWORLD_*`
environment names still warn and forward ([1.0.0 notes](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/release-notes/RELEASE_NOTES_1.0.0.md)) —
for the names that are still environment variables; the development switches are no longer read from the environment at all
(`foldjet_engine._switches`, [switch reference](docs/env_switches.md)).

## Install

```sh
# the prebuilt kernels match torch 2.13 / CUDA 12.9 / CPython 3.12 (needs an NVIDIA driver for CUDA 12.9, R575 or newer):
pip install "torch==2.13.*" --index-url https://download.pytorch.org/whl/cu129
pip install foldjet-engine                  # the kernels of your GPU are downloaded on first use (34-106 MB, once)
# or with them: pip install "foldjet-engine[h100]"   (a100, rtx5090, b200; all = the four, for images and offline machines)
foldjet-engine doctor                       # check GPU, prebuilt kernel wheels, headers, and ready backends
```

Python >= 3.10, PyTorch >= 2.8, Triton >= 3.3, Linux x86-64. On CPython 3.12 with torch 2.13 / CUDA 12.9 the four cards below have prebuilt
kernels and nothing compiles: one wheel per card, installed by the card's extra or fetched on first use; elsewhere a CUDA kernel is compiled on first use (needs an `nvcc`
matching torch's CUDA). Other extras: `baselines` (cuEquivariance, for the `cueq` backend), `flash` (FlashAttention-4), `dev`.
Details, offline header setup and troubleshooting: [docs/install.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/install.md).

## Supported cards

| card | key | `cuda` backend | prebuilt kernels wheel | benchmarks |
|---|---|---|---|---|
| NVIDIA H100 | `h100_sm90` | sm_90a kernels (wgmma, TMA, CUTLASS where used) | `foldjet-engine-kernels-sm90-cu129` + `-part2` (since 1.0.5; split for PyPI's 100 MiB limit) | [h100_sm90](https://github.com/CSSB-SNU/foldjet-engine/blob/main/benchmarks/h100_sm90/README.md) |
| NVIDIA A100 | `a100_sm80` | sm_80 kernels (mma.sync) | `foldjet-engine-kernels-sm80-cu129` | [a100_sm80](https://github.com/CSSB-SNU/foldjet-engine/blob/main/benchmarks/a100_sm80/README.md) |
| NVIDIA RTX 5090 | `5090_sm120` | the sm_80 kernels compiled for sm_120a | `foldjet-engine-kernels-sm120-cu129` | [5090_sm120](https://github.com/CSSB-SNU/foldjet-engine/blob/main/benchmarks/5090_sm120/README.md) |
| NVIDIA B200 | `b200_sm100` | sm_100a kernels (tcgen05, TMEM, TMA) | `foldjet-engine-kernels-sm100-cu129` + `-part2` (since 3.0.12; split for PyPI's 100 MiB limit) | — (development log: [docs/b200](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/b200/README.md)) |
| other CUDA GPUs | — | refused (`BackendUnsupported`) | — | the `triton` and `pytorch` backends run |

Every target shape of every class (the requirement tables) has a current accuracy and speed measurement on all four cards.

## Quick usage

```python
import torch
from foldjet_engine.modules import TriangleMultiplication
from foldjet_engine.modules import BackendUnsupported

ref = TriangleMultiplication(128).cuda().eval()              # backend="pytorch": the reference (same math, eager)
tri = TriangleMultiplication(128, backend="cuda").cuda().eval()
tri.load_state_dict(ref.state_dict())                        # same parameter names for every backend

pair = torch.randn(1, 256, 256, 128, device="cuda", dtype=torch.bfloat16)   # [B, L, L, d_pair]; TriMul kernels take bf16
mask = torch.ones(1, 256, dtype=torch.bool, device="cuda")   # [B, L]
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    try:
        out = tri(pair, mask)                                # the card's own kernels
    except BackendUnsupported as e:                          # other card or shape: the reason, never a silent fallback
        print(e)
        tri.set_backend("triton")                            # any CUDA card
        out = tri(pair, mask)
    print(out.shape, out.dtype)                              # [1, 256, 256, 128] bf16: pair + update
```

A model's variant comes from a selector, e.g. `TriangleMultiplication(128, model="rf3")` or `TokenDiT(model="boltz2", ...)`
builds that model's class (`TRIANGLE_MULTIPLICATION_MODELS`, `TOKEN_DIT_MODELS`; constructor arguments per class:
[docs/module_reference.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/module_reference.md)). The first call loads prebuilt kernels (or, where none is shipped, compiles them once into
`~/.cache/foldjet_engine_jit`).

Mixed precision as the models run it (`master` in the requirements): fp32 parameters, bf16 activations, forward under
`torch.autocast("cuda", torch.bfloat16)`; call `set_master_weights()` on a `MasterWeights` module after a bulk bf16 cast.

## Backends

| backend | what | accuracy rule |
|---|---|---|
| `pytorch` | the reference: the single source of truth of each op's math | the reference |
| `cuda` | the engine's hand-written kernels for the input's card | binding: GREEN = within `max(err_pytorch, fixed[dtype])` of the fp64 gold |
| `triton` | the engine's Triton kernels (no TMA), any CUDA card | binding |
| `anthropic` | Anthropic's [uplifting-biomolecular-modeling](https://github.com/anthropics/uplifting-biomolecular-modeling) release, connected as it ships (needs the release at `third_party/anthropic/upstream` or `FOLDJET_ENGINE_ANTHROPIC_ROOT`) | informational (baseline) |
| `cueq` | NVIDIA cuEquivariance 0.12 (`cuequivariance_torch`), connected as it ships | informational (baseline) |
| `engine-fp8` | opt-in: the `cuda` backend with the FP8 (e4m3) inference routes on; the default stays bf16 / fp16 ([docs/fp8.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/fp8.md)) | none: outside the judge |

A call outside a backend's range raises `BackendUnsupported` with the reason; it is never run by another backend. A kernel that fails
to build raises `KernelBuildError`; no backend you select is silently replaced. (One internal fusion is optional by design:
`PairformerBlock`'s fused sum of its parallel updates runs only where its kernel's range allows and otherwise the block's own
reference statements, with the same math; [docs/modules.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/modules.md).) Which classes have which backends: the `backends` tuple of
each class ([docs/modules.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/modules.md)).

## Modules and the models that use them

Every class is in `foldjet_engine.modules` (`ProteinMPNN`: `foldjet_engine.modules.mpnn`). The models are the ones whose constructors produce the class's requirement rows
(`source` column of [requirements_module.csv](https://github.com/CSSB-SNU/foldjet-engine/blob/main/src/foldjet_engine/requirements/requirements_module.csv)): AF3-family models built by
FoldJet, and MiniWorld. `engine-own` rows are shapes the engine keeps although no current downstream constructor builds them.

| group | classes | used by (requirement `source`) |
|---|---|---|
| triangle multiplication | `TriangleMultiplication` | AF3, Boltz-2, Chai-1, ESMFold2, IntelliFold2, OpenDDE, OpenFold3, Protenix (v1, v2), RoseTTAFold3 |
| | `TriangleMultiplicationRF3` | RoseTTAFold3 |
| | `BidirectionalTriangleMultiplication` | MiniWorld; engine-own |
| triangle attention | `TriangleAttention` | Boltz-2, OpenDDE, OpenFold3-preview2, Protenix (v1, v2) |
| | `TriangleAttentionAF3` | AF3, IntelliFold2, OpenFold3 |
| | `TriangleAttentionRF3` | RoseTTAFold3 |
| | `TriangleAttentionChai1`, `TriangleAttentionChai1Confidence` | Chai-1 |
| | `BidirectionalTriangleAttention` | engine-own |
| MSA ops | `OuterProductMean`, `MSAPairWeightedAveraging` | AF3, Boltz-2, Chai-1, ESMFold2, IntelliFold2, OpenDDE, OpenFold3, Protenix, RoseTTAFold3, MiniWorld |
| transition, norms | `Transition`, `LayerNorm` | all of the above models and MiniWorld |
| attention with pair bias | `AttentionPairBias` | AF3, Boltz-2, Chai-1, ESMFold2, IntelliFold2, OpenDDE, OpenFold3, Protenix, RoseTTAFold3, MiniWorld |
| pairformer block | `PairformerBlock` | engine-own (MiniWorld block layout) |
| token diffusion transformer | `TokenDiTProtenix` (selector `TokenDiT(model=...)`) | AF3, ESMFold2, IntelliFold2, OpenDDE, OpenFold3, Protenix, MiniWorld |
| | `TokenDiTBoltz2`, `TokenDiTRoseTTAFold3`, `TokenDiTChai1` | Boltz-2, RoseTTAFold3, Chai-1 |
| | `TokenDiTMiniWorld`, `TokenDiTMiniWorldBiasOnly` | MiniWorld |
| atom diffusion transformer | `AtomDiTOpenFold3` (selector `AtomDiT(model=...)`) | AF3, IntelliFold2, OpenFold3 |
| | `AtomDiTProtenix` | OpenDDE, Protenix |
| | `AtomDiTBoltz2`, `AtomDiTRoseTTAFold3`, `AtomDiTChai1` | Boltz-2, RoseTTAFold3, Chai-1 |
| | `AtomDiTESMFold2` | ESMFold2 |
| | `AtomDiTESMFold2Pair` | ESMFold2 (FoldJet's atom stack with the pair) |
| | `SWAAtomTransformer`, `InputFeatureEmbedder` | MiniWorld |
| diffusion sampler, loss | `AugmentNoise`, `AlignEuler`, `PoolAtoms`, `SmoothLddtLoss` | engine-own (AF3-style sampler glue and smooth-lDDT loss) |
| residual sum | `ParallelResidual` | Chai-1 (its parallel MSA and pair stages) |
| La-Proteina pair embeddings | `PairEmbedAdaLN`, `PairEmbedGeom`, `PairEmbedCA`, `TokenPairInit` | La-Proteina (NVIDIA, Apache-2.0) |
| inverse folding | `ProteinMPNN` | ProteinMPNN (Dauparas et al., Science 2022; github.com/dauparas/ProteinMPNN, MIT) |
| | `LigandMPNN` | LigandMPNN (Dauparas et al., Nature Methods 2025; github.com/dauparas/LigandMPNN, MIT) |

41 classes, 290 requirement rows. "MiniWorld" covers its confidence, diffusion and distogram models.

## Results

Per-module speed, geometric mean over each class's requirement cases of the speedup vs the `pytorch` reference (the engine's
reference implementation, eager PyTorch kernels in the same CUDA graph, TF32 allowed, not `torch.compile`d), from the speed tokens.
Each card's README has the full table, the AF3-only table and per-class L / D sweeps.

| | H100 ([summary](https://github.com/CSSB-SNU/foldjet-engine/blob/main/benchmarks/h100_sm90/README.md)) | A100 ([summary](https://github.com/CSSB-SNU/foldjet-engine/blob/main/benchmarks/a100_sm80/README.md)) |
|---|---|---|
| all classes | ![H100 summary](https://github.com/CSSB-SNU/foldjet-engine/raw/main/benchmarks/h100_sm90/summary.svg) | ![A100 summary](https://github.com/CSSB-SNU/foldjet-engine/raw/main/benchmarks/a100_sm80/summary.svg) |

A few rows (eval / train, Engine CUDA vs PyTorch; in brackets the Anthropic and cuEquivariance eval speedups vs PyTorch):

| class | H100 eval | H100 train | A100 eval | A100 train |
|---|---|---|---|---|
| TriangleMultiplication | 9.76x (4.64x, 3.39x) | 8.67x | 7.63x (5.44x, 3.74x) | 6.21x |
| TriangleAttention | 12.57x (6.53x, 3.11x) | 6.59x | 10.36x (5.49x, 3.19x) | 5.85x |
| Transition | 4.37x (2.62x, —) | 3.14x | 3.56x (2.47x, —) | 2.52x |
| AttentionPairBias | 4.54x (1.55x, 0.93x) | 3.41x | 4.33x (1.57x, 0.94x) | 2.28x |
| TokenDiTProtenix | 3.56x (1.22x, 1.02x) | 2.50x | 2.54x (1.19x, 0.84x) | 1.73x |
| AtomDiTOpenFold3 | 5.29x (1.19x, —) | 2.78x | 4.74x (1.21x, —) | 2.82x |
| PairformerBlock | 12.83x (8.24x, —) | 7.84x | 9.57x (6.92x, —) | 6.19x |

These are module-level numbers on the requirement shapes, not end-to-end model speedups. Accuracy: every engine-backend accuracy token
of both cards is in `src/foldjet_engine/judge/tokens/<card>/` (`kind: accuracy`, `light`, `err_backend`, `err_pytorch`, `tol`).

## Documentation

[docs/README.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/README.md) is the index. The main entry points:

| I want to ... | read |
|---|---|
| install, fix a build, set up headers offline, environment variables | [docs/install.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/install.md) |
| use a module, pick a backend, initialise parameters | [docs/modules.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/modules.md), [docs/module_reference.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/module_reference.md) (every class), [docs/init.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/init.md) |
| turn on FP8 | [docs/fp8.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/fp8.md) ("The `engine-fp8` backend"), [docs/fp8_training.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/fp8_training.md) |
| understand how the pieces fit | [docs/architecture.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/architecture.md) |
| add or change a kernel, prebuild, tune | [docs/kernels.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/kernels.md) |
| measure, issue judge tokens, know what must be re-measured | [docs/measure.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/measure.md), [docs/judge.md](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/judge.md) |
| see what changed in a release, or how a release is made | [docs/release-notes/](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/release-notes/README.md) |

Developing the engine (not needed to use it). On a cluster every Python step runs on a compute node: the measurers need a GPU of the card, the prebuilder and the judge
a CPU. Short form:

```sh
python -m foldjet_engine.kernels._prebuild --arch sm90a --list     # plan and what is missing (sm80, sm120a, sm100a likewise)
python -m foldjet_engine.judge --gpu h100_sm90 owed                # requirement cases without a current result
tools/slurm/cycle.sh PLAN_DIR                                       # one plan -> prebuild -> measure -> issue cycle on Slurm
tools/check.sh                                                      # the gate: ruff, pyright, CPU tests
```

## Repository layout

| path | what |
|---|---|
| `src/foldjet_engine/` | the package: `modules/` (the `BackendModule` classes), `kernels/` (kernel families, per-card integrations, build / prebuild / pretune), `requirements/` (what to serve), `measure/` (measurers, plotter), `judge/` (judge, tokens per card) |
| `src/miniworld_engine/` | the pre-1.0.0 import name: an alias of `foldjet_engine` that warns |
| `docs/` | documentation ([index](https://github.com/CSSB-SNU/foldjet-engine/blob/main/docs/README.md)); `h100/` design notes, `b200/` B200 development log, `release-notes/` |
| `benchmarks/` | generated per-card speed figures and tables, the paper's data, experiment records ([README](https://github.com/CSSB-SNU/foldjet-engine/blob/main/benchmarks/README.md)) |
| `tests/` | `cpu/` (anywhere) and `gpu/` (per card) pytest suites |
| `tools/` | the gate, the Slurm judge cycle, benchmark helpers ([README](https://github.com/CSSB-SNU/foldjet-engine/blob/main/tools/README.md)) |
| `third_party/` | pins and fetch scripts of the external baselines (upstream trees are not in git) ([README](https://github.com/CSSB-SNU/foldjet-engine/blob/main/third_party/README.md)) |
| `licenses/` | third-party licence texts and notices |

## Acknowledgements

The engine builds on other people's work:

- **Anthropic's [uplifting-biomolecular-modeling](https://github.com/anthropics/uplifting-biomolecular-modeling)** (Apache-2.0):
  the TriMul and Transition device code, the H100 TriMul driver and the `anthropic` baseline backends.
- **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** 2/3/4 (Tri Dao and contributors; BSD-3-Clause): FlashAttention-3
  helpers carried in the H100 triangle-attention kernel, and the designs the attention kernels follow (the online softmax;
  FA2's split backward; FA3's warpgroup ping-pong, scheduler barriers and intra-warpgroup GEMM/softmax overlap; FA4's ping-pong
  exponentials and lazy rescaling); FlashAttention-4 is an optional backend, and PyTorch's bundled FlashAttention-2 serves the
  B200 global attention when FlashAttention-4 is absent.
- **[Triton](https://github.com/triton-lang/triton)**'s fused-attention and layer-norm tutorials (Philippe Tillet, OpenAI; MIT): the
  portable Triton attention kernels and the Triton LayerNorm follow them.
- **[quack](https://github.com/Dao-AILab/quack)** (Dao-AILab; Apache-2.0): the persistent LayerNorm backward follows its algorithm.
- **NVIDIA [CUTLASS / CuTe](https://github.com/NVIDIA/cutlass)** (BSD-3-Clause): the GEMMs and tensor layouts of several CUDA kernels.
- **[ProteinMPNN](https://github.com/dauparas/ProteinMPNN)** (Justas Dauparas et al., Science 2022; MIT): `modules.mpnn` implements
  its model (features, encoder, decoder, decoding order) and keeps its parameter names.
- **[LigandMPNN](https://github.com/dauparas/LigandMPNN)** (Justas Dauparas et al., Nature Methods 2025; MIT): `modules.mpnn.ligand`
  implements its ligand-context model (teacher-forced scoring path) and keeps its parameter names.
- **[La-Proteina](https://github.com/NVIDIA-BioNeMo/la-proteina)** (NVIDIA; Apache-2.0): `modules.pair_embed` implements its pair
  embeddings (binned sequence separations, distances, bond angles and dihedrals).
- **[RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina)** (Institute for Protein Design, University of Washington;
  BSD-3-Clause): `modules.rfd4` implements its flow-model trunk and keeps its parameter names; the trunk restates RFD4-Proteina's
  `PairBiasAttention` (MattMcPartlon; MIT) and its OpenFold modules (AlQuraishi Laboratory and DeepMind; Apache-2.0).
- The models whose modules the engine serves, as the README's module table lists them: **AlphaFold 3** (Abramson et al., Nature
  2024) and **AlphaFold 2** (Jumper et al., Nature 2021), which defined these modules, and Protenix, Boltz-2, Chai-1, OpenFold3,
  RoseTTAFold3, ESMFold2 (whose sliding-window atom block the SWA atom transformer follows) and IntelliFold2.
- **[af3-any-model](https://github.com/sokrypton/alphafold3/tree/af3-any-model)** (Sergey Ovchinnikov and contributors; now
  [sokrypton/colabfold-jax](https://github.com/sokrypton/colabfold-jax); Apache-2.0): the per-release module variants (the
  RoseTTAFold3 and Chai-1 triangle modules, the bidirectional triangle classes) serve
  [FoldJet](https://github.com/CSSB-SNU/foldjet)'s AF3-family port, whose per-model conventions and Chai-1 reconstruction come
  from af3-any-model.
- **NVIDIA cuEquivariance**, a comparison backend.

## License

`MIT AND Apache-2.0 AND BSD-3-Clause`. The engine's own code is MIT (copyright 2026 Sanggeun Park, `LICENSE`); the code derived
from Anthropic's uplifting-biomolecular-modeling release, and any file whose header says `SPDX-License-Identifier: Apache-2.0`, is
Apache-2.0 (with Anthropic's `NOTICE`), and the FlashAttention-3 portions and the
CUTLASS-instantiated object code in the prebuilt kernels are BSD-3-Clause; the ProteinMPNN and LigandMPNN implementations and the Triton attention kernels carry the MIT notices of ProteinMPNN,
LigandMPNN and Triton's tutorial; the RFD4-Proteina trunk is BSD-3-Clause, with the MIT and Apache-2.0 notices of the upstream
modules it restates.
Details, per-file attributions and the licence texts are in
[`licenses/THIRD_PARTY_NOTICES.md`](https://github.com/CSSB-SNU/foldjet-engine/blob/main/licenses/THIRD_PARTY_NOTICES.md). The external release used by the `anthropic` backends is cloned
locally under `third_party/anthropic/upstream/` (git-ignored, not redistributed).

## Citation

A paper describing the engine is in preparation. Until then, please cite the repository:

```bibtex
@software{foldjet_engine,
  author  = {Park, Sanggeun},
  title   = {foldjet-engine: GPU kernels for AlphaFold 3-style modules},
  year    = {2026},
  version = {1.0.2},
  note    = {TODO: replace with the paper reference}
}
```
