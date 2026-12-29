# Third-party notices

FoldJet Engine is distributed as the `foldjet-engine` source distribution and pure-Python wheel and the wheels of prebuilt kernels,
`foldjet-engine-kernels-sm90-cu129` + `-part2` (H100, `-part2` from 1.0.5) and `foldjet-engine-kernels-sm80-cu129` (A100, from 2.5.2) and `foldjet-engine-kernels-sm120-cu129` (RTX 5090, from 2.5.8) and `foldjet-engine-kernels-sm100-cu129` + `-part2` (B200, from 3.0.12). All of them carry this file, the root `LICENSE` and the
licence texts in `licenses/`. The package licence expression is `MIT AND Apache-2.0 AND BSD-3-Clause`:

- **MIT** (root `LICENSE`, Copyright (c) 2026 Sanggeun Park): FoldJet Engine's own code, unless a file says otherwise.
- **Apache-2.0**: the Anthropic-derived code below, and the parts of the RFD4-Proteina trunk restated from its OpenFold modules. A source file whose header
  carries `SPDX-License-Identifier: Apache-2.0` is distributed under the Apache License, Version 2.0 ([text](Anthropic-Apache-2.0.txt)); a file's own licence line takes
  precedence over the root MIT default.
- **BSD-3-Clause**: the FlashAttention-3 portions and the object code instantiated from NVIDIA CUTLASS / CuTe below, and the
  RFD4-Proteina trunk (below).
- **MIT (ProteinMPNN, LigandMPNN, Triton tutorial, RFD4-Proteina pair-biased attention)**: the ProteinMPNN and LigandMPNN
  implementations, the Triton attention kernels that follow the Triton fused-attention tutorial and the pair-biased attention of
  the RFD4-Proteina trunk, which carry those projects' MIT notices (below).

## Triton tutorials (MIT)

Upstream: `python/tutorials/06-fused-attention.py` of https://github.com/triton-lang/triton (Copyright 2018-2020 Philippe Tillet,
2020-2022 OpenAI; the tutorial credits the OpenAI kernel team). Licence: [`Triton-LICENSE.txt`](Triton-LICENSE.txt).

The portable Triton attention kernels follow the tutorial's structure (the forward inner loop over key blocks with an online
softmax in base 2, the backward split into a preprocessing pass and separate dK / dV and dQ kernels, its block-size names) and
carry some of its lines: `kernels/augmented_attention/triton/main.py`, `kernels/bias_only_attention/triton/main.py`,
`kernels/triangle_attention/triton/main.py`, `kernels/triangle_attention/triton/atomic.py`. The layer-norm forward and
backward-dx kernels of `kernels/layernorm/triton/main.py` follow `python/tutorials/05-layer-norm.py` of the same repository. Each
file names its tutorial in its header.

## ProteinMPNN (MIT)

Upstream: https://github.com/dauparas/ProteinMPNN (Copyright (c) 2022 Justas Dauparas; J. Dauparas et al., "Robust deep
learning-based protein sequence design using ProteinMPNN", Science 378, 49-56 (2022)). Licence:
[`ProteinMPNN-LICENSE.txt`](ProteinMPNN-LICENSE.txt).

`src/foldjet_engine/modules/mpnn/` implements the ProteinMPNN model: the backbone features and k-nearest-neighbour graph, the
message-passing encoder and decoder, the decoding-order masks, the initialisation and the output projection, and keeps
ProteinMPNN's parameter names, so the released ProteinMPNN weights load into it. The engine's kernels for it (fused CUDA / Triton
paths) are its own.

## LigandMPNN (MIT)

Upstream: https://github.com/dauparas/LigandMPNN (Copyright (c) 2024 Justas Dauparas; J. Dauparas et al., "Atomic context-conditioned
protein sequence design using LigandMPNN", Nature Methods (2025)). Licence: [`LigandMPNN-LICENSE.txt`](LigandMPNN-LICENSE.txt).

`src/foldjet_engine/modules/mpnn/ligand.py`, `ligand_share.py` and `ligand_dauparas.py` implement LigandMPNN's teacher-forced scoring
model (the ligand-atom graph and the residue <- ligand-atom message layers on the shared ProteinMPNN encoder / decoder) and keep its
parameter names, so the released LigandMPNN weights load into it. The engine's Triton kernels for it are its own.

## RFD4-Proteina (BSD-3-Clause)

Upstream: https://github.com/RosettaCommons/RFD4-Proteina (commit 6805869; Copyright (c) 2026, Institute for Protein Design, University of
Washington). Licence: [`RFD4-Proteina-LICENSE.txt`](RFD4-Proteina-LICENSE.txt).

`src/foldjet_engine/modules/rfd4.py` implements its flow-model trunk (`LocalLatentsTransformer`: pair-biased token blocks with a pair
update); the `pytorch` backend follows upstream's statements and the module keeps upstream's parameter names, so released weights load
into it. The Triton and CUDA kernels of `kernels/rfd4_*` are the engine's own.

Two upstream modules that the trunk restates carry their own licences inside RFD4-Proteina, and their notices apply to the
corresponding parts of `modules/rfd4.py`:

- `rfproteina/nn/modules/pair_bias_attn.py` (`PairBiasAttention`: the pair-biased attention of `_PairBiasAttention`, with its
  parameter names): MIT License, Copyright (c) 2022 MattMcPartlon. The MIT permission notice is reproduced below.
- `rfproteina/nn/modules/openfold_modules/` (`PairTransition`, and the parameter names of `TriangleMultiplicationOutgoing` /
  `TriangleMultiplicationIncoming` that `_PairTransition` and the state-dict mapping of `_TriangleMultiplication` keep), from OpenFold
  (https://github.com/aqlaboratory/openfold): Copyright 2021 AlQuraishi Laboratory, Copyright 2021 DeepMind Technologies Limited,
  Apache License 2.0 (text: [`Anthropic-Apache-2.0.txt`](Anthropic-Apache-2.0.txt), the same licence). The engine restates these
  modules (modified); the triangle multiplication itself runs on the engine's own `TriangleMultiplication`. `modules/rfd4.py` states
these licences and its changes in its header.

```
MIT License

Copyright (c) 2022 MattMcPartlon

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Algorithms adapted from other projects

These projects' designs are followed in the engine's own kernels; where code was carried, it is listed in the sections below.

- **FlashAttention 2/3/4** (https://github.com/Dao-AILab/flash-attention, Tri Dao and contributors, BSD-3-Clause): the online
  softmax and FA2's split backward in the Triton attention paths; FA3's ping-pong of consumer warpgroups with named
  (scheduler) barriers and its intra-warpgroup GEMM / softmax overlap in the H100 triangle-attention and augmented-attention
  kernels; FA4's ping-pong exponentials (B200 attention kernels) and lazy rescaling (augmented attention).
- **quack** (https://github.com/Dao-AILab/quack, Dao-AILab, Apache-2.0): the persistent LayerNorm backward
  (`kernels/layernorm/triton/persistent.py`) is a Triton implementation of quack's backward algorithm.
- **La-Proteina** (https://github.com/NVIDIA-BioNeMo/la-proteina, NVIDIA, Apache-2.0): `modules/pair_embed.py` implements its pair
  embeddings (binned sequence separations, distances, bond angles and signed dihedrals, in its order of operations).
- **ESMFold2** (Biohub): the sliding-window atom block of `modules/atom_dit.py` / `modules/embedder.py` follows the release's
  `SWAAtomBlock` and keeps its configuration names.
- **NVIDIA CUTLASS / CuTe** (https://github.com/NVIDIA/cutlass, BSD-3-Clause): the GEMM templates and layouts the CUTLASS-based
  kernels instantiate (listed under "Compiled kernels" below).

## colabfold-cuda (Beerware)

Upstream: https://github.com/sokrypton/colabfold-cuda, branch `opus-55-opt-h100` (Sergey Ovchinnikov and the contributors named in
[`docs/credits-colabfold-cuda.md`](../docs/credits-colabfold-cuda.md)). Licence: the Beerware licence (Revision 42) of the repository
root, [`colabfold-cuda-LICENSE.txt`](colabfold-cuda-LICENSE.txt): retain this notice. Third-party code inside colabfold-cuda keeps its own
notice (none of it is carried here).

Device code and techniques taken from colabfold-cuda are listed, per file, with the colabfold-cuda commit they were taken at, in
`docs/credits-colabfold-cuda.md`; a file that carries colabfold-cuda device code states it in its header. Nothing approximation-gated
(`--approx`), no FP8 / e4m3 path and no bit-trimming of weights or activations is carried.

## Anthropic: uplifting-biomolecular-modeling (Apache-2.0)

FoldJet Engine previously developed its own inference kernels. Anthropic's
published biomolecular modeling implementation achieved substantially better
results on the workloads we studied. Version 2 builds on that work with explicit
attribution; our contribution is its integration, measured adaptations, and
training forward/backward kernels. We do not claim the upstream inference
implementation as independent FoldJet Engine work, or universal superiority over it.

Upstream: https://github.com/anthropics/uplifting-biomolecular-modeling, revision
`f4f62fa6592ae4938d49b1757bea0cfeff9f468e` (Copyright 2026 Anthropic, PBC). Licence: [Apache-2.0](Anthropic-Apache-2.0.txt);
the upstream `NOTICE` file is carried verbatim as [`Anthropic-NOTICE`](Anthropic-NOTICE). The source hashes of the TriMul
native v5 files taken from it are in [`anthropic-trimul-native-v5-UPSTREAM.json`](anthropic-trimul-native-v5-UPSTREAM.json).
The upstream release itself is not redistributed: `third_party/anthropic/upstream/` (used only by the `anthropic` baseline
backends) is a local clone that is git-ignored and is in no sdist or wheel; `third_party/anthropic/` in the repository holds
only its pin (`UPSTREAM.json`), a source inventory and local build records.

What FoldJet Engine carries from it (all paths under `src/foldjet_engine/kernels/`; upstream paths under
`common/opt_core/opt_core/kernels/`):

| FoldJet Engine file(s) | Upstream file(s) | Changes |
|---|---|---|
| `transition/cuda/anthropic_v5/tmn_kernels.cuh`, `tmn_ptx.cuh`, `common/tmn_math.cuh` | `trimul/native/pkg/v5/csrc/` (same names) | none (byte-identical) |
| `trimul_inproj/cuda/h100_sources/upstream/csrc/tmn_kernels.cuh` | `trimul/native/pkg/v5/csrc/tmn_kernels.cuh` | modified: K1 token-mask mode, batched-sample row count (marked in the file) |
| `trimul_inproj/cuda/h100_sources/inference/tmn_kernels.cuh`, `tmn_k3_wide.cuh`, `tmn_sm90_unit.cuh`, `common/tmn_math.cuh` | `trimul/native/pkg/v5/csrc/` (same names) | modified: batched samples, schedules and instantiation lists of the packaged H100 inference (header line in each file) |
| `trimul_inproj/cuda/_h100_launch.py`, `_h100_driver.py`, `_h100_manifest.py`, `_h100_infer_kernel.py` | `trimul/native/pkg/v5/python/trimul_native/launch.py`, `_driver.py`, `manifest.py`, `kernel.py` | modified: adapted to the engine's build cache, prebuilt bundle and launch paths (header line in each file) |
| `triangle_attention/cuda/fa3_utils.h` | `triattn/triattn_native/pkg/v11/triattn_pkg/cuda/csrc/fa3_utils.h` | none (byte-identical; itself trimmed FlashAttention-3 source, see below) |
| `integrations/opm_train.py` (the fused Triton prologue, marked in the file) | `common/opt_core/opt_core/ops/msa_opm/__init__.py` (full path) | modified: the LayerNorm statistics are kept for the backward |

Further FoldJet Engine sources build on these device primitives (they include `tmn_ptx.cuh` / `tmn_kernels.cuh` / `tmn_math.cuh`,
or restate parts of them): the H100 TriMul kernels under `trimul_inproj/cuda/h100_sources/`, the sm_90a Transition kernels
under `transition/cuda/`, the RFD4-Proteina PairTransition kernels under `rfd4_pair_transition/cuda/` (adapted from the wide
Transition kernel `ln_swiglu_gemm.cu`), and other kernel families that include the `anthropic_v5` headers (among them the augmented-attention
kernels and the B200 TriMul kernels). The Python modules of `trimul_inproj/cuda/` that patch `tmn_kernels.cuh` text into their build
sources (`h100_native.py`, `h100_single_forward.py`, `h100_wide_inference.py`, `h100_uni_wide_inference.py`, `h100_wide_training.py`, `h100_b200style.py` and
`h100_b200style_{dpl_pipeline,emitxn_tma,k1_prefetch,k1_uring,mskip,pairwrite}.py`) carry modified fragments of it.
Those that copy or restate upstream code carry the `SPDX-License-Identifier: Apache-2.0` line; whether or not a file carries it, the parts of these sources that come from the Anthropic release are Apache-2.0 under
this notice. Original notices in source files remain in place.

Files that carry colabfold-cuda device code, with the upstream commit each was taken at:

| engine file | upstream file : symbols | commit |
|---|---|---|
| `kernels/conditioned_transition/cuda/denoisegemm_bf16_cf.cuh` | `af3/src/denoisegemm90.cuh`: `f16ZeroY1WgK`, `f16ZeroY192x96K`, `f16Tile192_3WgWsPersistK` (re-instantiated in bf16, f16-accumulate arms removed), the mbarrier / TMA / wgmma helpers and the wgmma atoms n96 / n128 / n192 | 147b299c2480468cd6f58784368d408c1cdc2853 |
| `kernels/integrations/csrc/opm_fused_cf.cuh` | `af3/src/opm16fused90.cuh`: `opm16FusedK` and its barrier / TMA / wgmma helpers (bf16 operands, this engine's operand layout, divisor and residual) | 147b299c2480468cd6f58784368d408c1cdc2853 |
| `kernels/integrations/csrc/opm_fused_cf3wg.cuh` (experimental, opt-in) | `af3/src/opm16fused90.cuh`: `opm16Fused3WgK` (fp16 first product, this engine's operand layout, divisor and residual) | 147b299c2480468cd6f58784368d408c1cdc2853 |
| `kernels/triangle_attention/cuda/h100_sources/triattn_stream_cf.cuh` | `af3/src/flash90.cuh`: `streamRows16_4x3K` (exact branch, fp32 P V sums), `PVAcc<false>`, `fillTailBal`, `tailBalItem`, the mbarrier / TMA / wgmma helpers | 147b299c2480468cd6f58784368d408c1cdc2853 |
| `kernels/triangle_attention/cuda/h100_sources/triattn_short_cf.cuh` | `af3/src/flash90.cuh`: `flash90K` as instantiated by `shortBias200` (exact branch), `RBLay`, `mmaS` | 147b299c2480468cd6f58784368d408c1cdc2853 |
| `kernels/pair_block/cuda/trimul_tail_front_sm90_cf.cu` | `af3/src/tout90.cuh`: `toutGin90K` (plain 16-bit form, bf16 pair and planes) | 147b299c2480468cd6f58784368d408c1cdc2853 |
| `kernels/pair_block/cuda/tail_front_sm90_cf.cu` | `af3/src/goutggin90.cuh`: `goutgGin90K` (plain 16-bit form, fp32 accumulation) | 147b299c2480468cd6f58784368d408c1cdc2853 |
| `kernels/pair_block/cuda/tail_transition_sm90_cf.cu` | `af3/src/gout90.cuh`: `goutTrans3F16K` (fp32 instead of fp16 accumulation, two consumer warpgroups) | 147b299c2480468cd6f58784368d408c1cdc2853 |
| `kernels/pair_block/cuda/cf_helpers.cuh` | `af3/src/trans90.cuh`: `tr90`; `af3/src/zstream.cuh`: `zs`; the product chains and tile load / store of `tout90.cuh`, `goutggin90.cuh`, `gout90.cuh` | 147b299c2480468cd6f58784368d408c1cdc2853 |

The contributors of those files are listed in [`docs/credits-colabfold-cuda.md`](../docs/credits-colabfold-cuda.md).

## Compiled kernels in the `foldjet-engine-kernels-*` wheels

Each kernels wheel (`foldjet_engine/_prebuilt/`; docs/install.md, "Prebuilt kernels vs JIT") carries torch extensions and cubins
compiled by nvcc from this repository's CUDA sources. No library is bundled. Besides the MIT and Anthropic Apache-2.0 code
above, the binaries contain object code compiled from:

- **NVIDIA CUTLASS / CuTe 4.2** headers (BSD-3-Clause, Copyright (c) 2017 - 2025 NVIDIA CORPORATION & AFFILIATES): the H100
  triangle-attention front kernel (`triangle_attention/cuda/h100_sources/front_fused3_sm90.cu`, via `fa3_utils.h`; prebuilt
  `triattn_h100_front3_sm90_v1`) includes `cute/` / `cutlass/` (built with `CUTLASS_PATH`); the A100 outer-product-mean GEMM
  (`outer_product_mean/cuda/sm80/ogemm_cutlass.cu`), the RTX 5090 batched GEMM (`pair_weighted_averaging/cuda/sm80/gemm_sm120.cu`)
  and the A100 TriMul contraction (`trimul_inproj/cuda/sm80/contract_bounded.cu`) do as well when built. Licence:
  [`CUTLASS-LICENSE.txt`](CUTLASS-LICENSE.txt).
  The CUTLASS headers themselves are not shipped. CUTLASS pulls in NVIDIA CCCL (libcu++) headers from the CUDA toolkit
  (Apache-2.0 WITH LLVM-exception, whose exception covers portions embedded in object code).
- **FlashAttention-3** helpers (`hopper/utils.h`, `hopper/softmax.h`; BSD-3-Clause, Copyright (c) 2022, the respective
  contributors, as shown by the AUTHORS file; the carried portions Copyright (c) 2024, Tri Dao), trimmed in
  `triangle_attention/cuda/fa3_utils.h` (taken from the Anthropic release, the BSD-3-Clause notice kept at the top of the
  file) and compiled into `triattn_h100_front3_sm90_v1`. Licence: [`FlashAttention-LICENSE.txt`](FlashAttention-LICENSE.txt).
- **NVIDIA CUDA Toolkit** headers (`cuda.h`, `cuda_runtime.h`, `cuda_bf16.h`, `cuda_fp16.h`, cooperative groups,
  `cuda_pipeline.h`, `curand_kernel.h`, ...) and the device code nvcc generates from them, which the CUDA Toolkit EULA
  (https://docs.nvidia.com/cuda/eula/) allows to be distributed as part of an application. The extensions link the CUDA
  runtime, cuBLAS / cuBLASLt and libtorch dynamically (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`,
  `libtorch*.so`, `libc10*.so`); the wheel carries none of those libraries (they come with torch).
- **PyTorch** C++ extension headers (BSD-3-Clause, https://github.com/pytorch/pytorch/blob/main/LICENSE): every torch
  extension is compiled against them; libtorch is not bundled.

## Runtime dependencies and optional extras (installed, not redistributed)

These are installed by pip from their own distributions under their own terms; no file of them is copied into this
package. Required: torch (BSD-3-Clause and others), triton (MIT), einops (MIT), jaxtyping (MIT), numpy (BSD-3-Clause and
others), scipy (BSD-3-Clause), pydantic (MIT), pyyaml (MIT), and `cuda-bindings` (NVIDIA Software License, not an
open-source licence; used to call the CUDA driver API). Optional extras: `baselines` installs `cuequivariance-torch`
(Apache-2.0), which needs NVIDIA's `cuequivariance-ops-torch-*` binary packages (proprietary: NVIDIA's licence agreement for its math-library SDKs) and, in a
repository checkout, a fork of Hugging Face transformers (Apache-2.0) for the `anthropic` baseline; `flash` installs
`flash-attn-4` (BSD-3-Clause). The `anthropic` and `cueq` backends only connect to those external packages / the local
Anthropic clone.

## Model weights and data

No model weights, checkpoints, structures (PDB / mmCIF), alignments (MSA / A3M) or other datasets are distributed in the
repository, the sdist or the wheels. Benchmark tables and plots under `benchmarks/` (repository only) are FoldJet Engine
measurements.

## AlphaProtein Novo (Apache-2.0)

Upstream: https://github.com/google-deepmind/alphaprotein-novo (Copyright 2026 Google LLC; "Designing enzymes for new-to-nature chemistry and non-natural substrates with AlphaProtein
Novo", bioRxiv 10.64898/2026.10.01.756017). `src/foldjet_engine/modules/apnovo/` is a PyTorch re-implementation of its denoiser with the upstream Flax parameter names. The generator
parameters (`generator.bin.zst`) are not part of any distribution of this project: the user obtains them from Google under the AlphaProtein Novo Generator Model Parameters Terms of Use
(non-commercial use by non-commercial organizations only; the parameters must not be shared) and FoldJet prints those terms on every run and requires `--accept-terms`.

## ESM-IF1 (MIT)

Upstream: https://github.com/facebookresearch/esm (Copyright (c) Meta Platforms, Inc. and affiliates; Hsu et al., "Learning inverse folding
from millions of predicted structures", ICML 2022), whose GVP code adapts drorlab/gvp-pytorch and jingraham/neurips19-graph-protein-design
(both MIT). `src/foldjet_engine/modules/esm_if1/` is a re-implementation of its GVP-Transformer with the upstream parameter names. The
released weights (`esm_if1_gvp4_t16_142M_UR50.pt`) are not part of any distribution of this project: the user downloads them from Meta.

## ESM3 open small (reference for five trunk operations)

Upstream: https://github.com/evolutionaryscale/esm (now maintained as Biohub/esm; MIT licence, "Copyright 2026 Chan Zuckerberg Biohub, Inc." per its `LICENSE.md` at v3.5.1; ESM3, Hayes et al., Science 2025). `src/foldjet_engine/modules/esm3.py` and
`src/foldjet_engine/kernels/esm3_trunk/` implement, from the published architecture, five operations of the ESM3 trunk block (the rotary
embedding of the query and the key in the half-split layout, the SwiGLU gate `silu(gate) * up`, the attention core of the geometric attention, the LayerNorms of the query and the key fused with their rotary embedding, and the scaled residual add fused with the LayerNorm after it) as engine modules and CUDA kernels; no source
file and no weight of ESM3 is part of any distribution of this project. The released weights (`esm3_sm_open_v1.pth` and the VQ-VAE / function-decoder
files) are obtained by the user from https://huggingface.co/biohub/esm3-sm-open-v1, whose model card states an MIT licence (earlier revisions of that repository were gated under the EvolutionaryScale "Cambrian Non-Commercial License Agreement"; the user must check the terms of the copy they hold). FoldJet prints these terms on every run.
