# foldjet-engine 1.0.3

A100 inference speed (atom / token DiT sampler, triangle attention), the ProteinMPNN / LigandMPNN Triton backends and training, and
the RFD4-Proteina trunk, on top of 1.0.2. Base: `foldjet-engine-v1.0.2` (`63e4ffc42`), 71 commits. All five kernels wheels are
1.0.3: the artifacts whose sources changed are rebuilt, every other prebuilt kernel keeps its 1.0.2 bytes.

## What changed

### A100 (sm_80) inference speed

- **Atom DiT per-fold tables hoisted out of the sampler steps** (OpenFold3 / AF3 / IntelliFold2 slid windows; no kernel change):
  window geometry, every block's pair biases, the AdaLN tables and the transition's stacked weight are made once per fold, not at
  every step. FoldJet 5I28 (OpenFold3, A100 80GB, 5 samples): x4 3.714 -> 3.419 s per seed, x8 10.79 -> 10.22 s; scores
  identical to 1.0.2.
- **`kernels.shared_forms`**: one home for card-independent host forms (packed / cast weights, tables) built once per weight version;
  used by the atom path, TriMul sm80 packing, the bias-only TriAttn weights, the H100 PWA native forms and the RF3 kq stack.
- **Fused GEMM epilogues** (`conditioned_transition/cuda/gemm_epi_sm80`, new): the token DiT / ConditionedTransition SwiGLU
  expand, `to_out` and the squeeze with the gated residual, and in the bf16 atom block the expand + GLU and squeeze + residual,
  each as one GEMM. Per sampler step, the blocks' AdaLN tables and gate logits come from two GEMMs over the packed weights.
- **Sigmoid / SiLU as `ex2 + rcp` (`__fdividef`)** in the row, epilogue and attention-gate passes on sm_80 / sm_90 / sm_120.
  The engine builds do not pass `--use_fast_math`, so `1 / (1 + exp(-v))` compiled to an IEEE division (the AdaLN epilogue row pass
  12.2 -> 6.3 us at M 2560, d 768). Accuracy against fp64 unchanged (bf16 rounding level). **The B200 (sm_100) keeps the exact
  division**: every changed line sits under `__CUDA_ARCH__ >= 1000 && < 1200` with the old statement, so the B200 kernels compute
  what they did in 1.0.2 and its judge tokens carry.
- **Attention tiles**: the token DiT's pgate attention core takes 64-key tiles on the A100 (50.8 -> 46.0 us at 5 x 16 heads,
  L 512); the atom window attention forward uses one K | V stage (two blocks per SM).
- **TriangleAttention fix-list recomputation** at two CTAs per SM on the A100 (x8 trunk 137 -> 110 ms per seed, the same bits).
- FoldJet 5I28 (A100, bf16, CUDA graphs): x4 3.319 -> 3.161 s per seed, sampler call x4 1968 -> 1857 ms, x8 4329 -> 4123 ms;
  ranking / pLDDT unchanged on 100 / 30 seeds.

### New modules and backends (merged from the design branch)

- **ProteinMPNN / LigandMPNN**: Triton backends for inference and training (fused message / node / edge / decoder / output
  kernels, KNN, losses), RTX 5090 and RTX A5000 launch tables, released-weight loaders (`modules/mpnn`). Triton only: there is no
  CUDA backend for this family.
- **RFD4-Proteina**: `RFD4Trunk` and its PairTransition / pair-bias / token / autoencoder parts with pytorch, triton and H100 cuda
  backends (`modules/rfd4.py`).
- **TriMul on the RTX 5090**: plane GEMM tiles for 64 / 128 / 384 / 512 channels at the 32-step lengths (256 leaves cuBLAS).
- **`capture.mutable_weights()`** for CUDA graphs of training steps.
- **Licence correction**: AlphaFold 3 derived code is Apache-2.0 from v3.0.3 (`LICENCE-CORRECTIONS.md`).
- **Licence notices** for the merged code: LigandMPNN (MIT, `licenses/LigandMPNN-LICENSE.txt`) and RFD4-Proteina (BSD-3-Clause,
  `licenses/RFD4-Proteina-LICENSE.txt`, with the MIT notice of its `PairBiasAttention` (MattMcPartlon) and the Apache-2.0 OpenFold
  modules the trunk restates), in `THIRD_PARTY_NOTICES.md`, the README and every distribution (engine and kernels wheels, sdist).
  Sources that carry modified Anthropic code now say so in an `SPDX-License-Identifier: Apache-2.0` header: the TriMul Python
  modules that patch `tmn_kernels.cuh` text (`trimul_inproj/cuda/h100_*.py`) and the RFD4 PairTransition kernels
  (`rfd4_pair_transition/cuda/`); `modules/rfd4.py` states its BSD-3-Clause / MIT / Apache-2.0 origins and changes in its header.
  The upstream sources were checked against RFD4-Proteina commit 6805869. The prebuilt kernel keys are unchanged.

`backend_versions` were bumped per card for the changed CUDA paths (`cuda:a100_sm80`, `cuda:h100_sm90`, `cuda:5090_sm120`); the
`cuda:b200_sm100` values are those of 1.0.2.

## Kernels

`_prebuild --compare` against the indexes of the last uploaded kernels (1.0.1 sm90, 1.0.0 others; the 1.0.2 wheels carry the same
files), CPU node:

| arch | wheel | planned | kept (1.0.2 bytes) | rebuilt / new | dropped |
|---|---|---|---|---|---|
| sm90 | `foldjet-engine-kernels-sm90-cu129` | 581 | 502 | 79 | 79 |
| sm80 | `-sm80-cu129` | 76 | 54 | 22 (incl. the new `gemm_epi_sm80`) | 21 |
| sm120 | `-sm120-cu129` | 73 | 51 | 22 | 22 |
| sm100 | `-sm100-cu129` + `-part2` | 841 | 709 | 132 | 132 |

- Built incrementally into a copy of the 1.0.1 release cache (GCC 12.4 host compiler): 0 failed, 0 absent on every arch.
- The sm100 rebuilds are re-keys only: the B200 statements are the 1.0.2 ones, the source text around them changed (the arch guard).
  Their sm_100 SASS against the 1.0.2 builds (cuobjdump, comments and offsets removed): 130 identical, `swa_dit_sm100/mod_bwd`
  identical up to register numbering, `bias_only_dit_f32_rows_cuda` identical in its sm_100 code (its sm_80 / sm_90 code, which a B200
  does not run, takes the new division). The A100 single-stage atom window attention forward is gated on the sm_80 build itself, so
  the B200's `atom_local_mma_sm80_sm100/lattn90` is the 1.0.2 artifact (same key).
- The sm90 wheel also carries, as before, 227 artifacts beyond its index (older carried builds such as
  `triattn_h100_core_h16_v2`), byte-identical. Wheel sizes: sm90 102.8 MB, sm80 34.2, sm120 36.2, sm100 54.9 + 51.2 (PyPI limit
  104.9 MB).
- `_prebuild --check`, new findings against 1.0.2: the H100 cuda extensions of RFD4 (`rfd4_ae`, `rfd4_pair_bias`,
  `rfd4_pair_transition`, `rfd4_token`) and the H100 TriMul training variants (`h100_b200style_*`) have no
  `requirements_module.csv` rows, so they are not planned and **compile on first use** (nvcc and ninja needed): `RFD4Trunk` on the H100
  `cuda` backend (FoldJet `design generate`) does not run from the wheels alone. `gemm_epi_sm80` is planned for sm80 only (its one user).

## Verification

- Judge (`python -m foldjet_engine.judge --gpu CARD owed`): H100 0 / 0, A100 0 / 0, RTX 5090 0 / 0 (accuracy / speed; 17,887
  cases each). B200: 80 owed, all ProteinMPNN / LigandMPNN cases (the Triton adapter version and the new LigandMPNN rows); none
  from a CUDA change. Re-measured cuda speed against the previous tokens (median per module): A100 atom DiT 1.04-1.08x, RTX 5090
  token DiT 1.08-1.12x and atom DiT 1.08-1.13x, H100 0.998-1.015 (noise).
- CPU tests (shared env, one file at a time): imports 1028, init 267 (+2 skipped), envcompat, judge 20, prebuild_plan 7,
  requirements 1259, capture_api 13, kernel_build_error 6, modules_cpu 506, atom_dit_af3_mask, chai1_key_window,
  token_dit_call_cache, token_swiglu_tiles, measure_shared_cond: all passed.
- Installed wheels, no repo, no nvcc on PATH, empty JIT cache: every indexed artifact resolved from `foldjet_engine/_prebuilt`
  with 0 compiled, then one `cuda` case per (module, mode) of the changed modules with 0 Triton launches and 0 errors, JIT cache
  still empty:
  - H100 (fresh venv, `pip install foldjet-engine==1.0.3` from the local files): sm90 581 / 581; 18 cases.
  - A100 (cssb3): sm80 76 / 76; 20 cases.
  - RTX 5090 (cssb-rtx): sm120 73 / 73; 20 cases.
  - B200: not run (both nodes busy); its kernels are the 1.0.2 statements rebuilt.
- FoldJet main (`a8ab2b1`, its pin set to 1.0.3) on the installed wheels, H100, no nvcc: `test_released_conversions` 17,
  `test_engine_policy` 7, `test_sampler_graph` 11, `test_mpnn_score` 3, `test_esmfold2_atom_pair` 5 passed; `test_rfd4_generate` fails at
  the first-use build of `rfd4_tok_sm90` (above).

## Distributions (sha256)

```
60dc5ea332f64e7daa1d925debcace871e78b8fad44e8ec98fda72d86b77ca01  foldjet_engine-1.0.3-py3-none-any.whl
029279358537c3b98e031f1fc66e9ae243a6167ec78873623cbc932fd14cae4a  foldjet_engine-1.0.3.tar.gz
667fd85553e5797421d49ec70e4b0989938a6fef7fd10bf6e055fb37a73a23cc  foldjet_engine_kernels_sm100_cu129-1.0.3-cp312-cp312-manylinux_2_28_x86_64.whl
8da88fda9bca8d148cfaec603c3482335626a6210ceeed1f1b747fd977820bda  foldjet_engine_kernels_sm100_cu129_part2-1.0.3-cp312-cp312-manylinux_2_28_x86_64.whl
698f13bef0965db01e8c5a66ad94b59c31b8f8f814875e1e2ce15c438f1e7be8  foldjet_engine_kernels_sm120_cu129-1.0.3-cp312-cp312-manylinux_2_28_x86_64.whl
b59e5c0d63cd1d01fb1d0a5ed4e65e4a4217ac2b1804cd579a62342c81bcaef6  foldjet_engine_kernels_sm80_cu129-1.0.3-cp312-cp312-manylinux_2_28_x86_64.whl
6c9eea3f401575cbead4f809fe832030ab4a1e6d7c7face0ff885e3805672393  foldjet_engine_kernels_sm90_cu129-1.0.3-cp312-cp312-manylinux_2_28_x86_64.whl
```
