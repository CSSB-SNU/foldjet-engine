# foldjet-engine 1.0.5

Kernels for the layer widths of FoldJet's two new models, **OpenDDE-v2** (single / pair 512, MSA 128, token DiT conditioned at 512) and
**Mol-1** (pair 448 and 320, MSA 192, diffusion pair 448), on the H100 and the A100, for inference and training. Base: `main` 1645d66ed
(foldjet-engine 1.0.4). The existing widths, their kernels and their judge tokens are unchanged.

## What changed

### New widths (H100 and A100, inference and training)

| class | new layouts | H100 | A100 |
|---|---|---|---|
| `TriangleMultiplication` | pair = hidden 448 and 320 (Mol-1) | B200-style port: direct K1 / static K3 with a narrower last column block | width-generic `sm80_wide` (D 320 / 448), odd-width LayerNorm statistics |
| `TriangleMultiplication` | pair = hidden 512, planes above 30 GiB (OpenDDE-v2 at 16 samples, 3968 structural tokens) | K1 in two halves of the hidden channels (below) | unchanged |
| `MSAPairWeightedAveraging` | d_msa 128 / d_pair 512 and d_msa 192 / d_pair 448, 8 heads x 8 | `pwa_wide` EXTRA builds (`pair_wide.cu` at 448), fused backward | `pwa_extra_sm80` on the fused `ops.cu` kernels, fused backward |
| `AttentionPairBias` | (16 heads, d_single 384, d_pair 448 / 320), (8, 512, 512 with `extra_pair_bias`, gradient included) | own extension `apb_rows_cuda_sm90a_x` | composed path at those widths, `augmented_attention_sm80_x` |
| `TokenDiTProtenix` | cond 512 (OpenDDE-v2), pair 448 (Mol-1) | `token_dit_wide.cu`, `token_dit_train_rows_wide.cu` | cond 512 / pair 448 on the sm_80 token DiT |
| `OuterProductMean` | d_msa 128 -> d_pair 512 and d_msa 192 -> d_pair 448 | `opm_x_sm90` (wgmma + TMA epilogue) / `opm_train` | `opm_x_sm80` |
| `Transition` | d 192 / 320 / 448 / 512 | existing wide kernels | `transition_xw_sm80` (D 192 / 320 / 448) |
| `LayerNorm`, `TriangleAttention` | 192 / 320 / 448 / 512 channels; 320 / 448 / 512 pair with 10 / 14 / 16 heads | existing kernels, new judge rows | existing kernels; `adaln_cond_wide_sm80` |

Details, tiles and per-kernel numbers: `docs/h100/trimul.md`, `docs/h100/pair_weighted_averaging.md`, `docs/h100/attention_pair_bias.md`,
`docs/version_history/`.

### OpenDDE-v2 at 16 samples no longer runs out of memory

The structural-token refiner works on a 3968-token pair ([3968, 3968, 512] bf16 = 15 GB). Its 512-wide TriMul took the generic K1 path whose
two planes are 30 GB, and the call needed 84.7 GB on an 80 GB card. Above `SPLIT_PLANES_BYTES` the K1 now runs in two halves of the hidden
channels (every channel's planes and contraction are independent, so the result is bit-identical to the one-call route; the half-width K1 is
in the sm90a prebuild plan). With FoldJet's matching release of the block-input pair, OpenDDE-v2 5I28 at 16 samples runs on an H100 in 89.5 s
with a 67 GB peak. This was a defect of 1.0.3 / 1.0.4 as well.

### Launch-config tables

The new widths' keys were merged into the H100 and A100 launch-config tables (`layernorm`, `transition`, `triangle_attention`,
`trimul_inproj`, `outer_product_mean`, `augmented_attention`) **without raising the table versions**: the pretuner's merge keeps the version
when only keys at new widths are added (`tests/cpu/test_pretune_additive_version.py`), so no existing judge token became owed. 42 keys per card
(24 `layernorm`, 12 `transition`, 6 `trimul_inproj`; all Triton training kernels at width 512) join a lookup group the old tables already had; merging them
would raise those versions and re-owe the existing cases of the three families, so they are **not** merged. Those Triton launches use the default
configuration (a one-line `launch_config` warning) until a later release re-measures the families.

### Other

- **H100 kernels in two wheels.** `foldjet-engine-kernels-sm90-cu129` would be 108.8 MB; PyPI's limit is 100 MiB. The 35 new artifacts are in the
  new `foldjet-engine-kernels-sm90-cu129-part2` (6.8 MB), as for the B200 since 3.0.12. `foldjet-engine` depends on both; both install into
  `foldjet_engine/_prebuilt/`. Nothing changes for the user.
- `docs/module_reference.md` regenerated (the RFD4 classes were missing, so `test_module_reference_is_up_to_date` failed on 1.0.4 as well).

## RTX 5090 and B200

These widths were not developed for the RTX 5090 (the card is the sm_80 kernels compiled for sm_120a) or the B200. Behaviour on the 5090
(probe of `unsupported()` at L 256 per requirement row, and the judge tokens of the new rows, 7524 cases, owed 0):

| class / layout | RTX 5090 cuda backend | otherwise |
|---|---|---|
| `LayerNorm` 192 / 320 / 448 / 512; `TriangleAttention` 320 / 448 / 512 (inference and training); `AttentionPairBias` 384 / 320, 384 / 448, 512 / 512 x 16 heads (inference), 512 / 512 x 8 heads with `extra_pair_bias` (inference); `OuterProductMean` 128 / 512; `Transition` d 512 n = 2 / 4; `TokenDiTProtenix` pair 448 (Mol-1) | runs on `cuda` | |
| `AttentionPairBias` training at 384 / 320, 384 / 448 and 8-head 512 / 512 with a gradient | refused | Triton |
| `AttentionPairBias` 512 / 512 x 16 heads training | runs on `cuda` | |
| `TriangleMultiplication` pair 320 / 448 (inference and training) | refused | Triton |
| `MSAPairWeightedAveraging` 128 / 512 | refused (A100-only kernel) | Triton |
| `MSAPairWeightedAveraging` 192 / 448 | refused | Triton refuses d_msa 192: PyTorch |
| `OuterProductMean` 192 / 448 | refused (A100-only kernel) | Triton refuses d_msa 192: PyTorch |
| `Transition` d 192 / 320 / 448 | refused | Triton |
| `TokenDiTProtenix` cond 512 (OpenDDE-v2) | refused (no sm_120a build of the conditioned transition) | Triton |

In FoldJet, `engine.unsupported` chooses the fallback (default `cuda`, then `triton`, then `pytorch`). The 5090 numbers of these rows are
in the judge tokens (`5090_sm120`); 26 LayerNorm accuracy cases at L 1536 are `error` tokens (the fp64 gold does not fit 32 GB), as such
tokens exist on the other cards.

B200: the new rows have no `b200_sm100` token (3762 owed per kind, listed by `judge --gpu b200_sm100 owed`); not measured in this release.
The B200 kernels and their build keys are unchanged.

## Kernels

Build keys (`_prebuild --list`) against 1.0.4: sm100 is identical (841 artifacts); sm90 612 (581 + 35 new, 4 existing keys changed), sm80 83
(76 + 7 new, 1 changed), sm120 73 (1 changed). The six changed keys are `miniworld_pwa_wide_{64_8, 128_8, 128_16, 256_32}` (sm90),
`pwa_sm80` and `pwa_sm80_sm120`: their sources gained the width-generic code of the new layouts. The SASS of the old and the new build of
each is identical (`cuobjdump -sass`, six pairs; the A100 / 5090 pair differs only in the build-path string of the module identifier), so
no existing behaviour changed. sm100 wheels are the 1.0.4 files repacked; sm90 / sm80 / sm120 keep the 1.0.4 bytes of every unchanged artifact.

Judge (versions only): `h100_sm90`, `a100_sm80` and `5090_sm120` owed 0 accuracy and 0 speed cases (21649 carried each); against 1.0.4 no
existing token became owed on any card. `b200_sm100`: 80 owed on 1.0.4 (8 adapter, 72 new cases) and 3842 now (the 3762 new rows).

## Verification

Merge of origin/main (1.0.4) into the branch was clean. Checked on the merged tree:

- CPU tests: full `tests/cpu` 3792 passed before two small fixes (shared-cond source label, regenerated `docs/module_reference.md`); the eight touched files re-run: 1433 passed. ruff clean on changed files.
- H100 GPU tests (about 40 files for the new widths, TriMul / OPM / Transition / PWA / token DiT / APB, accuracy smoke 178 passed): all passed except `tests/gpu/test_trimul_big_plane.py::test_triton_training_past_2_31_elements[False-14]` (CUDA OOM, 16.8 GiB on an 80 GB card), which fails identically on 1.0.4.
- A100 GPU tests: queued on the A100 cluster at the time of writing; the A100 tokens are carried (owed 0).
- Prebuild: sm90a 35 built (612 present), sm80 8 built (83), sm120a 1 built (73), 0 failures.
- 5090: 7524 new tokens measured (accuracy: 356 GREEN, 59 YELLOW, 0 RED; the rest unsupported / skipped / OOM at L1536 on a shared 32 GB card).
- Clean venv (torch 2.13.0+cu129, no nvcc, empty JIT cache), all eight dists installed from `dist/`: RTX 5090 host: `check_load` 73 / 73 resolved, 0 compiled; backend smoke 72 cases on `cuda`, 0 Triton launches. H100: `check_load` 612 / 612 resolved (incl. part2), 0 compiled; backend smoke 16 cases, 0 Triton launches; wheel test files passed.
- `twine check --strict` passed on all 8 files; every file is under 104857600 bytes.

## Distributions (sha256)

```
1c3051ab9687726d6d66a0261ecd9324afacb2110fa940b653ef04f3438f98b2  foldjet_engine-1.0.5-py3-none-any.whl
d976be918198ebcbde93857d92d6ec07b2167fdd3e331c2f67c2a20427d68a94  foldjet_engine_kernels_sm100_cu129-1.0.5-cp312-cp312-manylinux_2_28_x86_64.whl
32a6dfe8acbef861ac408fb7e7b96f0cd6211463b8768374b41a9170ca652e1a  foldjet_engine_kernels_sm100_cu129_part2-1.0.5-cp312-cp312-manylinux_2_28_x86_64.whl
60e736eb7b43f084d57f1b51a29f4f6d52ebafdc6563ed3a5bd1694e3587b9b2  foldjet_engine_kernels_sm120_cu129-1.0.5-cp312-cp312-manylinux_2_28_x86_64.whl
1a4162bc3ba44d53bf562daa1b58fb0187e21edd18b024ee1b2367e88cbe8d84  foldjet_engine_kernels_sm80_cu129-1.0.5-cp312-cp312-manylinux_2_28_x86_64.whl
a9012712bce29e71ce3c2c07c5307dd7549968e6b3d27d7f155c398c24b5f83d  foldjet_engine_kernels_sm90_cu129-1.0.5-cp312-cp312-manylinux_2_28_x86_64.whl
bcbb4bc05e74d4a0f9335631d6708ce744b68abc6b7016cfe5e0facd1bb16b24  foldjet_engine_kernels_sm90_cu129_part2-1.0.5-cp312-cp312-manylinux_2_28_x86_64.whl
f66b35eaf0d4e840190a6a9187ec7a75277b712e1e11bb13a3e31d76c0f43b13  foldjet_engine-1.0.5.tar.gz
```
