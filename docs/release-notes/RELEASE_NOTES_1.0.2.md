# foldjet-engine 1.0.2

Licence / credit notices, two public exceptions, and user docs on top of 1.0.1. Base: `foldjet-engine-v1.0.1` (`f323e5b65`). No kernel
changes: every prebuilt kernel file is the one already published. All five kernels wheels are repacked as 1.0.2 so that they carry the
current licence files, and the engine pins all five `==1.0.2`.

## What changed

- **Licence and credit notices** (see [LICENCE-CORRECTIONS.md](LICENCE-CORRECTIONS.md) for what the published releases carry):
  - new licence texts `licenses/ProteinMPNN-LICENSE.txt` (MIT, `modules/mpnn/`) and `licenses/Triton-LICENSE.txt` (MIT, the Triton
    fused-attention and layer-norm tutorials that the portable Triton attention kernels and the Triton LayerNorm follow); the pyproject
    `license-files` list now has 9 entries, and every wheel and the sdist bundles all 9;
  - `licenses/THIRD_PARTY_NOTICES.md` lists ProteinMPNN, FlashAttention, quack, CUTLASS, the Triton tutorials, Anthropic's msa_opm
    prologue (`kernels/integrations/opm_train.py`), La-Proteina (`modules/pair_embed.py`) and ESMFold2 (the SWA atom block);
    cuBLASDx is no longer listed (unused);
  - file headers in the Triton kernels; the three Anthropic transition `.cuh` files are back at their upstream bytes (comments only);
  - README acknowledgements: af3-any-model (Sergey Ovchinnikov and contributors, Apache-2.0), whose per-release module variants FoldJet's
    AF3-family port builds on.
- **Public exceptions**: `BackendUnsupported` and `KernelBuildError` are exported from `foldjet_engine.modules`.
- **Quiet PWA training**: the occupancy `TORCH_WARN` lines of the six PWA csrc kernels are filtered in Python
  (`kernels/integrations/pwa_train.py`). The `.cu` files are unchanged, so no artifact is re-keyed.
- **Docs**: `docs/module_reference.md` (every public class, from the code; ProteinMPNN included), a README example that runs, an
  environment-variable reference, PyPI metadata (authors, classifiers, project URLs).
- `tools/release/repack_kernels_wheel.py` re-versions a released foldjet-engine-kernels wheel and writes the repository's current licence
  files and `License-File` / `License-Expression` metadata.

No `version` / `backend_versions` bump: no module result changes.

## Kernels

- `_prebuild --compare` of the 1.0.2 tree against the index of each last uploaded kernels wheel (CPU node, empty JIT cache): sm90
  581 / 581 in both (the 1.0.1 index), sm80 75 / 75, sm120 73 / 73, sm100 841 / 841 (the 1.0.0 indexes); nothing only in the index,
  nothing only in the plan. The artifact `name` set (with each key) of every plan equals that of the index: sm90 362 names, sm80 75,
  sm120 73, sm100 567; none missing. Every indexed path is in the released wheel(s).
- `foldjet-engine-kernels-sm90-cu129` 1.0.2 = the 1.0.1 wheel; `-sm80`, `-sm120`, `-sm100`, `-sm100-part2` 1.0.2 = their 1.0.0 wheels.
  Each one is repacked by `tools/release/repack_kernels_wheel.py` and nothing is rebuilt. Every payload file keeps its name, bytes and mode
  (1391 / 150 / 146 / 838 / 844 files, 0 differ). Only the dist-info changes: version, the 9 current licence files and their
  `License-File` lines, and a last description line that says what changed.

## Verification

```
90beaf6f656710e10bba28c6f855d397b6035de2c58e9c62b2bc9ff921b0c8ad  foldjet_engine-1.0.2-py3-none-any.whl
c83a946e48d5773c78e53cbf4ed0175818e3096c50f1cc5b5d0723a57b0e31ed  foldjet_engine_kernels_sm100_cu129-1.0.2-cp312-cp312-manylinux_2_28_x86_64.whl
e413f5a2c985889a4e7c070dd38c3ed3c01a80bf3172c18cf8bb1346461d7b1c  foldjet_engine_kernels_sm100_cu129_part2-1.0.2-cp312-cp312-manylinux_2_28_x86_64.whl
d6e614537e77d0365450fe14a09a414a28e6dd062efdc1e22803dda32ad52cc8  foldjet_engine_kernels_sm120_cu129-1.0.2-cp312-cp312-manylinux_2_28_x86_64.whl
8edd7e3d5467adb2203d4a43a977e8453e173895d06b9802dc4cc03d08216031  foldjet_engine_kernels_sm80_cu129-1.0.2-cp312-cp312-manylinux_2_28_x86_64.whl
7d2a2e5846dfa6e3c36ec60b694760783f35e3575231e03a07e20002b7081190  foldjet_engine_kernels_sm90_cu129-1.0.2-cp312-cp312-manylinux_2_28_x86_64.whl
2a2c917930fdb0cfa126f8761dfd4f39f613e92fa243fe94f008471c68fc37be  foldjet_engine-1.0.2.tar.gz
```

- Engine wheel and sdist built from `2b44e5339` in a clean worktree. `twine check`: 7 of 7 PASSED. Against the 1.0.1 wheel, the engine
  wheel adds exactly the two new licence files. Both carry `License-Expression: MIT AND Apache-2.0 AND BSD-3-Clause` and 9 `License-File`
  entries, and every listed file is present.
- H100 installed check. A fresh venv (Python 3.12, torch 2.13.0+cu129 from the PyTorch index) got `pip install foldjet-engine==1.0.2`
  with the six local files, and every kernels pin resolved to its local 1.0.2 wheel. The check ran with no nvcc and an empty JIT cache:
  - `foldjet_engine` and the `miniworld_engine` alias (with its rename warning) import;
  - all 581 sm90 artifacts resolve from `foldjet_engine/_prebuilt` through the runtime loaders, 0 compiled;
  - a `cuda` call per (module, mode) for LayerNorm, Transition, TriangleAttention (+AF3), OuterProductMean, MSAPairWeightedAveraging and
    PairEmbed{AdaLN,Geom,CA}: backend `cuda`, 0 Triton launches, nothing compiled. ProteinMPNN's `cuda` backend refuses sm_90: H100 has
    the Triton MPNN kernels only, as before.
- Tests of the changed code, one file at a time:
  - CPU, on the tree: `test_kernel_build_error` 6, `test_modules_cpu` 500, `test_capture_api` 13 and `test_module_reference` 1 passed;
  - H100, on the installed wheels: `test_opm_fp8_train` 16, `test_i64_misc` 6, `test_i64_offsets` 6, `test_i64_dit` 15 passed;
    `test_refiner_sizes` 18 passed / 8 skipped (A100 only);
  - `test_pwa_bf16_train` 14 passed, 2 failed: `test_native_any_shape_deterministic_and_close` runs the non-default 3.0.0 routing
    (`NATIVE_ANY_SHAPE = False`), whose plain `miniworld_pwa_glue3` build is not in the prebuild plan. Without nvcc that JIT build fails.
    The released 1.0.1 wheels fail the same way, so this is not a 1.0.2 change. The default routing has no such gap.
