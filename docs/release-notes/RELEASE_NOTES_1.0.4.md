# foldjet-engine 1.0.4

Bug-fix release on top of 1.0.3 (base: `main` 9a31b6d11). Python-only: no kernel changes.

## Fixed

Caches of weight-derived data (packed or cast weights, hoisted pair-bias tables of the token and atom DiTs) identified their source
tensors by `(data_ptr, _version)`. After a model was freed, the allocator could give the next model's parameters the same addresses at
the same version, and that model was served the freed model's entries. In a process that builds more than one model this either

- computed silently with the previous model's weights (same shapes; seen with two `TokenDiTProtenix` models on an RTX 5090), or
- raised a shape error from `pair_bias_gen` (different pair widths; A100 / RTX 5090 token DiT).

Keys now include the identity of the live storage (`kernels._capture.tensor_id`), and the sm_80 token DiT weight pack is checked against
the parameter tensors it was made from (commits b319be452, 711af5ad1). A process that only ever builds one model was not affected.

## Kernels

The kernel build keys equal those of 1.0.3 on all four architectures (`_prebuild --list`: sm90 581, sm80 76, sm120 73, sm100 841
artifacts). The five kernels wheels are the 1.0.3 wheels repacked: every file byte-identical except `METADATA` and `RECORD`.

## Verification

- `twine check --strict`: 7 / 7. The engine wheel differs from 1.0.3 only in the 23 fixed Python files and its metadata.
- Clean venv (Python 3.12, torch 2.13.0+cu129, `pip install foldjet-engine==1.0.4` from the local files, RTX 5090 host):
  `test_augattn_sm80_pack_cache` 7 passed, `test_cache_keys_address_reuse` 14 passed. `test_capture_api` 13 passed (source tree).
- Same venv on the RTX 5090, no nvcc on PATH, empty JIT cache: sm120 73 / 73 artifacts resolved from the wheel with 0 compiled; 16
  `cuda` cases (token / atom DiT, AttentionPairBias, Transition, InputFeatureEmbedder, PairformerBlock; eval and train) with 0 Triton
  launches and 0 errors; JIT cache still empty.
- Not re-run on the H100, A100 or B200: their kernel files are those of 1.0.3.

## Distributions (sha256)

```
2c53e3559840d59303830473c033c1e69510aa108def68647beecd3420b16fb8  foldjet_engine-1.0.4-py3-none-any.whl
c392b149c8cbf75feb2534e24730334f85f45c72da4c27a34a7892697a74f285  foldjet_engine_kernels_sm100_cu129-1.0.4-cp312-cp312-manylinux_2_28_x86_64.whl
b75d90a499177f132f2600c3cfc2dc057ed56036753a3408c5ddff91aafab2da  foldjet_engine_kernels_sm100_cu129_part2-1.0.4-cp312-cp312-manylinux_2_28_x86_64.whl
a494c166c81bb39fab556e4e1e8dd399d2db23a4f7d072b9bc39eb35807324e2  foldjet_engine_kernels_sm120_cu129-1.0.4-cp312-cp312-manylinux_2_28_x86_64.whl
79c5e7e13a375b1a8c88b496ee26c0c8f0a19ecfe1e95d998c2b58c5f5b96aa3  foldjet_engine_kernels_sm80_cu129-1.0.4-cp312-cp312-manylinux_2_28_x86_64.whl
331b0766f35103b426f09b208dd7b00e73774c674efeda7fb3254b9c0a13a009  foldjet_engine_kernels_sm90_cu129-1.0.4-cp312-cp312-manylinux_2_28_x86_64.whl
4c7ee5f84220fc38f02bcd51c2327f25d114d66e5c32d958f94295c95d330831  foldjet_engine-1.0.4.tar.gz
```
