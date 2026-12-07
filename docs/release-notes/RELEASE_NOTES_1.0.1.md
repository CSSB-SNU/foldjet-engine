# foldjet-engine 1.0.1

H100 range and robustness fixes on top of 1.0.0, plus a code tidy. Base: `foldjet-engine-v1.0.0` (`c21fda741`). Only five H100
kernels are rebuilt (TriangleAttention); every other prebuilt kernel is the 1.0.0 file, and the A100 / RTX 5090 / B200 kernels
wheels stay at 1.0.0 (the engine pins `foldjet-engine-kernels-sm90-cu129==1.0.1` and the other four `==1.0.0`).

## What changed

- **H100, B > 1 on the `cuda` backend** (one fold / sample at a time through the B == 1 kernels; each fold's output equals its own
  B == 1 call bitwise, B == 1 calls unchanged; no kernel source change):
  - `TokenDiTMiniWorldBiasOnly`, inference: `[A, B, L, 768]` folds, the pair / hoisted bias / key mask per fold or shared
    (`kernels.integrations.bias_only_dit.serves_folds`). The pair-softmax cache keeps up to 8 pairs per block, so every fold's
    P is reused across sampler steps. Before, such a call was refused (FoldJet fell back to PyTorch).
  - `OuterProductMean`: training and the Chai-1 grouped OPM (inference too) at B > 1; the batched composed inference is unchanged.
  - `MSAPairWeightedAveraging`: inference and training at B > 1.
- **H100 OuterProductMean training at a depth such as 128 or 640** (padded to neither a TMA depth nor a multiple of 256) raised
  the native prologue's shape check; it now pads to a multiple of 256.
- **H100 TriangleAttention, 16- / 32-channel heads**: a fully masked row (every key masked: a batch-padding element) gave NaN
  (division by a zero softmax row sum). The cores now write 0 there, as the 64-channel cores did; every other row is bitwise
  unchanged. The PyTorch reference averages all keys in such a row (dtype-minimum fill); the element is padding.
- **Tidy**: comments across `src/` and `tests/` (release history moved to `docs/version_history/`; no code change, checked by AST
  and by the kernel-key normalisation), `legacy/b200` and 108 unreferenced source files removed.

`backend_versions` bumped (`cuda:h100_sm90`): `_TriangleAttentionBase` 10, `TriangleAttention` 13, `TriangleAttentionAF3` 14,
`TriangleAttentionChai1` 10, `TokenDiTMiniWorldBiasOnly` 10, `OuterProductMean` 7, `MSAPairWeightedAveraging` 7.

## Kernels

- `_prebuild --compare` against the 1.0.0 indexes (CPU node, empty JIT cache): sm90 576 / 581 in both, the 5 re-keyed artifacts
  are `triattn_h100_core_r2_v12`, `triattn_h100_core_h16_v3` and its three FP8-PV builds (same names, new keys); sm80 75 / 75,
  sm120 73 / 73, sm100 841 / 841.
- The B200 `bo_pvdpb` cubins key on the raw bytes of `pv_gate_inf.cu` / `dpb_sm100.cu`; the comment tidy had re-keyed seven of
  them, so both files are back at their 1.0.0 bytes (`644cb25b1`).
- `foldjet-engine-kernels-sm90-cu129` 1.0.1 = the 1.0.0 wheel with those five extensions replaced (built with the 1.0.0 toolchain:
  torch 2.13.0+cu129, gcc 12.4 host compiler; RPATH removed, stripped as before): 10 payload files differ, every other file keeps its
  1.0.0 bytes; all 581 indexed artifacts present; 103,156,670 bytes (PyPI limit 104,857,600).

## Judge

- h100_sm90: 786 accuracy + 786 speed cases owed by the version bumps, measured on H100 in one cycle (3144 tokens issued). Accuracy:
  no RED; against the 1.0.0 tokens every light is the same except six bias-only training-gradient cases that move across the 0.008
  boundary in both directions (err 0.00799 / 0.00802: the atomics-ordered backward). Speed (`cuda`, median vs the 1.0.0 token,
  geometric mean): TriangleAttention 0.995, AF3 0.995, Chai1 0.999, bias-only 0.963, OPM 0.987, PWA 0.997; no case > 10 % slower.
- `owed` accuracy / speed: h100_sm90, a100_sm80, 5090_sm120, b200_sm100 all 0 / 0.

## Verification

```
SHA256SUMS_PLACEHOLDER
```

VERIFICATION_PLACEHOLDER
