# Changelog

Versions follow `MAJOR.MINOR.PATCH`: PATCH for bug fixes, MINOR for new kernels or features, MAJOR for breaking changes.
Detailed notes of every release, including those before 1.0.2, are in [docs/release-notes/](docs/release-notes/).

## Unreleased

- Kernels for token-length buckets of 64 (H100; RTX 5090 in progress).
- The prebuilt kernels wheels are extras (`h100`, `a100`, `rtx5090`, `b200`, `all`) instead of dependencies: an install downloads only the
  kernels of its GPU (34-106 MB instead of 279 MB), on first use when no extra was installed. Offline machines and images: install the extra.
  `FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD=1` turns the first-use download off.

## [1.0.4] - 2026-12-16

- Fixed: weight-derived caches identified weights by memory address. After a model was freed, another model in the same process could
  silently compute with the freed model's weights, or fail with a `pair_bias_gen` shape error.
- No kernel changes.

[Full notes](docs/release-notes/RELEASE_NOTES_1.0.4.md)

## [1.0.3] - 2026-12-13

- Faster A100 inference: diffusion sampler, fused GEMM epilogues, triangle attention.
- ProteinMPNN / LigandMPNN Triton backends for inference and training.
- RFD4-Proteina trunk (`RFD4Trunk`); its H100 CUDA extensions compile on first use.
- RTX 5090 triangle multiplication GEMM tiles.
- `capture.mutable_weights()` for CUDA graphs of training steps.
- Licence notices for LigandMPNN and RFD4-Proteina.

[Full notes](docs/release-notes/RELEASE_NOTES_1.0.3.md)

## [1.0.2] - 2026-12-09

The release that accompanies the FoldJet bioRxiv preprint (with FoldJet v0.1.0).

- Licence and credit notices in every wheel and the sdist.
- `BackendUnsupported` and `KernelBuildError` exported from `foldjet_engine.modules`.
- Fewer warnings in MSA pair-weighted averaging training.
- User documentation: module reference, environment variables, runnable README example.
- No kernel changes.

[Full notes](docs/release-notes/RELEASE_NOTES_1.0.2.md)
