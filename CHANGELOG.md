# Changelog

Versions follow `MAJOR.MINOR.PATCH`: PATCH for bug fixes, MINOR for new kernels or features, MAJOR for breaking changes.
Detailed notes of every release, including those before 1.0.2, are in [docs/release-notes/](docs/release-notes/).

## Unreleased

- Kernels for token-length buckets of 64 (H100; RTX 5090 in progress).
- The prebuilt kernels wheels are extras (`h100`, `a100`, `rtx5090`, `b200`, `all`) instead of dependencies: an install downloads only the
  kernels of its GPU (34-106 MB instead of 279 MB), on first use when no extra was installed. Offline machines and images: install the extra.
  `FOLDJET_ENGINE_NO_KERNEL_DOWNLOAD=1` turns the first-use download off.

## [1.0.5] - 2026-12-17

- New: kernels for the OpenDDE-v2 (single / pair 512) and Mol-1 (pair 448 / 320, MSA 192) layer widths, inference and training, on the H100
  and the A100: triangle multiplication, triangle attention, MSA pair-weighted averaging (8 x 8 heads), attention with pair bias,
  outer product mean, transition, LayerNorm, and the token DiT (conditioning 512, pair 448). Existing widths and their kernels are unchanged.
- Fixed: OpenDDE-v2 at 16 samples (structural-token pair of 3968 tokens) no longer runs out of memory on an 80 GB card: the 512-wide
  triangle multiplication runs its hidden channels in two halves above 30 GiB of planes.
- RTX 5090: these widths are not developed there. Modules whose cuda backend refuses a width run on Triton, then PyTorch
  (`engine.unsupported` in FoldJet); details in the release notes. B200: unchanged; the new widths are not measured there.
- The H100 kernels are now two wheels (`foldjet-engine-kernels-sm90-cu129` and the new `-part2`), as the B200 ones are, because one wheel would exceed
  PyPI's 100 MiB limit.
- Launch-config tables: keys for the new widths added without changing the table version (existing measurements stay current).

[Full notes](docs/release-notes/RELEASE_NOTES_1.0.5.md)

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
