# kernels/integrations/trimul_h100.py

Dates of the measurements quoted in the code comments (moved out of the code).

## module

- (2026-10-13): ``_LEGACY_TRAINING_WIDTHS`` / ``_LEGACY_BIDIR_INFERENCE_CELLS``: preserved native path vs the B200-style port on H100
  (bf16, FP32 masters, B1).
- (2026-10-13): ``_native_buckets_enabled``: D64 / D128 native buckets 1.2-2.4x over the Triton fallback.
- (2026-10-19): the chunking working-set coefficients (peaks of one batched call, H100 80GB).
- (2026-10-19): ``PER_SAMPLE_LEGACY_TRAINING``: CUDA graph, B 4 / 16 / 48, H100 80GB (docs/gpus/h100/trimul "Batched samples").
- (2026-10-30): the any-L ROWPAD form for one-sample D256 / D384 inference: 0.81-0.84x Anthropic's time at L200-1500 where the packaged
  K1 / K3 ran 0.99-1.01x (record trimul_h100_vs_anthropic_15pct_20261030.md).
- (2026-10-31): ``ROWPAD_FROM`` measurements (record trimul_h100_vs_anthropic_15pct_20261030.md); D256 record
  trimul_h100_d256_20261031.md.

## inference-only widths 448 / 320 (Mol-1)

- (2026-12-14): `_b200style_serves(inference=True)` takes pair = hidden = 448 / 320 in one direction (`_INFER_WIDTHS`); training refuses them.
