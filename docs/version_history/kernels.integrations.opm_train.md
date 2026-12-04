# kernels/integrations/opm_train.py

Dates and history moved out of the code comments.

## module

- (2026-09-22): the historical TRAINING path developed in MiniWorld's `runs/msa_bench_20260921`.
- (2026-10-07): TMA prologue matches or beats legacy at S1024-4096, L128-768.
- (2026-10-13): ``_CUDA_PROLOGUE_FOR_LEGACY``: 1.5-5.5 % faster at all 11 such cells.
- (2026-11-10): IntelliFold2's (256, 512) inference runs here too since 2026-11-10 (0.17 / 0.91 / 3.5 ms at L 128 / 384 / 768,
  composed 0.71 / 2.7 / 7.7).
- (2026-11-10): ``_h100_path`` depth 512: TMA prologue beats the native one (inference 0.067 / 0.111 ms, training 0.254 / 0.298 ms at
  L 128; H100).
- (2026-11-18): ``_h100_path``: the non-TMA native prologue took 825 us at L 1024 against 105 us for the TMA wide one (H100).
