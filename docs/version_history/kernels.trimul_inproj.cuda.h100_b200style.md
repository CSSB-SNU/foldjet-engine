# kernels/trimul_inproj/cuda/h100_b200style.py

## K1_DIRECT_256

- (2026-11-13): K1 at L1024 0.99 -> 0.90 ms, L1536 2.14 -> 1.90, L2048 3.75 -> 3.34; planes within 1 bf16 ulp of before.

## no-mask inference (direct K1 on an all-true token mask)

- (2026-10-31): no-mask calls vs Anthropic: D384 L128 1.07 -> 0.84x, D256 L384 1.01 -> 0.97x.
