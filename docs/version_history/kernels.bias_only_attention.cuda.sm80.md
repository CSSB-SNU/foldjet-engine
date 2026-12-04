# kernels/bias_only_attention/cuda/sm80.py

## MIN_TRAIN_LENGTH

- (2026-10-04): at L = 128 the CUDA backward lost to Triton (0.172 against 0.109 ms, `bench.py target=bias_only_attention`).
