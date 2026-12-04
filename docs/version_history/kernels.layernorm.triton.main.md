# kernels/layernorm/triton/main.py

## layernorm forward kernel

- (2026-11-17): `TF32_OUT` added for the B200 Transition Triton inference forward (off everywhere else: the same kernel as before).
