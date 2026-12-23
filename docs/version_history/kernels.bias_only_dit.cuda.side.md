# kernels/bias_only_dit/cuda/side.py

## module

- (2026-11-17): side streams inside a CUDA-graph capture added for the bias-only token DiT (docs/b200/bias-only.md).
- (2026-12-24): ``on(stream)`` launches on the forked stream only while a capture is running. The build closure of a hoisted table (the H100 fp32 token block's pair bias, ``conditioned_transition.cuda`` ``make_bias``) holds the stream it forked inside the capture; ``refresh_static_inputs`` runs the closure again eagerly, so the rebuild ran on that side stream and nothing joined it: the refresh's copy into the graph's table read it before it was written (NaN rows with torch's uninitialised-memory fill, stale rows without). Output of every other path is unchanged (a fork exists only inside a capture); tests/gpu/test_static_input_refresh_stress.py.
