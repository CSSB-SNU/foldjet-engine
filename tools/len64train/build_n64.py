from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
t64._core_native(); print("built native fwd", flush=True)
t64._bwd(); print("built bwd", flush=True)
