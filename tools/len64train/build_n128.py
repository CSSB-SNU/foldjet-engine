from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
t64._core_native(("N64_BN=128",)); print("built n128", flush=True)
t64._core_native(); print("built n64", flush=True)
