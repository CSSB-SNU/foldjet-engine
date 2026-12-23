"""Build (CPU node, no GPU) the tight-extent artifacts: attn_fwd_tl and gemm_swiglu_tl_sm90."""
import torch
from foldjet_engine.kernels.augmented_attention import cuda as att
from foldjet_engine.kernels.conditioned_transition.cuda.gemm_swiglu import GemmSwigluSm90
att._ext("attn_fwd_tl", att.fwd_defs() + att.TL_FWD_DEFS)
att._ext("attn_tf32_tl", att.tf32_fwd_defs() + att.TL_TF32_DEFS)
print("attn_tf32_tl built", flush=True)
print("attn_fwd_tl built", flush=True)
try:
    GemmSwigluSm90(0, tight=True)
except Exception as e:
    print("swiglu", type(e).__name__, str(e)[:300])
print("done")
