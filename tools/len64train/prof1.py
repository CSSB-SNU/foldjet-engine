"""one fwd / bwd_kv / bwd_q call of the training core inside a profiler window.  usage: python prof1.py S"""
import sys, torch
from kern import engines
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64, h100_sm90 as hs
S = int(sys.argv[1]); N = S; dev, H, D = "cuda", 4, 32
core, bw, odd = engines(S)
torch.manual_seed(0)
mk = lambda: torch.randn(1, N, S, H, D, device=dev).bfloat16()
q, k, v, do = mk(), mk(), mk(), mk()
sb = t64.pad_bias(torch.randn(1, H, S, S, device=dev).bfloat16()) if odd else torch.randn(1, H, S, S, device=dev).bfloat16()
o, lse, _, _ = core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
dbias = torch.zeros(1, H, S, S, device=dev)
def run():
    core.triattn_fwd(q, k, v, sb, D ** -0.5, True)
    bw.triattn_bwd_kv(q, k, v, sb, do, lse, delta, D ** -0.5)
    if odd: bw.triattn_bwd_q(q, k, v, sb, do, lse, delta, D ** -0.5, dbias, None)
    else: hs.bwd_q(bw, q, k, v, sb, do, lse, delta, D ** -0.5, dbias)
for _ in range(2): run()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
run()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
