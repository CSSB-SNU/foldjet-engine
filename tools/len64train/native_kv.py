"""bwd key side: old route (128-multiples: the original h100_sm90 kernel; odd 64-multiples: the base branch's t64 kernel) vs the native-64 kernel
(every key tile a 64-key task), same process, bit equality and time.  usage: python native_kv.py S..."""
import sys, torch
from kern import bench
import abase
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64, h100_sm90 as hs
dev, H, D = "cuda", 4, 32
new, core = t64._bwd(), t64._core_bf16()
for S in map(int, sys.argv[1:]):
    N = S
    old = abase.bwd() if t64.odd64(S) else hs._bwd()
    g = torch.Generator(device=dev).manual_seed(S)
    mk = lambda: torch.randn(1, N, S, H, D, device=dev, generator=g).bfloat16()
    q, k, v, do = mk(), mk(), mk(), mk()
    bias = torch.randn(1, H, S, S, device=dev, generator=g).bfloat16()
    sbn = t64.pad_bias(bias)
    sbo = sbn if t64.odd64(S) else bias
    o, lse, _, _ = core.triattn_fwd(q, k, v, sbn, D ** -0.5, True)
    delta = (do.float() * o.float()).sum(-1).permute(0, 1, 3, 2).contiguous()
    fo = lambda: old.triattn_bwd_kv(q, k, v, sbo, do, lse, delta, D ** -0.5)
    fn = lambda: new.triattn_bwd_kv(q, k, v, sbn, do, lse, delta, D ** -0.5, None, None, True)
    fl = lambda: new.triattn_bwd_kv(q, k, v, sbn, do, lse, delta, D ** -0.5)
    eq = all(torch.equal(a, b) for a, b in zip(fo(), fn()))
    to, tn, tl_ = [], [], []
    for _ in range(3):
        to.append(bench(fo, rounds=3)); tn.append(bench(fn, rounds=3)); tl_.append(bench(fl, rounds=3))
    print(f"S={S} kv old {min(to):.1f} native {min(tn):.1f} ({min(tn)/min(to):.3f}) bit-equal={eq} same-file-128key-route {min(tl_)/min(to):.3f}", flush=True)
