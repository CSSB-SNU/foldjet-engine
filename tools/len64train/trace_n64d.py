"""per-sub-step timestamps of CTA 0 / consumer warpgroup 0..1 of the n64d forward (TA_TRACE=1): median cycles between the trace points (0 = G start, 1 = bias
fragments loaded, 2 = K/V stage landed, 3 = QK^T issued, 4 = QK^T retired, 5 = X start, 6 = X end, 7 = packed).  usage: python trace_n64d.py S [N]"""
import sys, torch
from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t64
S = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 64; H, D = 4, 32
ext = t64._core_n64d(("TA_TRACE=1",))
g = torch.Generator(device="cuda").manual_seed(0)
q, k, v = (torch.randn(1, N, S, H, D, device="cuda", generator=g).bfloat16() for _ in range(3))
sb = t64.pad_bias(torch.randn(1, H, S, S, device="cuda", generator=g).bfloat16())
ext.triattn_fwd(q, k, v, sb, D ** -0.5, True); torch.cuda.synchronize()
t = ext.triattn_trace().to(torch.int64) & 0xFFFFFFFF
for w in range(2):
    tw = t[w]; n = int((tw[:, 0] != 0).sum())
    d = (tw[1:n, :] - tw[1:n, :1]).float()
    print(f"S={S} wg{w} sub-steps {n}: median cycles from point 0:", [int(d[:, i].median()) for i in range(1, 8)],
          "| step-to-step", int((tw[2:n, 0] - tw[1:n - 1, 0]).float().median()), flush=True)
