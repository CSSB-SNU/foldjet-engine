"""pwa_fwd4 vs pwa_fwd3: agreement with fwd3 and the fp64 reference (small S, dropout mask, o saved, several grids) and time.
usage: python bench4.py OUT.jsonl N,N,... [S]"""
import sys, json, torch
from foldjet_engine.kernels.integrations import pwa_train as P
k = P._k(); f3, f4 = k["fwd3"], k["fwd4"]
H, C, D = 8, 32, 64
Ns = [int(x) for x in sys.argv[2].split(",")]; S = int(sys.argv[3]) if len(sys.argv) > 3 else 384
dev = "cuda"; out = open(sys.argv[1], "a")
def t(fn, n=20):
    for _ in range(4): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return ms[len(ms) // 2] * 1000
def emit(rec): out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)
def mk(N, S_):
    g = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
    w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
    return w16, r(H, N, S_ * C), r(S_, N, D), r(H * C, D), r(D, H * C), r(S_, N, D)
def ref64(w16, v, y, wg, wo, m, dm, ds):
    s, n = m.shape[0], m.shape[1]
    o = torch.einsum("hij,hjk->hik", w16.double(), v.double()).reshape(H, n, s, C).permute(2, 1, 0, 3)
    gate = torch.sigmoid(torch.einsum("sid,hcd->sihc", y.double(), wg.double().reshape(H, C, D)))
    upd = torch.einsum("sihc,dhc->sid", o * gate, wo.double().reshape(D, H, C))
    if dm is not None: upd = upd * dm.double()[None] * ds
    return m.double() + upd
rel = lambda a, b: float((a.double() - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt())
for N in Ns:
    for S_, ctas in ((12, 0), (10, 0), (12, 5), (2, 0)):
        w16, v, y, wg, wo, m = mk(N, S_)
        dm = (torch.rand(N, D, device=dev) > 0.1).bfloat16()
        a = f3.pwa_fwd3(w16, v, y, wg, wo, m, True, 1, 3, 1, 0, dm, 1.25)
        b = f4.pwa_fwd4(w16, v, y, wg, wo, m, True, 3, ctas, dm, 1.25)
        torch.cuda.synchronize()
        b2 = f4.pwa_fwd4(w16, v, y, wg, wo, m, True, 3, ctas, dm, 1.25)
        r = ref64(w16, v, y, wg, wo, m, dm, 1.25)
        emit(dict(N=N, S=S_, ctas=ctas, o_equal=bool((a[1] == b[1]).all()), out_diff_frac=float((a[0] != b[0]).float().mean()),
                  deterministic=bool((b[0] == b2[0]).all()), err3=rel(a[0], r), err4=rel(b[0], r), max3=float((a[0].double() - r).abs().max()), max4=float((b[0].double() - r).abs().max())))
    w16, v, y, wg, wo, m = mk(N, S)
    us3 = t(lambda: f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0))
    for nst in (3, 2):
        us4 = t(lambda: f4.pwa_fwd4(w16, v, y, wg, wo, m, False, nst, 0, None, 1.0))
        emit(dict(N=N, S=S, nst=nst, fwd3_us=round(us3, 1), fwd4_us=round(us4, 1)))
