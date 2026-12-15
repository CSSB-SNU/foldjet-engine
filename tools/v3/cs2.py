"""one job: pwa_fwd3 cluster size 2 vs 1 at odd 64-multiples (bit equality incl. o and dropout mask, time over S), the module table
(old = ODD_CS2 False, new, pytorch) and the GPU tests. usage: python cs2.py OUT_PREFIX [kernel]"""
import json, os, subprocess, sys, time
T0 = time.time()
pre = sys.argv[1]
if len(sys.argv) > 2:
    import torch
    from foldjet_engine.kernels.integrations import pwa_train as P
    f3 = P._k()["fwd3"]
    H, C, D, dev = 8, 32, 64, "cuda"
    out = open(pre + "_k.jsonl", "a")
    def emit(r): out.write(json.dumps(r) + "\n"); out.flush(); print(r, flush=True)
    def t(fn, n=20):
        for _ in range(4): fn()
        torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
        for a, b in ev: a.record(); fn(); b.record()
        torch.cuda.synchronize(); ms = sorted(a.elapsed_time(b) for a, b in ev); return round(ms[len(ms) // 2] * 1000, 1)
    def mk(N, S):
        g = torch.Generator(device=dev).manual_seed(0)
        r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.5).bfloat16()
        w16 = torch.softmax(torch.randn(H, N, N, device=dev, generator=g), -1).bfloat16()
        return w16, r(H, N, S * C), r(S, N, D), r(H * C, D), r(D, H * C), r(S, N, D)
    for N in (320, 448):
        for S in (4, 12, 260, 384):
            w16, v, y, wg, wo, m = mk(N, S)
            dm = (torch.rand(N, D, device=dev) > 0.1).bfloat16()
            a = f3.pwa_fwd3(w16, v, y, wg, wo, m, True, 1, 3, 1, 0, dm, 1.25)
            same = all(bool((x == z).all()) for _ in range(3) for x, z in zip(a, f3.pwa_fwd3(w16, v, y, wg, wo, m, True, 1, 3, 2, 0, dm, 1.25)))
            emit(dict(N=N, S=S, bit_identical_out_and_o=same))
    for S in (128, 384, 512, 1024, 2048):
        for N in (192, 256, 320, 384, 448, 512):
            if S == 2048 and N > 448: continue
            w16, v, y, wg, wo, m = mk(N, S)
            rec = dict(N=N, S=S, cs1=t(lambda: f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 1, 0, None, 1.0)))
            if N % 128 == 64:
                rec["cs2"] = t(lambda: f3.pwa_fwd3(w16, v, y, wg, wo, m, False, 1, 3, 2, 0, None, 1.0))
            emit(rec)
            del w16, v, y, wg, wo, m
            torch.cuda.empty_cache()
    sys.exit(0)

W = os.path.abspath("../..")
def run(tag, cmd, limit, env=None, cwd=None):
    left = 570 - (time.time() - T0)
    if left < 40:
        print(tag, "skipped (budget)", flush=True)
        return
    try:
        r = subprocess.run(cmd, timeout=min(limit, left), env=env, cwd=cwd)
        print(tag, "rc", r.returncode, flush=True)
    except subprocess.TimeoutExpired:
        print(tag, "TIMEOUT", flush=True)
run("kernel", [sys.executable, "-u", "cs2.py", pre, "kernel"], 150)
run("pytest", [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider", "tests/gpu/test_len64_apb_pwa_h100.py"], 150, cwd=W)
env = dict(os.environ, BAL_FLAGS="foldjet_engine.kernels.integrations.pwa_train:ODD_CS2", TM_BUDGET="170")
spec = 'MSAPairWeightedAveraging|{"d_msa":64,"d_pair":128,"d_hidden":32}|320,448,384,256,512,192,128'
run("table", [sys.executable, "-u", "table.py", pre + "_t.jsonl", spec], 200, env=env)
run("owed", [sys.executable, "-m", "foldjet_engine.judge", "--gpu", "h100_sm90", "owed"], 100, cwd=W)
