"""driver (one 10-min job, each stage in its own process with a hang guard): python bench5.py OUT_PREFIX
stage 1 kernel agreement / time (bench4), stage 2 module table old (pwa_fwd3) / new / pytorch, stage 3 the GPU tests."""
import os, subprocess, sys, time
pre = sys.argv[1]
T0 = time.time()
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
for N in ("192", "320", "448"):
    run("bench4 " + N, [sys.executable, "-u", "bench4.py", pre + "_k.jsonl", N], 120)
env = dict(os.environ, BAL_FLAGS="foldjet_engine.kernels.integrations.pwa_train:PWA_FWD4", TM_BUDGET="200")
spec = 'MSAPairWeightedAveraging|{"d_msa":64,"d_pair":128,"d_hidden":32}|192,128,256,320,384,448,512'
run("table", [sys.executable, "-u", "table.py", pre + "_t.jsonl", spec], 230, env=env)
W = os.path.abspath(os.path.join(os.getcwd(), "../.."))
run("pytest", [sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", "tests/gpu/test_pwa_fwd4_h100.py"], 250, cwd=W)
