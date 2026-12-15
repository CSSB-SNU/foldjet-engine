"""CPU only: the balanced packaged units compile (no load, no device)."""
import sys, time
from types import SimpleNamespace
from foldjet_engine.kernels.trimul_inproj.cuda import h100_inference as HI, h100_b200style_balance as B, _h100_runtime as T
T.load_unit = lambda path, name: SimpleNamespace(path=path, name=name)
inc = B.unit_headers()
print("headers", inc, flush=True)
for cz, ch in [tuple(int(v) for v in a.split(",")) for a in sys.argv[1:]]:
    t = time.time()
    u = HI._Kernels._build_unit(SimpleNamespace(native_residual=False), cz, ch, inc, "bal_%d_%d")
    print("OK", cz, ch, u.path, round(time.time() - t), "s", flush=True)
