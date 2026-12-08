"""Engine Transition (SwiGLU, d 384, n 2, cuda) vs the RFD4 PairTransition kernels (LN + 384->768 ReLU + 768->384, biases, mask), both on
x [4, 256, 256, 384] bf16 (M = 262144 rows), eval and train fwd+bwd: CUDA-event medians and effective TFLOP/s."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import _isolate  # noqa: E402
import torch  # noqa: E402
from foldjet_engine.modules.transition import Transition  # noqa: E402
from foldjet_engine.kernels.rfd4_pair_transition.cuda.ops import pair_transition  # noqa: E402
dev = torch.device("cuda"); B, N, D = 4, 256, 384; M = B * N * N
def t(f, it=20):
    for _ in range(4): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(it):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]
x = torch.randn(B, N, N, D, device=dev).bfloat16(); gy = torch.randn_like(x)
tr_mod = Transition(D, n=2, master_weights=True).to(dev).set_backend("cuda")
def ev1():
    with torch.no_grad(): tr_mod(x)
def tr1():
    xx = x.detach().requires_grad_(); tr_mod(xx).backward(gy)
f_sw = 2 * M * D * (2 * 2 * D) + 2 * M * (2 * D) * D            # expand a|b + squeeze
m = (torch.arange(N, device=dev) < 240); pm = (m[:, None] & m[None, :]).expand(B, N, N).to(torch.bfloat16).contiguous()
g, bt = (1 + 0.1 * torch.randn(D, device=dev)).requires_grad_(), (0.1 * torch.randn(D, device=dev)).requires_grad_()
w1, b1 = (torch.randn(2 * D, D, device=dev) / math.sqrt(D)).requires_grad_(), torch.zeros(2 * D, device=dev, requires_grad=True)
w2, b2 = (torch.randn(D, 2 * D, device=dev) / math.sqrt(2 * D)).requires_grad_(), torch.zeros(D, device=dev, requires_grad=True)
def ev2():
    with torch.no_grad(): pair_transition(x, pm, g, bt, w1, b1, w2, b2)
def tr2():
    xx = x.detach().requires_grad_(); pair_transition(xx, pm, g, bt, w1, b1, w2, b2).backward(gy)
f_pt = 2 * M * D * (2 * D) * 2
for name, ev, tr, f in (("engine Transition SwiGLU d384 n2", ev1, tr1, f_sw), ("RFD4 PairTransition d384 x2", ev2, tr2, f_pt)):
    te, tt = t(ev), t(tr)
    print(f"[transition] {name:36s} eval {te:.3f} ms ({f / te / 1e9:.0f} TFLOP/s)   train {tt:.3f} ms ({3 * f / tt / 1e9:.0f} TFLOP/s)", flush=True)
print("[done]", flush=True)
