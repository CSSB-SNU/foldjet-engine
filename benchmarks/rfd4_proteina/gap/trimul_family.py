"""Engine TriMul (cuda) one direction, B 4 L 256 (240 real), bf16, train fwd+bwd and eval, at (pair, hidden) = (256,256), (384,384), (384,256):
CUDA-event times (median of 20, back-to-back) and effective TFLOP/s from the op count of the algorithm (projections, gate, contraction,
output projection; backward = 2x forward GEMMs + the K1 recompute)."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import _isolate  # noqa: E402
import torch  # noqa: E402
from foldjet_engine.modules import TriangleMultiplication  # noqa: E402
dev = torch.device("cuda"); B, N = 4, 256
mask = (torch.arange(N, device=dev) < 240).expand(B, N).contiguous()
def flops(d, h):
    M = B * N * N
    fwd = 2 * M * d * 4 * h + 2 * M * d * d + 2 * M * h * d + 2 * B * h * N ** 3
    return fwd, 2 * fwd + 2 * M * d * 4 * h
def t(f, it=20):
    for _ in range(4): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(it):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]
for d, h in ((256, 256), (384, 384), (384, 256)):
    m = TriangleMultiplication(d, d_hidden=h, outgoing=True, p_drop=0.0).to(dev).float()
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * torch.randn_like(p))
    m.set_master_weights(); m.set_backend("cuda")
    z = (torch.randn(B, N, N, d, device=dev) * (mask[:, :, None] & mask[:, None, :])[..., None]).bfloat16()
    gy = torch.randn_like(z)
    def ev():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): m(z, mask)
    def tr():
        zz = z.detach().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16): y = m(zz, mask)
        y.backward(gy)
    te, tt = t(ev), t(tr)
    fe, ft = flops(d, h)
    print(f"[trimul] pair {d} hidden {h}: eval {te:.3f} ms ({fe / te / 1e9:.0f} TFLOP/s)   train {tt:.3f} ms ({(fe + ft) / tt / 1e9:.0f} TFLOP/s)", flush=True)
print("[done]", flush=True)
