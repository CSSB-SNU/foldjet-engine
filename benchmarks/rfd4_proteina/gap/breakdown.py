"""Where the engine-config training step spends time: one trunk attention block (upstream, compiled) and one PairReprUpdate (engine TriMul +
PairTransition, compiled), eval and train, B 4 N 256 pair 384 bf16-mixed. Per case: wall time (events), sum of GPU kernel time, number of
kernels, and the top kernels. The difference wall - kernel sum is GPU idle (launch / CPU overhead)."""
import math, sys, types
from collections import defaultdict
from pathlib import Path
B = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(B))
import _isolate  # noqa: E402
import torch  # noqa: E402
pkg = types.ModuleType("rfproteina"); pkg.__path__ = [str(B.parent / "upstream/src/rfproteina")]; sys.modules["rfproteina"] = pkg
u = types.ModuleType("rfproteina.utils"); u.__path__ = [str(B.parent / "upstream/src/rfproteina/utils")]; sys.modules["rfproteina.utils"] = u
c = types.ModuleType("rfproteina.utils.common"); c.exists = lambda o: o is not None; c.default = lambda o, d: o if o is not None else d
sys.modules["rfproteina.utils.common"] = c
from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402
from rfproteina.nn.modules.attn_n_transition import MultiheadAttnAndTransition  # noqa: E402
from rfproteina.nn.modules.norm import set_norm_type  # noqa: E402
import rfd4_engine  # noqa: E402
print("[env]", _isolate.check(), flush=True)
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 512
g = torch.Generator(device=dev).manual_seed(0)
def rnd(m):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))
    return m
Bn, N = 4, 256
mask = (torch.arange(N, device=dev) < 240).expand(Bn, N).contiguous()
x = torch.randn(Bn, N, 768, device=dev).bfloat16(); z = (torch.randn(Bn, N, N, 384, device=dev) * (mask[:, :, None] & mask[:, None, :])[..., None]).bfloat16()
cond = torch.randn(Bn, N, 256, device=dev).bfloat16()
set_norm_type("rmsnorm_torch_fused")
m = rnd(PairReprUpdate(token_dim=768, pair_dim=384, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False, pair_write="hadamard",
                       checkpoint_tri_mult=False, tri_mult_backend="torch").to(dev))
rfd4_engine.use_engine_trimul(m, backend="cuda"); rfd4_engine.use_engine_pair_transition(m)
t = rnd(MultiheadAttnAndTransition(dim_token=768, dim_pair=384, nheads=12, dim_cond=256, residual_mha=True, residual_transition=True,
                                   parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True).to(dev))
import os
MODE = os.environ.get("MODE") or None
if "attnbias" in sys.argv[1:]:
    print("attn bias patched", rfd4_engine.use_engine_attn_bias(t), flush=True)
ONLY = os.environ.get("ONLY", "")
cases = [("pair", torch.compile(m, dynamic=False), lambda mm, xx, zz: mm(xx, zz, mask), True),
         ("attn", torch.compile(t, dynamic=False, mode=MODE), lambda mm, xx, zz: mm(xx, zz, cond, mask), False)]
cases = [c_ for c_ in cases if not ONLY or c_[0] == ONLY]
def go(mm, f, train, out_is_z):
    xx, zz = x.detach().requires_grad_(train), z.detach().requires_grad_(train)
    with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16):
        y = f(mm, xx, zz)
    if train:
        y.backward(torch.ones_like(y))
for name, mm, f, oz in cases:
    for train in (False, True):
        for _ in range(4):
            go(mm, f, train, oz)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(20):
            go(mm, f, train, oz)
        e1.record(); torch.cuda.synchronize(); wall = e0.elapsed_time(e1) / 20 * 1e3
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                go(mm, f, train, oz)
            torch.cuda.synchronize()
        ks = defaultdict(float); kn = defaultdict(int); n = 0
        for ev in prof.events():
            if ev.device_type == torch.autograd.DeviceType.CUDA:
                ks[ev.name[:100]] += ev.device_time / 10.0; kn[ev.name[:100]] += 1; n += 1
        tot = sum(ks.values())
        print(f"== {name} {'train' if train else 'eval'}: wall {wall:.0f} us, kernel sum {tot:.0f} us, idle {wall - tot:.0f} us, {n / 10:.0f} kernels/call", flush=True)
        for k, v in sorted(ks.items(), key=lambda kv: -kv[1])[:30]:
            print(f"  {v:8.1f} us {100 * v / tot:5.1f} % x{kn[k] // 10:2d}  {k}", flush=True)
print("[done]", flush=True)
