"""The two trunk passes of the release step on the engine config (7 PairReprUpdate: engine TriMul + PairTransition; 14 upstream attention
blocks, optionally with the engine pair bias), B 4 N 256, bf16-mixed, per-block torch.compile as the release:
  no-grad pass  recycle proj + 14 attn + 7 pair      (x 2.05 per step)
  grad pass     the same, fwd + bwd                   (x 1)
Per pass: wall (events), GPU kernel sum, and the same pass captured whole in one CUDA graph. argv: flags (attnbias)."""
import math, os, sys, time, types
from pathlib import Path
B = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(B))
import _isolate  # noqa: E402
import torch  # noqa: E402
pkg = types.ModuleType("rfproteina"); pkg.__path__ = [str(B.parent / "upstream/src/rfproteina")]; sys.modules["rfproteina"] = pkg
u = types.ModuleType("rfproteina.utils"); u.__path__ = [str(B.parent / "upstream/src/rfproteina/utils")]; sys.modules["rfproteina.utils"] = u
c = types.ModuleType("rfproteina.utils.common"); c.exists = lambda o: o is not None; c.default = lambda o, d: o if o is not None else d
sys.modules["rfproteina.utils.common"] = c
from rfproteina.nn.modules import norm as upnorm  # noqa: E402
from rfproteina.nn.modules.attn_n_transition import MultiheadAttnAndTransition  # noqa: E402
from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402
import rfd4_engine  # noqa: E402
print("[env]", _isolate.check(), flush=True)
flags = set(sys.argv[1:])
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 512; torch._dynamo.config.recompile_limit = 512
g = torch.Generator(device=dev).manual_seed(0)
def rnd(m):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))
    return m
Bn, N, D, DP = 4, 256, 768, 384
upnorm.set_norm_type("rmsnorm_torch_fused"); mk = upnorm.make_norm
attn = [rnd(MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=12, dim_cond=256, residual_mha=True, residual_transition=True,
        parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True).to(dev)) for _ in range(14)]
pairs = [rnd(PairReprUpdate(token_dim=D, pair_dim=DP, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False, pair_write="hadamard",
         checkpoint_tri_mult=False, tri_mult_backend="torch").to(dev)) for _ in range(7)]
for m in pairs:
    rfd4_engine.use_engine_trimul(m, backend="cuda"); rfd4_engine.use_engine_pair_transition(m)
if "attnbias" in flags or "shared" in flags:
    print("attn bias patched", sum(rfd4_engine.use_engine_attn_bias(m) for m in attn), flush=True)
if "shared" in flags:
    rfd4_engine.use_trunk_shared_bias(attn)
GROUPS = rfd4_engine.trunk_groups(14)
recyc = torch.nn.ModuleDict({"sn": mk(D), "sp": torch.nn.Linear(D, D, bias=False), "zn": mk(DP), "zp": torch.nn.Linear(DP, DP, bias=False)}).to(dev); rnd(recyc)
A = [torch.compile(m, dynamic=False) for m in attn]; P = [torch.compile(m, dynamic=False) for m in pairs]
params = [p for m in (*attn, *pairs, recyc) for p in m.parameters() if p.requires_grad]
mask = (torch.arange(N, device=dev) < 240).expand(Bn, N).contiguous()
pm = (mask[:, :, None] & mask[:, None, :])[..., None]
s0 = torch.randn(Bn, N, D, device=dev).bfloat16() * mask[..., None]; z0 = (torch.randn(Bn, N, N, DP, device=dev) * pm).bfloat16()
cc0 = torch.randn(Bn, N, 256, device=dev).bfloat16()
s_in, z_in = s0.clone(), z0.clone()
ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
def recycle(s, z):
    with ac():
        return s0 + recyc["sp"](recyc["sn"](s)), (z0 + recyc["zp"](recyc["zn"](z))).contiguous()
def trunk(s, z):
    with ac():
        if "shared" in flags:
            for grp in GROUPS:
                biases, z = rfd4_engine.shared_biases(z, mask, [attn[i] for i in grp])
                for i, bb in zip(grp, biases):
                    s = A[i](s, bb, cc0, mask)
                if grp[-1] < 13:
                    z = P[grp[-1] // 2](s, z, mask)
            return s, z
        for i in range(14):
            s = A[i](s, z, cc0, mask)
            if i < 13 and i % 2 == 0:
                z = P[i // 2](s, z, mask)
    return s, z
def ng():
    with torch.no_grad():
        s, z = recycle(s_in, z_in)
        return trunk(s, z)
def gp():
    if GRAD_NONE:
        for p in params: p.grad = None
    s, z = recycle(s_in, z_in)
    s, z = trunk(s, z)
    (s.float().pow(2).mean() + z.float().pow(2).mean()).backward()
GRAD_NONE = True

def timed(f, it=6):
    for _ in range(3): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(it):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); f(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    return sorted(ts)[len(ts) // 2]
def ksum(f):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        f(); torch.cuda.synchronize()
    return sum(e.device_time for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA) / 1e3
t0 = time.time()
def _main():
    global GRAD_NONE
    for name, f in (("no-grad pass", ng), ("grad pass", gp)):
        w = timed(f); k = ksum(f)
        print(f"[pass] {name:13s} wall {w:7.2f} ms   kernel sum {k:7.2f} ms   idle {w - k:6.2f} ms  (t={time.time() - t0:.0f}s)", flush=True)
    GRAD_NONE = False
    for p in params:
        p.grad = torch.zeros_like(p)
    # whole-pass CUDA graphs (static inputs s_in / z_in; param grads accumulate into the preallocated .grad)
    for name, f in (("no-grad pass", ng), ("grad pass", gp)):
        try:
            st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(3): f()
            torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                f()
            w = timed(gr.replay)
            print(f"[graph] {name:13s} wall {w:7.2f} ms  (t={time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[graph] {name} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    print("[done]", flush=True)


if not os.environ.get("WP_SETUP_ONLY"):
    _main()
