"""Two release attention blocks reading the same pair z, then a downstream consumer of z (as the pair update), B 4 N 256 bf16-mixed:
upstream (each block its own pair_norm + to_bias, autograd adds the three dz) vs engine shared bias (one pass for both blocks, dz of the
consumer added in the bias backward kernel). Errors vs an fp64 gold of the same weights, engine / upstream ratio; GPU kernel time."""
import copy, math, sys, types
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
Bn, N, DP = 4, 256, 384
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 2
mask = (torch.arange(N, device=dev) < 240).expand(Bn, N).contiguous()
x = torch.randn(Bn, N, 768, device=dev).bfloat16(); z = (torch.randn(Bn, N, N, DP, device=dev) * (mask[:, :, None] & mask[:, None, :])[..., None]).bfloat16()
cond = torch.randn(Bn, N, 256, device=dev).bfloat16()
gy = torch.randn(Bn, N, 768, device=dev).bfloat16(); gz_ = torch.randn(Bn, N, N, DP, device=dev).bfloat16()
upnorm.set_norm_type("rmsnorm_torch_fused")
ups = [rnd(MultiheadAttnAndTransition(dim_token=768, dim_pair=DP, nheads=12, dim_cond=256, residual_mha=True, residual_transition=True,
                                      parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True).to(dev)) for _ in range(NB)]
ens = copy.deepcopy(ups)
for e in ens: rfd4_engine.use_engine_attn_bias(e)
rfd4_engine.use_trunk_shared_bias(ens)
MODS = "mods" in sys.argv[2:]
if MODS: rfd4_engine.use_block_mods(ens)

def run_up(blocks, dtype, mixed, A=None):
    A = A or blocks
    xx, zz = x.detach().to(dtype).clone().requires_grad_(), z.detach().to(dtype).clone().requires_grad_()
    for b in blocks: b.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        s = xx
        for blk in A: s = blk(s, zz, cond.to(dtype), mask)
        zo = zz * 1.0
    (s.float() * gy.float()).sum().backward(retain_graph=False) if False else torch.autograd.backward([s, zo], [gy.to(s.dtype), gz_.to(zo.dtype)])
    return [s.detach().double(), xx.grad.double(), zz.grad.double()] + [p.grad.double() if p.grad is not None else torch.zeros_like(p, dtype=torch.float64) for b in blocks for p in b.parameters()]
def run_en(blocks, A=None):
    A = A or blocks
    xx, zz = x.detach().clone().requires_grad_(), z.detach().clone().requires_grad_()
    for b in blocks: b.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        biases, z2 = rfd4_engine.shared_biases(zz, mask, blocks)
        cm = rfd4_engine.cond_mods(blocks, cond) if MODS else [cond] * len(blocks)
        s = xx
        for blk, bb, cb in zip(A, biases, cm): s = blk(s, bb, cb, mask)
        zo = z2 * 1.0
    torch.autograd.backward([s, zo], [gy, gz_])
    return [s.detach().double(), xx.grad.double(), zz.grad.double()] + [p.grad.double() if p.grad is not None else torch.zeros_like(p, dtype=torch.float64) for b in blocks for p in b.parameters()]
names = ["y", "dx", "dz"] + [f"b{k}.{n}" for k in range(NB) for n, _ in ups[0].named_parameters()]
gold_b = [copy.deepcopy(b).double() for b in ups]
orig = upnorm._compiled_rms_norm; upnorm._compiled_rms_norm = upnorm._rms_norm_preserve_dtype
gold = run_up(gold_b, torch.float64, False)
upnorm._compiled_rms_norm = orig
ru, re_ = run_up(ups, torch.bfloat16, True), run_en(ens)
worst = 0.0
for n, gd, a, b in zip(names, gold, ru, re_):
    sc = gd.abs().max().item() or 1.0
    eu, ee = (a - gd).abs().max().item() / sc, (b - gd).abs().max().item() / sc
    r = ee / eu if eu > 0 else (0.0 if ee == 0 else float("inf"))
    if n in ("y", "dx", "dz") or "to_bias" in n or "pair_norm" in n or "norm_cond" in n or "to_gamma.0.weight" in n or "to_beta" in n:
        print(f"  {n:32s} up {eu:.2e} eng {ee:.2e} ratio {r:.2f}", flush=True)
    worst = max(worst, r if eu > 1e-6 else 0)
print(f"[acc] {NB} blocks: worst engine/upstream error ratio {worst:.2f}", flush=True)
cu = [torch.compile(b, dynamic=False) for b in ups]; ce = [torch.compile(b, dynamic=False) for b in ens]
def ksum(f, it=5):
    for _ in range(3): f()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(it): f()
        torch.cuda.synchronize()
    return sum(e.device_time for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA) / it
def ev_up():
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        s = x
        for blk in cu: s = blk(s, z, cond, mask)
def ev_en():
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        biases, _ = rfd4_engine.shared_biases(z, mask, ens)
        cm = rfd4_engine.cond_mods(ens, cond) if MODS else [cond] * len(ens)
        s = x
        for blk, bb, cb in zip(ce, biases, cm): s = blk(s, bb, cb, mask)
print(f"[speed] {NB} blocks eval kernel sum: upstream {ksum(ev_up):.0f} us, engine {ksum(ev_en):.0f} us", flush=True)
print(f"[speed] {NB} blocks + z consumer train kernel sum: upstream {ksum(lambda: run_up(ups, torch.bfloat16, True, cu)):.0f} us, engine {ksum(lambda: run_en(ens, ce)):.0f} us", flush=True)
print("[done]", flush=True)
