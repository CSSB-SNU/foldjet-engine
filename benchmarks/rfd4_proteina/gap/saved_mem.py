"""What the engine training pass keeps for backward, by module: one grad pass (recycle projections + 14 attention blocks + 7 pair updates,
engine config) at B 1 N 256 under torch.autograd.graph.saved_tensors_hooks; every saved tensor is attributed to the innermost tagged
module running (attention block / its pair bias / PairReprUpdate / TriMul out / TriMul in / PairTransition), unique storages counted
once (largest view), sizes summed. Also prints the peak memory of the pass."""
import math, sys, types
from collections import defaultdict
from pathlib import Path
B_ = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(B_))
import _isolate  # noqa: E402
import torch  # noqa: E402
UP = B_.parent / "upstream/src/rfproteina"
pkg = types.ModuleType("rfproteina"); pkg.__path__ = [str(UP)]; sys.modules["rfproteina"] = pkg
u = types.ModuleType("rfproteina.utils"); u.__path__ = [str(UP / "utils")]; sys.modules["rfproteina.utils"] = u
c_ = types.ModuleType("rfproteina.utils.common"); c_.exists = lambda o: o is not None; c_.default = lambda o, d: o if o is not None else d
sys.modules["rfproteina.utils.common"] = c_
from rfproteina.nn.modules import norm as upnorm  # noqa: E402
from rfproteina.nn.modules.attn_n_transition import MultiheadAttnAndTransition  # noqa: E402
from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402
import rfd4_engine, rfd4_tok  # noqa: E402
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
N, D, DP, L = 256, 768, 384, 14
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 1024
upnorm.set_norm_type("rmsnorm_torch_fused"); mk = upnorm.make_norm
attn = [MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=12, dim_cond=256, residual_mha=True, residual_transition=True,
        parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True).to(dev) for _ in range(L)]
pairs = [PairReprUpdate(token_dim=D, pair_dim=DP, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False, pair_write="hadamard",
         checkpoint_tri_mult=False, tri_mult_backend="cuequivariance").to(dev) for _ in range(7)]
recyc = torch.nn.ModuleDict({"sn": mk(D), "sp": torch.nn.Linear(D, D, bias=False), "zn": mk(DP), "zp": torch.nn.Linear(DP, DP, bias=False)}).to(dev)
for m in pairs:
    rfd4_engine.use_engine_trimul(m, backend="cuda"); rfd4_engine.use_engine_pair_transition(m); rfd4_engine.use_engine_pair_write(m)
for m in attn:
    rfd4_engine.use_engine_attn_bias(m)
rfd4_engine.use_trunk_shared_bias(attn); rfd4_tok.use_engine_token_block(attn)
stack = []
def tag(mod, name):
    mod.register_forward_pre_hook(lambda *a: stack.append(name))
    mod.register_forward_hook(lambda *a: (stack.pop(), None)[1])   # a forward hook returning non-None replaces the output
for i, m in enumerate(attn): tag(m, "attention block (token side)")
for m in pairs:
    tag(m, "pair update: write + glue")
    tag(m.tri_mult_out, "TriMul outgoing"); tag(m.tri_mult_in, "TriMul incoming")
PT_LABEL = "PairTransition"
import foldjet_engine.kernels.rfd4_pair_transition.cuda.ops as PTO
_pt = PTO.pair_transition
def pt_tagged(*a, **k):
    stack.append(PT_LABEL)
    try: return _pt(*a, **k)
    finally: stack.pop()
PTO.pair_transition = pt_tagged
seen = {}
def pack(t):
    lab = stack[-1] if stack else "pair bias (shared) + recycle + other"
    key = t.untyped_storage().data_ptr()
    nbytes = t.untyped_storage().nbytes()
    if key not in seen or seen[key][1] < nbytes:
        seen[key] = (lab, nbytes, tuple(t.shape), t.dtype)
    return t
mask = (torch.arange(N, device=dev) < 240).expand(B, N).contiguous()
s0 = torch.randn(B, N, D, device=dev).bfloat16().requires_grad_(); z0 = torch.randn(B, N, N, DP, device=dev).bfloat16().requires_grad_()
cc = torch.randn(B, N, 256, device=dev).bfloat16().requires_grad_()
CP = pairs   # eager: the module tags are Python hooks (dynamo would trace them); the engine kernels save the same either way
groups = rfd4_engine.trunk_groups(L)
def grad_pass(hooks):
    import contextlib
    ctx = torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t) if hooks else contextlib.nullcontext()
    with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
        s = s0 + recyc["sp"](recyc["sn"](s0.detach())); z = (z0 + recyc["zp"](recyc["zn"](z0.detach()))).contiguous()
        cm = rfd4_tok.cond_mods(attn, cc)
        for grp in groups:
            biases, z = rfd4_engine.shared_biases(z, mask, [attn[i] for i in grp])
            for i, bb in zip(grp, biases):
                s = attn[i](s, bb, cm[i], mask)
            if grp[-1] < L - 1:
                z = CP[grp[-1] // 2](s, z, mask)
    return s
for _ in range(2):
    grad_pass(False).float().pow(2).mean().backward()
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
s = grad_pass(True)
torch.cuda.synchronize(); after_fwd = torch.cuda.memory_allocated()
s.float().pow(2).mean().backward(); torch.cuda.synchronize()
peak = torch.cuda.max_memory_allocated()
by = defaultdict(float); big = defaultdict(list)
for key, (lab, nb, shape, dt) in seen.items():
    by[lab] += nb
    if nb > 8 << 20: big[lab].append((nb, shape, str(dt).replace("torch.", "")))
tot = sum(by.values())
pair_unit = B * N * N * DP * 2
print(f"== B {B} N {N}: saved for backward {tot / 2**30:.2f} GiB ({tot / pair_unit:.1f} pair-sized bf16 tensors of {pair_unit / 2**20:.0f} MiB); "
      f"live after forward {(after_fwd - base) / 2**30:.2f} GiB; peak of the pass {(peak - base) / 2**30:.2f} GiB above the start", flush=True)
for lab, v in sorted(by.items(), key=lambda kv: -kv[1]):
    print(f"  {v / 2**30:6.2f} GiB  {v / pair_unit:5.1f} units  {lab}", flush=True)
    agg = defaultdict(lambda: [0, 0])
    for nb, shape, dt in big[lab]:
        agg[(shape, dt)][0] += nb; agg[(shape, dt)][1] += 1
    for (shape, dt), (nb, cnt) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:6]:
        print(f"        {nb / 2**30:6.2f} GiB  x{cnt:3d}  {dt:8s} {shape}", flush=True)
print("[done]", flush=True)
