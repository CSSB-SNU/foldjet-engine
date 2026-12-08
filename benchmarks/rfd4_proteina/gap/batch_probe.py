"""Largest training batch per pair length on one H100 (80 GB): the release trunk grad pass (recycle projections + 14 attention blocks +
7 pair updates, fwd + bwd of mean(s^2)) with the parameters, fp32 grads and two AdamW state tensors per parameter resident, as in a
training step. argv: side (release | engine), N, then batch sizes to try in order (stops at the first OOM). Prints peak memory per B."""
import copy, math, sys, types
from pathlib import Path
B_ = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(B_))
import _isolate  # noqa: E402
import torch  # noqa: E402
pkg = types.ModuleType("rfproteina"); pkg.__path__ = [str(B_.parent / "upstream/src/rfproteina")]; sys.modules["rfproteina"] = pkg
u = types.ModuleType("rfproteina.utils"); u.__path__ = [str(B_.parent / "upstream/src/rfproteina/utils")]; sys.modules["rfproteina.utils"] = u
c = types.ModuleType("rfproteina.utils.common"); c.exists = lambda o: o is not None; c.default = lambda o, d: o if o is not None else d
sys.modules["rfproteina.utils.common"] = c
from rfproteina.nn.modules import norm as upnorm  # noqa: E402
from rfproteina.nn.modules.attn_n_transition import MultiheadAttnAndTransition  # noqa: E402
from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402
import rfd4_engine, rfd4_tok  # noqa: E402
side, N, Bs = sys.argv[1], int(sys.argv[2]), [int(b) for b in sys.argv[3:]]
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 1024; torch._dynamo.config.recompile_limit = 1024
D, DP, L = 768, 384, 14
upnorm.set_norm_type("rmsnorm_torch_fused"); mk = upnorm.make_norm
attn = [MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=12, dim_cond=256, residual_mha=True, residual_transition=True,
        parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True).to(dev) for _ in range(L)]
pairs = [PairReprUpdate(token_dim=D, pair_dim=DP, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False, pair_write="hadamard",
         checkpoint_tri_mult=False, tri_mult_backend="cuequivariance").to(dev) for _ in range(7)]
recyc = torch.nn.ModuleDict({"sn": mk(D), "sp": torch.nn.Linear(D, D, bias=False), "zn": mk(DP), "zp": torch.nn.Linear(DP, DP, bias=False)}).to(dev)
eng = side == "engine"
if eng:
    for m in pairs:
        rfd4_engine.use_engine_trimul(m, backend="cuda"); rfd4_engine.use_engine_pair_transition(m); rfd4_engine.use_engine_pair_write(m)
    for m in attn:
        rfd4_engine.use_engine_attn_bias(m)
    rfd4_engine.use_trunk_shared_bias(attn); rfd4_tok.use_engine_token_block(attn)
    A = attn
else:
    A = [torch.compile(m, dynamic=False) for m in attn]
P = [torch.compile(m, dynamic=False) for m in pairs]
params = [p for m in (*attn, *pairs, recyc) for p in m.parameters() if p.requires_grad]
opt_state = [torch.zeros_like(p) for p in params for _ in range(2)]   # AdamW exp_avg / exp_avg_sq
print(f"[{side}] N {N}: params {sum(p.numel() for p in params) / 1e6:.0f} M, static {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
groups = rfd4_engine.trunk_groups(L)
for B in Bs:
    for p in params: p.grad = None
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        mask = (torch.arange(N, device=dev) < N - N // 16).expand(B, N).contiguous()
        s0 = torch.randn(B, N, D, device=dev).bfloat16().requires_grad_(); z0 = torch.randn(B, N, N, DP, device=dev).bfloat16().requires_grad_()
        cc = torch.randn(B, N, 256, device=dev).bfloat16().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = s0 + recyc["sp"](recyc["sn"](s0.detach())); z = (z0 + recyc["zp"](recyc["zn"](z0.detach()))).contiguous()
            if eng:
                cm = rfd4_tok.cond_mods(attn, cc)
                for grp in groups:
                    biases, z = rfd4_engine.shared_biases(z, mask, [attn[i] for i in grp])
                    for i, bb in zip(grp, biases):
                        s = A[i](s, bb, cm[i], mask)
                    if grp[-1] < L - 1:
                        z = P[grp[-1] // 2](s, z, mask)
            else:
                for i in range(L):
                    s = A[i](s, z, cc, mask)
                    if i < L - 1 and i % 2 == 0:
                        z = P[i // 2](s, z, mask)
        s.float().pow(2).mean().backward()
        torch.cuda.synchronize()
        print(f"[{side}] N {N} B {B}: OK, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        del s, z, s0, z0, cc
    except torch.OutOfMemoryError:
        print(f"[{side}] N {N} B {B}: OOM", flush=True)
        break
print("[done]", flush=True)
