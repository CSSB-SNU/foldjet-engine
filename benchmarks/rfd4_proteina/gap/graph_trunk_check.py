"""Real recycle loop on CUDA graphs vs eager: upstream's own ``LocalLatentsTransformer._run_trunk`` source (extracted verbatim with ast,
so its statements run unchanged) with the engine trunk eager, against ``rfd4_graph.GraphedTrunk.run_trunk``. Several training steps with
varying n_recycle (incl. 1 and 9), the upstream condition draw (torch.rand on the global generator, both sides seeded the same), a cond
factory re-run between cycles, s_init / z_init / c carrying gradients from feature Linears, a loss on s, then an AdamW step between
training steps. Compares s and every parameter gradient bitwise; also times both loops. B 2, N 256 (240 real), bf16-mixed."""
import ast, math, sys, time, types
from pathlib import Path
B_ = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(B_))
import _isolate  # noqa: E402
import torch  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
UP = B_.parent / "upstream/src/rfproteina"
pkg = types.ModuleType("rfproteina"); pkg.__path__ = [str(UP)]; sys.modules["rfproteina"] = pkg
u = types.ModuleType("rfproteina.utils"); u.__path__ = [str(UP / "utils")]; sys.modules["rfproteina.utils"] = u
c_ = types.ModuleType("rfproteina.utils.common"); c_.exists = lambda o: o is not None; c_.default = lambda o, d: o if o is not None else d
sys.modules["rfproteina.utils.common"] = c_
from rfproteina.nn.modules import norm as upnorm  # noqa: E402
from rfproteina.nn.modules.attn_n_transition import MultiheadAttnAndTransition  # noqa: E402
from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402
from rfproteina.nn.modules.seq_transition_af3 import Transition  # noqa: E402
import rfd4_engine, rfd4_tok, rfd4_graph  # noqa: E402
print("[env]", _isolate.check(), flush=True)

# upstream _run_trunk, verbatim
src = (UP / "nn/local_latents_transformer.py").read_text()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "LocalLatentsTransformer")
fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_run_trunk")
ns = {"torch": torch, "checkpoint": checkpoint, "RECYCLE_GRAD_DEPTHS": {"last": 1, "last2": 2}}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "upstream_run_trunk", "exec"), ns)
upstream_run_trunk = ns["_run_trunk"]
print("[upstream] _run_trunk extracted:", fn.lineno, "-", fn.end_lineno, flush=True)

dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 1024; torch._dynamo.config.recompile_limit = 1024
g = torch.Generator(device=dev).manual_seed(0)
def rnd(m):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))
    return m
B, N, D, DP, DC, L = 2, 256, 768, 384, 256, 14
F_SEQ, F_PAIR, F_COND = 64, 32, 64
upnorm.set_norm_type("rmsnorm_torch_fused"); mk = upnorm.make_norm

class CondFactory(torch.nn.Module):   # stand-in for the cond FeatureFactory: features + recycle_remaining
    def __init__(self):
        super().__init__(); self.lin = torch.nn.Linear(F_COND, DC); self.rem = torch.nn.Embedding(10, DC)
    def forward(self, inp):
        r = inp.get("recycle_remaining", 0)
        return self.lin(inp["x_cond"]) + self.rem.weight[r]

class Model(torch.nn.Module):   # the attributes _run_trunk touches, as LocalLatentsTransformer builds them (release config)
    def __init__(self):
        super().__init__()
        self.transformer_layers = torch.nn.ModuleList([rnd(MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=12, dim_cond=DC,
            residual_mha=True, residual_transition=True, parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True)) for _ in range(L)])
        self.pair_update_layers = torch.nn.ModuleList([rnd(PairReprUpdate(token_dim=D, pair_dim=DP, use_tri_mult=True, tri_mult_c=256,
            tri_mult_bias=False, pair_write="hadamard", checkpoint_tri_mult=False, tri_mult_backend="torch")) for _ in range(7)])
        self.cond_factory = rnd(CondFactory())
        self.transition_c_1, self.transition_c_2 = rnd(Transition(DC, expansion_factor=2)), rnd(Transition(DC, expansion_factor=2))
        self.s_cycle_norm, self.s_cycle_proj = mk(D), rnd(torch.nn.Linear(D, D, bias=False))
        self.z_cycle_norm, self.z_cycle_proj = mk(DP), rnd(torch.nn.Linear(DP, DP, bias=False))
        self.feat_s, self.feat_z = rnd(torch.nn.Linear(F_SEQ, D)), rnd(torch.nn.Linear(F_PAIR, DP))
        self.recycle_enabled, self.recycle_grad, self.recycle_checkpoint = True, "last", False
        self.condition_on_recycle_remaining, self.recycle_condition_probability = True, 0.5
model = Model().to(dev).train()
for blk in model.transformer_layers:   # upstream inits the output scales near zero; keep random weights but damp the residual growth
    with torch.no_grad():
        for sc in (blk.mhba.scale_output, blk.transition.scale_output):
            sc.to_adaln_zero_gamma[0].bias.fill_(-2.0)
for m in model.pair_update_layers:
    rfd4_engine.use_engine_trimul(m, backend="cuda"); rfd4_engine.use_engine_pair_transition(m); rfd4_engine.use_engine_pair_write(m)
for m in model.transformer_layers:
    rfd4_engine.use_engine_attn_bias(m)
rfd4_engine.use_trunk_shared_bias(model.transformer_layers); rfd4_tok.use_engine_token_block(model.transformer_layers)
CP = [torch.compile(m, dynamic=False) for m in model.pair_update_layers]
gt = rfd4_graph.GraphedTrunk(model, model.transformer_layers, model.pair_update_layers, CP)
model._trunk_step = lambda s, z, c, mask: gt.trunk(s, z, c, mask)   # the eager reference: upstream loop, engine trunk eager
PNAMES = [n for n, p in model.named_parameters() if p.requires_grad]
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4)

mask = (torch.arange(N, device=dev) < 240).expand(B, N).contiguous()
x_seq = torch.randn(B, N, F_SEQ, device=dev); x_pair = torch.randn(B, N, N, F_PAIR, device=dev).bfloat16()
x_cond = torch.randn(B, N, F_COND, device=dev)
inp_base = {"x_cond": x_cond}

def step(n_recycle, graphed, seed):
    for p in params: p.grad = None
    torch.manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        s_init = model.feat_s(x_seq) * mask[..., None]
        z_init = model.feat_z(x_pair) * (mask[:, :, None] & mask[:, None, :])[..., None]
        c = model.cond_factory(inp_base)
        c = model.transition_c_2(model.transition_c_1(c, mask), mask)
        inp = {**inp_base, "n_recycle": n_recycle}
        if graphed:
            s, z = gt.run_trunk(inp, s_init, z_init, c, mask)
        else:
            s, z = upstream_run_trunk(model, inp, s_init, z_init, c, mask)
    s.float().pow(2).mean().backward()
    return s.detach().clone(), z.detach().clone(), [p.grad.clone() if p.grad is not None else None for p in params]

def compare(a, b):
    s1, z1, g1 = a; s2, z2, g2 = b
    for nm, x, y in zip(PNAMES, g1, g2):
        if x is not None and y is not None and not torch.equal(x, y):
            print(f"    differs: {nm} shape {tuple(x.shape)} max rel {((x - y).abs().max() / (y.abs().max() + 1e-30)).item():.1e}", flush=True)
    bad = int(not torch.equal(s1, s2)) + int(not torch.equal(z1, z2))
    nb, worst, none = 0, 0.0, 0
    for x, y in zip(g1, g2):
        if (x is None) != (y is None): none += 1; continue
        if x is None: continue
        if not torch.equal(x, y):
            nb += 1; worst = max(worst, ((x - y).abs().max() / (y.abs().max() + 1e-30)).item())
    return bad, nb, worst, none, sum(x is not None for x in g1)

def timed(fn, it=3):
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.time() - t0) / it * 1e3

ok = True
for k, n in enumerate([1, 3, 9, 2, 5, 1]):
    ref = step(n, False, 1000 + k)
    gra = step(n, True, 1000 + k)
    bad, nb, worst, none, ng = compare(ref, gra)
    ok &= bad == 0 and nb == 0 and none == 0
    print(f"[step {k}] n_recycle {n}: s/z differ {bad}/2, param grads differ {nb}/{ng} (max rel {worst:.1e}), grad presence mismatch {none}", flush=True)
    for p, gr_ in zip(params, ref[2]): p.grad = gr_   # the optimizer step on the eager gradients (both paths see the new weights)
    opt.step()
print(f"[verdict] graphed recycle loop == upstream eager loop on every step: {ok}", flush=True)
for n in (1, 3):
    te = timed(lambda: step(n, False, 7)); tg = timed(lambda: step(n, True, 7))
    print(f"[time] n_recycle {n}: upstream loop eager {te:.1f} ms, graphed {tg:.1f} ms (step incl. features, cond, loss, backward)", flush=True)
print("[done]", flush=True)
