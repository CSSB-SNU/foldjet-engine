"""Training-step speed with the real recycle loop: upstream ``_run_trunk`` (extracted verbatim) driving
  release  upstream blocks, per-block torch.compile (TriMul cuEquivariance with grad; its torch path without grad: cueq 0.12 inference
           segfaults at 384 / 256), SDPA attention
  engine   the engine trunk eager inside the upstream loop
  graph    rfd4_graph.GraphedTrunk.run_trunk (no-grad cycles from one CUDA graph, the grad cycle via make_graphed_callables)
A step = features (stand-in Linears) + cond + the recycle loop + loss on s + backward + AdamW; n_recycle per step drawn as the release
sampler (Poisson(3) clipped to [1, 9], numpy generator seeded 0x5EED0000 + global_step), the same sequence for every config.
argv: config, B, N. Prints mean ms per step over 12 steps after 3 warm-up steps, and the mean n_recycle."""
import ast, math, sys, time, types
from pathlib import Path
import numpy as np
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
cfg, B, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
import os as _os
import foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style as _HB
_HB.REGEN_PG = _os.environ.get("REGEN", "1") == "1"   # TriMul P / G regenerated in the backward instead of kept
print(f"[cfg] REGEN_PG {_HB.REGEN_PG}", flush=True)
src = (UP / "nn/local_latents_transformer.py").read_text()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "LocalLatentsTransformer")
fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_run_trunk")
ns = {"torch": torch, "checkpoint": checkpoint, "RECYCLE_GRAD_DEPTHS": {"last": 1, "last2": 2}}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "upstream_run_trunk", "exec"), ns)
upstream_run_trunk = ns["_run_trunk"]
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 1024; torch._dynamo.config.recompile_limit = 1024
g = torch.Generator(device=dev).manual_seed(0)
def rnd(m):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))
    return m
D, DP, DC, L = 768, 384, 256, 14
F_SEQ, F_PAIR, F_COND = 640, 108, 512
upnorm.set_norm_type("rmsnorm_torch_fused"); mk = upnorm.make_norm
class CondFactory(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.lin = torch.nn.Linear(F_COND, DC); self.rem = torch.nn.Embedding(10, DC)
    def forward(self, inp):
        return self.lin(inp["x_cond"]) + self.rem.weight[inp.get("recycle_remaining", 0)]
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_layers = torch.nn.ModuleList([rnd(MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=12, dim_cond=DC,
            residual_mha=True, residual_transition=True, parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True)) for _ in range(L)])
        self.pair_update_layers = torch.nn.ModuleList([rnd(PairReprUpdate(token_dim=D, pair_dim=DP, use_tri_mult=True, tri_mult_c=256,
            tri_mult_bias=False, pair_write="hadamard", checkpoint_tri_mult=False, tri_mult_backend="cuequivariance")) for _ in range(7)])
        self.cond_factory = rnd(CondFactory())
        self.transition_c_1, self.transition_c_2 = rnd(Transition(DC, expansion_factor=2)), rnd(Transition(DC, expansion_factor=2))
        self.s_cycle_norm, self.s_cycle_proj = mk(D), rnd(torch.nn.Linear(D, D, bias=False))
        self.z_cycle_norm, self.z_cycle_proj = mk(DP), rnd(torch.nn.Linear(DP, DP, bias=False))
        self.feat_s, self.feat_z = rnd(torch.nn.Linear(F_SEQ, D)), rnd(torch.nn.Linear(F_PAIR, DP))
        self.recycle_enabled, self.recycle_grad, self.recycle_checkpoint = True, "last", False
        self.condition_on_recycle_remaining, self.recycle_condition_probability = True, 0.5
model = Model().to(dev).train()
A, P = model.transformer_layers, model.pair_update_layers
if cfg == "release":
    import copy
    CA = [torch.compile(m, dynamic=False) for m in A]
    CP = [torch.compile(m, dynamic=False) for m in P]
    P_ng = [copy.deepcopy(m) for m in P]
    for m in P_ng:
        m.tri_mult_out.set_backend("torch"); m.tri_mult_in.set_backend("torch")
    CP_ng = [torch.compile(m, dynamic=False) for m in P_ng]
    def trunk(s, z, c, mask):
        PP = CP if torch.is_grad_enabled() else CP_ng
        for i in range(L):
            s = CA[i](s, z, c, mask)
            if i < L - 1 and i % 2 == 0:
                z = PP[i // 2](s, z, mask)
        return s, z
    model._trunk_step = trunk
else:
    for m in P:
        rfd4_engine.use_engine_trimul(m, backend="cuda"); rfd4_engine.use_engine_pair_transition(m); rfd4_engine.use_engine_pair_write(m)
    for m in A:
        rfd4_engine.use_engine_attn_bias(m)
    rfd4_engine.use_trunk_shared_bias(A); rfd4_tok.use_engine_token_block(A)
    CP = [torch.compile(m, dynamic=False) for m in P]
    gt = rfd4_graph.GraphedTrunk(model, A, P, CP)
    model._trunk_step = lambda s, z, c, mask: gt.trunk(s, z, c, mask)
# the frozen AE encoder (12 token blocks, layer_norm, cond 128, no pair bias), run once per step without grad, as in e2e_engine.py
upnorm.set_norm_type("layer_norm")
ae_blocks = [rnd(MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=12, dim_cond=128, residual_mha=True, residual_transition=True,
             parallel_mha_transition=False, use_attn_pair_bias=False, use_qkln=True).to(dev)).eval() for _ in range(12)]
upnorm.set_norm_type("rmsnorm_torch_fused")
for blk in ae_blocks:
    blk.requires_grad_(False)
ae_in = torch.randn(B, N, D, device=dev).bfloat16(); ae_c = torch.randn(B, N, 128, device=dev).bfloat16()
if cfg == "release":
    cae = [torch.compile(m, dynamic=False) for m in ae_blocks]
    def run_ae():
        s = ae_in
        for blk in cae:
            s = blk(s, None, ae_c, mask_ae)
        return s
else:
    from foldjet_engine.modules import rfd4_ae
    eng_ae = rfd4_ae.use_engine_ae(ae_blocks)
    def run_ae():
        return eng_ae(ae_in, ae_c, mask_ae)
# output heads (stand-in, the same on every config, as e2e_engine.py)
heads = torch.nn.ModuleDict({"lat": torch.nn.Sequential(mk(D), torch.nn.Linear(D, 32, bias=False)), "ca": torch.nn.Sequential(mk(D), torch.nn.Linear(D, 3, bias=False)),
         "seq": torch.nn.Sequential(mk(D), torch.nn.Linear(D, 147, bias=False)), "iq": torch.nn.Linear(D, D, bias=False), "ik": torch.nn.Linear(D, D, bias=False)}).to(dev); rnd(heads)
params = [p for m in (model, heads) for p in m.parameters() if p.requires_grad]
OPT = _os.environ.get("OPT", "upstream")
if OPT == "upstream":
    # the release optimizer step (rfproteina utils/optim_utils.build_optimizers, grouped_muon.GroupedMuon, proteina.py training step,
    # callbacks/default.yaml SimpleEMA): 2D matrices on GroupedMuon (match_rms_adamw), the rest + the excluded heads / factories on Adam,
    # gradient-norm clipping 1.0 per optimizer, then an EMA of the weights (AveragedModel, decay 0.999, buffers too) every step
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("grouped_muon", str(UP / "utils/grouped_muon.py")); _gm = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_gm)
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    import re as _re
    _excl = [_re.compile(p) for p in (r"_factory\.", r"^heads\.")]
    _named = [(f"model.{n}", p) for n, p in model.named_parameters()] + [(f"heads.{n}", p) for n, p in heads.named_parameters()]
    _muon, _adam = [], []
    for _n, _p in _named:
        if not _p.requires_grad: continue
        (_adam if (_p.ndim != 2 or any(r.search(_n) for r in _excl) or "cond_factory" in _n) else _muon).append(_p)
    _mt = _gm.GroupedMuon if all(_gm.supports_grouped_muon(p) for p in _muon) else torch.optim.Muon
    opts = [_mt(_muon, lr=1e-4, adjust_lr_fn="match_rms_adamw"), torch.optim.Adam(_adam, lr=1e-4)]
    print(f"[opt] {_mt.__name__}: {len(_muon)} matrices ({sum(p.numel() for p in _muon) / 1e6:.1f} M), Adam: {len(_adam)} ({sum(p.numel() for p in _adam) / 1e6:.1f} M), EMA decay 0.999", flush=True)
    ema_models = [AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True), AveragedModel(heads, multi_avg_fn=get_ema_multi_avg_fn(0.999), use_buffers=True)]
    def opt_step():
        for o in opts:
            torch.nn.utils.clip_grad_norm_([p for g in o.param_groups for p in g["params"] if p.grad is not None], 1.0)
        for o in opts:
            o.step()
        for o in opts:
            o.zero_grad()
        ema_models[0].update_parameters(model); ema_models[1].update_parameters(heads)
    def opt_zero():
        for o in opts: o.zero_grad(set_to_none=True)
else:
    opt = torch.optim.AdamW(params, lr=1e-4, fused=True)
    def opt_step(): opt.step()
    def opt_zero(): opt.zero_grad(set_to_none=True)
mask = (torch.arange(N, device=dev) < N - N // 16).expand(B, N).contiguous()
mask_ae = mask
x_seq = torch.randn(B, N, F_SEQ, device=dev); x_pair = torch.randn(B, N, N, F_PAIR, device=dev).bfloat16()
x_cond = torch.randn(B, N, F_COND, device=dev)
def n_recycle_of(step):
    return int(np.clip(np.random.default_rng(0x5EED0000 + step).poisson(3.0), 1, 9))
ACCUM = int(__import__("os").environ.get("ACCUM", "1"))   # micro-batches per optimizer step (gradient accumulation)
def train_step(step):
    opt_zero()
    n = n_recycle_of(step)
    for _micro in range(ACCUM):
        micro_step(n)
    opt_step()
    return n
def micro_step(n):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        run_ae()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        s_init = model.feat_s(x_seq) * mask[..., None]
        z_init = model.feat_z(x_pair) * (mask[:, :, None] & mask[:, None, :])[..., None]
        c = model.transition_c_2(model.transition_c_1(model.cond_factory({"x_cond": x_cond}), mask), mask)
        inp = {"x_cond": x_cond, "n_recycle": n}
        s, z = gt.run_trunk(inp, s_init, z_init, c, mask) if cfg == "graph" else upstream_run_trunk(model, inp, s_init, z_init, c, mask)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sd = s.detach()
        loss = s.float().pow(2).mean() + heads["lat"](s).float().pow(2).mean() + heads["ca"](s).float().pow(2).mean() + \
            heads["seq"](sd).float().pow(2).mean() + torch.bmm(heads["iq"](sd), heads["ik"](sd).transpose(1, 2)).float().pow(2).mean()
    (loss / ACCUM).backward()
for k in range(100, 112):   # warm up on the very sequence timed below: every compile / capture variant (n, the condition draw, grad modes) is seen first
    train_step(k)
torch.cuda.synchronize(); t0 = time.time(); ns_ = []
for k in range(100, 112):
    ns_.append(train_step(k))
torch.cuda.synchronize(); dt = (time.time() - t0) / len(ns_) * 1e3
print(f"[peak] {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, micro-batch B {B} x {ACCUM} = {B * ACCUM} samples per step", flush=True)
print(f"[{cfg}] B {B} N {N}: {dt:.1f} ms per training step over {len(ns_)} steps, n_recycle {ns_} (mean {np.mean(ns_):.2f})", flush=True)
