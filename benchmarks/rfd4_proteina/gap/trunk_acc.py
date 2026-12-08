"""Whole-trunk accuracy of the merged engine config (engine TriMul + pair write + PairTransition + shared attention bias + engine token
blocks) vs the upstream release modules (bf16-mixed, compiled), both against an fp64 gold of the same weights (upstream modules in fp64,
torch TriMul path, eager norms). One grad pass: recycle projections + 14 attention blocks + 7 pair updates, loss = mean(s^2) as the
harness. B 1, N 256 (240 real) to fit the fp64 gold. Prints max errors relative to max |gold| for s, the input gradients and every
parameter-gradient group, and the engine / upstream ratio."""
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
import os as _os
if _os.environ.get("TM2_OFF") == "1":   # the tm2 TriMul changes (one-FMA gate folds, fused gate backward) off, for an A/B in one tree
    import foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style as _HB, foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style_static as _HS, foldjet_engine.kernels.trimul_inproj.cuda.h100_b200style_k1_uring as _HU
    _HB.GATE_FUSED = False; _HS.K3_FOLD = False; _HU.FOLD = False
    print("[cfg] tm2 changes OFF", flush=True)
print("[env]", _isolate.check(), flush=True)
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
torch._dynamo.config.cache_size_limit = 1024
SEED = int(_os.environ.get("SEED", "0")); EVAL = _os.environ.get("EVAL") == "1"   # EVAL: the inference trunk pass (no grad, .eval())
torch.manual_seed(1000 + SEED)
g = torch.Generator(device=dev).manual_seed(SEED)
def rnd(m):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))
    return m
Bn, N, D, DP, L = 1, 256, 768, 384, 14
upnorm.set_norm_type("rmsnorm_torch_fused"); mk = upnorm.make_norm
attn = [rnd(MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=12, dim_cond=256, residual_mha=True, residual_transition=True,
        parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True).to(dev)) for _ in range(L)]
pairs = [rnd(PairReprUpdate(token_dim=D, pair_dim=DP, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False, pair_write="hadamard",
         checkpoint_tri_mult=False, tri_mult_backend="torch").to(dev)) for _ in range(7)]
for blk in attn:   # upstream inits the output scales to zero weights: keep a random (harder) state but damp the residual growth
    with torch.no_grad():
        for sc in (blk.mhba.scale_output, blk.transition.scale_output):
            sc.to_adaln_zero_gamma[0].bias.fill_(-2.0)
ENG = set(_os.environ.get("ENG", "tm,pt,pw,bias,tok").split(","))
if EVAL:
    for m in (*attn, *pairs):
        m.eval()
mask = (torch.arange(N, device=dev) < 240).expand(Bn, N).contiguous()
pm = (mask[:, :, None] & mask[:, None, :])[..., None]
s0 = (torch.randn(Bn, N, D, device=dev) * mask[..., None]).bfloat16(); z0 = (torch.randn(Bn, N, N, DP, device=dev) * pm).bfloat16()
cc = torch.randn(Bn, N, 256, device=dev).bfloat16()

def up_trunk(A, P, s, z, cond):
    for i in range(L):
        s = A[i](s, z, cond, mask)
        if i < L - 1 and i % 2 == 0:
            z = P[i // 2](s, z, mask)
    return s
def run(mods_a, mods_p, dtype, mixed, engine=False):
    with torch.set_grad_enabled(not EVAL):
        return _run(mods_a, mods_p, dtype, mixed, engine)
def _run(mods_a, mods_p, dtype, mixed, engine):
    s, z = s0.to(dtype).clone().requires_grad_(), z0.to(dtype).clone().requires_grad_()
    cond = cc.to(dtype).clone().requires_grad_()
    for m in (*mods_a, *mods_p): m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        if engine and "bias" in ENG:
            cm = rfd4_tok.cond_mods(mods_a, cond) if "tok" in ENG else [cond] * L
            zz, ss = z, s
            for grp in rfd4_engine.trunk_groups(L):
                biases, zz = rfd4_engine.shared_biases(zz, mask, [mods_a[i] for i in grp])
                for i, bb in zip(grp, biases):
                    ss = mods_a[i](ss, bb, cm[i], mask)
                if grp[-1] < L - 1:
                    zz = CP[grp[-1] // 2](ss, zz, mask)
            out = ss
        elif engine:
            out = up_trunk(mods_a if "eager" in ENG else CA, CP, s, z, cond)
        else:
            out = up_trunk(CA if mixed else mods_a, CPu if mixed else mods_p, s, z, cond)
    if EVAL:
        return {"s": out.detach().double()}
    out.float().pow(2).mean().backward()
    grads = {"s": out.detach().double(), "ds": s.grad.double(), "dz": z.grad.double(), "dcond": cond.grad.double()}
    for k, m in enumerate(mods_a):
        for n, p in m.named_parameters():
            if p.grad is not None: grads[f"attn.{n}"] = grads.get(f"attn.{n}", []) + [p.grad.double()]
    for k, m in enumerate(mods_p):
        for n, p in m.named_parameters():
            if p.grad is not None:
                if ".engine." in n:
                    pre, e = n.split(".engine.")
                    inv = {v: k_ for k_, v in rfd4_engine.NAME_MAP.items()}
                    if e not in inv: continue
                    n = pre + "." + inv[e]
                grads[f"pair.{n}"] = grads.get(f"pair.{n}", []) + [p.grad.double()]
    return grads

gold_a, gold_p = [copy.deepcopy(m).double() for m in attn], [copy.deepcopy(m).double() for m in pairs]
orig = upnorm._compiled_rms_norm; upnorm._compiled_rms_norm = upnorm._rms_norm_preserve_dtype
gold = run(gold_a, gold_p, torch.float64, False)
upnorm._compiled_rms_norm = orig
print("[gold] done", flush=True)
torch.backends.cuda.matmul.allow_tf32 = True
CA = [torch.compile(m, dynamic=False) for m in attn]; CPu = [torch.compile(m, dynamic=False) for m in pairs]
ru = run(attn, pairs, torch.bfloat16, True)
ea, ep = copy.deepcopy(attn), copy.deepcopy(pairs)
for m in ep:
    if "tm" in ENG: rfd4_engine.use_engine_trimul(m, backend="cuda")
    if "pt" in ENG: rfd4_engine.use_engine_pair_transition(m)
    if "pw" in ENG: rfd4_engine.use_engine_pair_write(m)
if "bias" in ENG:
    for m in ea:
        rfd4_engine.use_engine_attn_bias(m)
    rfd4_engine.use_trunk_shared_bias(ea)
    if "tok" in ENG: rfd4_tok.use_engine_token_block(ea)
CP = [torch.compile(m, dynamic=False) for m in ep]
re_ = run(ea, ep, torch.bfloat16, True, engine=True)
def rms(a, gd):
    if isinstance(gd, list):
        return max(rms(x, y) for x, y in zip(a, gd))
    return (((a - gd) ** 2).mean().sqrt() / ((gd ** 2).mean().sqrt() + 1e-30)).item()
rr = sorted((rms(re_[k], gold[k]) / max(rms(ru[k], gold[k]), 1e-30)) for k in gold if k in ru and k in re_)
print(f"[rms] seed {SEED} eval {int(EVAL)} eng={','.join(sorted(ENG))}: ratio median {rr[len(rr) // 2]:.2f} worst {rr[-1]:.2f}; "
      f"s rms up {rms(ru['s'], gold['s']):.3e} eng {rms(re_['s'], gold['s']):.3e}", flush=True)
def err(a, gd):
    if isinstance(gd, list):
        return max(((x - y).abs().max() / (y.abs().max() + 1e-30)).item() for x, y in zip(a, gd))
    return ((a - gd).abs().max() / (gd.abs().max() + 1e-30)).item()
worst, rows = 0.0, []
for k in gold:
    if k not in ru or k not in re_:
        print(f"  (missing {k}: up {k in ru} eng {k in re_})"); continue
    eu, ee = err(ru[k], gold[k]), err(re_[k], gold[k])
    r = ee / eu if eu > 0 else float("inf")
    rows.append((r, k, eu, ee)); worst = max(worst, r)
rs = sorted(r for r, *_ in rows)
print(f"[sum] seed {SEED} eval {int(EVAL)}: tensors {len(rs)} ratio median {rs[len(rs) // 2]:.2f} worst {rs[-1]:.2f} above-1 {sum(r > 1 for r in rs)} above-1.5 {sum(r > 1.5 for r in rs)}; "
      f"max err up {max(x[2] for x in rows):.2e} eng {max(x[3] for x in rows):.2e}", flush=True)
for r, k, eu, ee in sorted(rows, reverse=True)[:8]:
    print(f"  {k:55s} up {eu:.2e} eng {ee:.2e} ratio {r:.2f}", flush=True)
print(f"[acc] whole trunk: worst engine/upstream error ratio {worst:.2f} over {len(rows)} tensors", flush=True)
