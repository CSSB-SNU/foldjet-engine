"""PairTransition (release: pair 384, n 2) on the engine's H100 kernels vs upstream, and the whole release PairReprUpdate with the
engine TriMul + PairTransition, against an fp64 gold. bf16-mixed (fp32 parameters, bf16 activations under autocast). Each run: the
output and in train every gradient (input and parameters), error = max|x - gold| / max|gold| per tensor, light by the engine rule
(tol = max(err of upstream eager, 8e-3)); timing eager / compiled / compiled + CUDA graph (L2 not flushed, median)."""
import copy, json, math, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402
import torch  # noqa: E402
HERE = Path(__file__).resolve().parent
pkg = types.ModuleType("rfproteina"); pkg.__path__ = [str(HERE.parent / "upstream/src/rfproteina")]; sys.modules["rfproteina"] = pkg
from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402
import rfd4_engine  # noqa: E402
print(f"[env] {_isolate.check()}", flush=True)
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 512; torch._dynamo.config.recompile_limit = 512
out = open(sys.argv[1], "w")
g = torch.Generator(device=dev).manual_seed(0)

def build(backend):
    m = PairReprUpdate(token_dim=768, pair_dim=384, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False, pair_write="hadamard",
                       checkpoint_tri_mult=False, tri_mult_backend=backend).to(dev)
    return m
base = build("torch")
with torch.no_grad():
    for p in base.parameters():
        p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))

class PT(torch.nn.Module):   # the PairTransition piece of PairReprUpdate: mask * (z + transition_out(z, mask))
    def __init__(self, upd, engine):
        super().__init__(); self.t = upd.transition_out; self.engine = engine
    def forward(self, z, pm):
        if self.engine and z.dtype == torch.bfloat16:
            from foldjet_engine.kernels.rfd4_pair_transition.cuda.ops import pair_transition
            t = self.t
            return pair_transition(z, pm, t.layer_norm.weight, t.layer_norm.bias, t.linear_1.weight, t.linear_1.bias, t.linear_2.weight, t.linear_2.bias, t.layer_norm.eps)
        pmf = pm.to(z.dtype)
        return (z + self.t(z, pmf)) * pmf[..., None]

def timed(fn, it=15):
    for _ in range(3): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(it):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[it // 2]

def rel(a, b):
    if a is None: return float("nan")
    a, b = a.double(), b.double()
    if not torch.isfinite(a).all(): return float("inf")
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()

for piece in ("pair_transition", "pair_update"):
    for mode, B, L in (("eval", 1, 256), ("eval", 4, 256), ("eval", 1, 384), ("train", 1, 256), ("train", 4, 256), ("train", 1, 384)):
        train = mode == "train"; key = f"{piece}|{mode}|B{B}|L{L}"
        mask = (torch.arange(L, device=dev) < L - L // 8).expand(B, L).contiguous()
        pm = mask[:, :, None] & mask[:, None, :]
        x = torch.randn(B, L, 768, device=dev).bfloat16()
        z = (torch.randn(B, L, L, 384, device=dev) * pm[..., None]).bfloat16()
        gz = torch.randn_like(z)
        if piece == "pair_transition":
            mk = lambda eng, src=base: PT(copy.deepcopy(src), eng)
            call = lambda m, xx, zz: m(zz, pm)
            runs = {"upstream": mk(False), "upstream:compile": torch.compile(mk(False), dynamic=False),
                    "engine": mk(True), "engine:compile": torch.compile(mk(True), dynamic=False)}
        else:
            call = lambda m, xx, zz: m(xx, zz, mask)
            rel_up = build("cuequivariance"); rel_up.load_state_dict(base.state_dict())
            eng = copy.deepcopy(base); rfd4_engine.use_engine_trimul(eng, backend="cuda"); rfd4_engine.use_engine_pair_transition(eng)
            eng_t = copy.deepcopy(base); rfd4_engine.use_engine_trimul(eng_t, backend="cuda")
            runs = {"upstream": copy.deepcopy(base), "upstream:release": torch.compile(rel_up, dynamic=False) if train else None,
                    "engine-trimul:compile": torch.compile(eng_t, dynamic=False),
                    "engine-trimul+pt": eng, "engine-trimul+pt:compile": torch.compile(copy.deepcopy(eng), dynamic=False)}
            runs = {k: v for k, v in runs.items() if v is not None}
        def run(m, xx, zz, ac=True):
            xx, zz = xx.detach().requires_grad_(train), zz.detach().requires_grad_(train)
            mod = getattr(m, "_orig_mod", m)
            for p in mod.parameters(): p.grad = None
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if ac else torch.autocast("cuda", enabled=False)
            with torch.set_grad_enabled(train), ctx:
                y = call(m, xx, zz)
            res = {"out": y.detach()}
            if train:
                y.backward(gz.to(y.dtype))
                res["d_z"] = zz.grad
                if piece == "pair_update": res["d_x"] = xx.grad
                res.update({k: p.grad for k, p in mod.named_parameters() if p.requires_grad and "tri_mult" not in k})   # TriMul grads: checked by trimul_equiv_384 (the engine renames them)
            return res
        if piece == "pair_transition":
            gm = PT(copy.deepcopy(base).double(), False)
        else:
            gm = copy.deepcopy(base).double()
        gold = run(gm, x.double(), z.double(), ac=False); del gm
        recs = {}
        for name, m in runs.items():
            try:
                got = run(m, x, z)
                errs = {k: rel(got.get(k), v) for k, v in gold.items() if v is not None}
                t_ms = timed(lambda m=m: run(m, x, z))
                gstat, t_g = "-", float("nan")
                if name.endswith("compile") or name.endswith("release"):
                    try:
                        mm = torch.compile(copy.deepcopy(getattr(m, "_orig_mod")), dynamic=False)
                        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(s):
                            for _ in range(3): run(mm, x, z)
                        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
                        gr = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gr, stream=s):
                            run(mm, x, z)
                        t_g, gstat = timed(gr.replay), "graph ok"
                    except Exception as e:  # noqa: BLE001
                        gstat = f"graph FAILED {type(e).__name__}: {str(e)[:120]}"
                recs[name] = {"case": key, "run": name, "errs": errs, "ms": t_ms, "graph_ms": t_g, "graph": gstat}
            except Exception as e:  # noqa: BLE001
                recs[name] = {"case": key, "run": name, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            torch.cuda.empty_cache()
        ref = recs["upstream"]["errs"]; base_ms = recs["upstream:release" if "upstream:release" in recs else ("upstream:compile" if "upstream:compile" in recs else "upstream")].get("ms")
        for name, r in recs.items():
            if "errs" in r:
                ratios = {k: e / max(ref.get(k, 0.0), 8e-3) for k, e in r["errs"].items()}
                w = max(ratios, key=lambda k: ratios[k] if ratios[k] == ratios[k] else float("inf"))
                r["light"] = "GREEN" if ratios[w] <= 1 else "YELLOW" if ratios[w] <= 5 else "RED"
                r["worst"], r["ratio"] = w, ratios[w]
                msg = (f"{r['light']:6s} worst {w} x{ratios[w]:.2f} out-err {r['errs']['out']:.1e}  {r['ms']:.3f} ms"
                       f" (x{base_ms / r['ms']:.2f} vs {'release' if 'upstream:release' in recs else 'upstream compile'})  graph {r['graph_ms']:.3f} ms {r['graph']}")
            else:
                msg = r["error"]
            out.write(json.dumps(r) + "\n"); out.flush()
            print(f"[{key}] {name:26s} {msg}", flush=True)
print("[all done]", flush=True)
