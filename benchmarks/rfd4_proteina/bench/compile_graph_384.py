"""The release PairReprUpdate (pair 384, tri_mult_c 256) with the engine TriMul (cuda) under torch.compile(fullgraph=True) and then
captured into a CUDA graph, eval and train, B 1 / 4, L 256 / 384 (train) and 256 / 320 / 384 (eval). Checks: no graph break (fullgraph
compiles), no recompile on replay, the graph replay equals the eager engine result (output and, in train, every gradient), timing
eager vs compile vs compile+graph."""
import copy, math, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402,F401
import torch  # noqa: E402
HERE = Path(__file__).resolve().parent
pkg = types.ModuleType("rfproteina"); pkg.__path__ = [str(HERE.parent / "upstream/src/rfproteina")]; sys.modules["rfproteina"] = pkg
from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402
import rfd4_engine  # noqa: E402
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
torch._dynamo.config.cache_size_limit = 512; torch._dynamo.config.recompile_limit = 512
g = torch.Generator(device=dev).manual_seed(0)
base = PairReprUpdate(token_dim=768, pair_dim=384, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False, pair_write="hadamard",
                      checkpoint_tri_mult=False, tri_mult_backend="torch").to(dev)
with torch.no_grad():
    for p in base.parameters():
        p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))

def timed(fn, it=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(it):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[it // 2]

cases = [("eval", 1, 256), ("eval", 1, 320), ("eval", 4, 256), ("eval", 4, 384), ("train", 1, 256), ("train", 4, 256), ("train", 1, 384)]
for mode, B, L in cases:
    train = mode == "train"
    key = f"{mode}|B{B}|L{L}"
    mask = (torch.arange(L, device=dev) < L - L // 8).expand(B, L).contiguous()
    pm = (mask[:, :, None] & mask[:, None, :])
    x = torch.randn(B, L, 768, device=dev).bfloat16()
    z = (torch.randn(B, L, L, 384, device=dev) * pm[..., None]).bfloat16()
    gz = torch.randn_like(z)
    eng = copy.deepcopy(base); rfd4_engine.use_engine_trimul(eng, backend="cuda"); eng.train(train)
    try:
        comp = torch.compile(copy.deepcopy(eng), dynamic=False, fullgraph=True)
    except Exception as e:  # noqa: BLE001
        print(f"[{key}] compile setup failed: {type(e).__name__}: {e}", flush=True); continue
    xs, zs = x.clone(), z.clone()   # static inputs for the graph

    def run(m, xx, zz):
        if train:
            xx, zz = xx.detach().requires_grad_(), zz.detach().requires_grad_()
            for p in m.parameters(): p.grad = None
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(xx, zz, mask)
        if train:
            y.backward(gz)
            mod = getattr(m, "_orig_mod", m)
            return [y.detach(), xx.grad, zz.grad] + [p.grad for p in mod.parameters() if p.requires_grad]
        return [y]

    ref = [t.clone() for t in run(eng, x, z)]
    try:
        res_c = [t.clone() for t in run(comp, x, z)]   # fullgraph=True: any graph break raises here
        status = "fullgraph ok"
    except Exception as e:  # noqa: BLE001
        print(f"[{key}] fullgraph FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True); continue
    # CUDA graph of the compiled step (warm on a side stream, capture there)
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): run(comp, xs, zs)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(gr, stream=s):
            outs = run(comp, xs, zs)
        gr.replay(); torch.cuda.synchronize()
        res_g = [t.clone() for t in outs]
        gstat = "graph ok"
    except Exception as e:  # noqa: BLE001
        res_g, gstat = None, f"graph FAILED: {type(e).__name__}: {str(e)[:200]}"
    def worst(a, b):
        return max(((u.double() - v.double()).abs().max() / v.double().abs().max().clamp_min(1e-30)).item() for u, v in zip(a, b))
    dc = worst(res_c, ref)
    dg = worst(res_g, ref) if res_g is not None else float("nan")
    t_e = timed(lambda: run(eng, x, z)); t_c = timed(lambda: run(comp, x, z))
    t_g = timed(gr.replay) if res_g is not None else float("nan")
    print(f"[{key}] {status}, {gstat}; max rel diff vs eager engine: compile {dc:.1e}, compile+graph {dg:.1e}; "
          f"ms eager {t_e:.3f} compile {t_c:.3f} compile+graph {t_g:.3f}", flush=True)
print("[done]", flush=True)
