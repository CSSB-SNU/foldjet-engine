"""Token DiT (TokenDiTProtenix, cuda, bf16, eval): real tokens L inside a 64-bucket, tight extent vs padded to the bucket (same process, CUDA graph,
rounds interleaved; min of per-round medians + spread) and accuracy of both against the fp64 pytorch reference on the real rows.
usage: python tight_ab.py KIND L1,L2 [--A 5] [--rounds 7] [--quantum 16]   KIND: tdit | tdit_bias"""
import json, sys, torch
from foldjet_engine.measure import config as C, speed as S
from foldjet_engine.measure.config import randomize

def flag(k, v):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else v

def build(kind, L, A, dtype="bfloat16"):
    cls = {"tdit": "TokenDiTProtenix", "tdit_bias": "TokenDiTMiniWorldBiasOnly"}[kind]
    kw = {"d_single": 768, "d_cond": 384, "d_pair": 128, "n_head": 16, "n": 2} if kind == "tdit" else {}
    case = C.Case(row=0, module=cls, model="af3", stream="token_single", kwargs=kw, length=L, depth=None, samples=A, dtype=dtype, mode="eval", seed=0)
    dev = torch.device("cuda")
    m = C.build(case, device=dev)
    return case, m, C.inputs(case, m, device=dev)

def pad_inputs(inp, L, Lp):
    """The same inputs grown to Lp rows (zeros) with the mask False on the pad rows."""
    out = {}
    for k, v in inp.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v; continue
        t = v
        if t.dtype is torch.bool:
            z = torch.zeros(*t.shape[:-1], Lp, dtype=t.dtype, device=t.device); z[..., :L] = t; out[k] = z
        elif t.ndim >= 3 and t.shape[-2] == L and t.shape[-3] == L:     # pair [.., L, L, d]
            z = torch.zeros(*t.shape[:-3], Lp, Lp, t.shape[-1], dtype=t.dtype, device=t.device); z[..., :L, :L, :] = t; out[k] = z
        elif t.ndim >= 3 and t.shape[-2] == L:                          # [.., L, d]
            z = torch.zeros(*t.shape[:-2], Lp, t.shape[-1], dtype=t.dtype, device=t.device); z[..., :L, :] = t; out[k] = z
        else:
            out[k] = t
    return out

def main():
    kind, lens = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
    rounds, q = int(flag("--rounds", 7)), int(flag("--quantum", 16))
    timer = S._Timer(torch.device("cuda"), True)
    for dtype, A, L in [(d, int(a), l) for d in flag("--dtype", "bfloat16").split(",") for a in flag("--A", "5").split(",") for l in lens]:
        Lt = -(-L // q) * q; Lb = -(-L // 64) * 64
        case, m, inp = build(kind, Lt, A, dtype)
        print(json.dumps({"inputs": {k: (list(v.shape), str(v.dtype)) for k, v in inp.items() if isinstance(v, torch.Tensor)}}), flush=True)
        # real tokens L: mask the rows past L inside the tight extent Lt too
        def with_mask(i, Lreal, Lx):
            i = dict(i)
            for k, v in i.items():
                if isinstance(v, torch.Tensor) and v.dtype is torch.bool and v.shape[-1] == Lx:
                    mk = torch.zeros_like(v); mk[..., :Lreal] = True; i[k] = mk
            return i
        inp_t = with_mask(inp, L, Lt)
        inp_b = pad_inputs(inp, Lt, Lb) if Lb != Lt else dict(inp_t)
        inp_b = with_mask(inp_b, L, Lb)
        dev = torch.device("cuda")
        steps = {}
        _c, _m, inp_f = build(kind, Lb, A, dtype)   # a bucket-sized all-true call: the module-level bound
        for name, i, Lx in (("tight", inp_t, Lt), ("pad64", inp_b, Lb), ("full", inp_f, Lb)):
            c2 = C.Case(**{**case.__dict__, "length": Lx})
            steps[name] = (S.make_step(m, i, backend="cuda", train=False, autocast=C.autocast(c2), seed=0, compile_mode=None), i, Lx)
        outs = {}
        for name, (st, i, Lx) in steps.items():
            o = st()
            outs[name] = o if isinstance(o, torch.Tensor) else (list(o.values())[0] if isinstance(o, dict) else o[0])
        # fp64 reference on the real rows of the tight inputs
        import copy
        mr = copy.deepcopy(m).double(); mr.set_backend("pytorch")
        with torch.no_grad():
            ri = {k: (v.double() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in inp_t.items()}
            ref = mr(**ri)
            ref = ref if isinstance(ref, torch.Tensor) else (list(ref.values())[0] if isinstance(ref, dict) else ref[0])
        acc = {}
        for name, o in outs.items():
            if name == "full": continue
            a = o[..., :L, :].double(); r = ref[..., :L, :]
            acc[name] = {"rms": ((a - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item(), "max": (a - r).abs().max().item()}
        ts = {k: [] for k in steps}
        for r in range(rounds + 2):
            for k, (st, i, Lx) in steps.items():
                t = S.measure(st, timer, timing="graph", warmup=3, iterations=20)["median_ms"] * 1e3
                if r >= 2: ts[k].append(t)
        rec = {"kind": kind, "L": L, "A": A, "Lt": Lt, "Lb": Lb, "tight_us": min(ts["tight"]), "pad_us": min(ts["pad64"]),
               "spread_t": (max(ts["tight"]) - min(ts["tight"])) / min(ts["tight"]), "spread_p": (max(ts["pad64"]) - min(ts["pad64"])) / min(ts["pad64"]),
               "full_us": min(ts["full"]), "dtype": dtype, "speedup": min(ts["pad64"]) / min(ts["tight"]), "acc": acc,
               "tight_vs_pad_maxdiff": (outs["tight"][..., :L, :].double() - outs["pad64"][..., :L, :].double()).abs().max().item()}
        print(json.dumps(rec), flush=True)
main()
