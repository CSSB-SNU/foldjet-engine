"""AlphaFold 2 TriMul on the copy-free row-padded plane (``FJE_TRIMUL_ROWPAD_D128`` -> ``trimul_h100.af2_update_rowpadded``) vs the square padding.

usage: python trimul_rowpad.py OUT.jsonl L1,L2,... [--rounds 5]
Per L, direction and weight mode (design = weights frozen, only the pair descends; train = all parameters require grad): accuracy of y and of every gradient vs a float64
reference (relative rms, mask with a padded tail), padded-vs-rowpad max abs difference, and CUDA-graph fwd+bwd time of both arms (rounds interleaved, drop cold + 2nd,
min of per-round medians + spread).
"""
import json, sys, torch
sys.path.insert(0, __file__.rsplit("/tools/", 1)[0] + "/tests/gpu")
import test_trimul_af2_bias_h100 as T
from foldjet_engine.kernels.integrations import trimul_h100 as th
from foldjet_engine.measure import speed as S


def flag(k, v):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else v


def step_fn(m, x, mask, cot, wgrad, residual):
    params = [p for p in m.parameters()]
    for p in params:
        p.requires_grad_(wgrad)

    def f():
        xx = x.detach().clone().requires_grad_(True)
        y = m(xx, mask)
        g = torch.autograd.grad(y, [xx, *(params if wgrad else [])], cot)
        return y, g
    return f


def graph_us(f, rounds):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        f()
    return g


def main():
    outp, lens = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
    rounds = int(flag("--rounds", 5))
    names = T.SHARED_NAMES + T.BIAS_NAMES
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for outgoing in (True, False):
        for L in lens:
            gen = torch.Generator(device="cpu").manual_seed(4)
            pair = torch.randn(1, L, L, 128, generator=gen).cuda()
            cot = (torch.randn(1, L, L, 128, generator=gen).cuda() * 0.1)
            mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
            mask[:, L - 5 :] = False
            gold_y, gold_g = T._grads(T._af2(outgoing, "pytorch", torch.float64), pair.double(), mask, cot.double(), names)
            cu = T._af2(outgoing, "cuda")
            px, pc = pair.bfloat16(), cot.bfloat16()
            res = {}
            for tag, on in (("padded", False), ("rowpad", True)):
                th.ROWPAD_AF2 = on
                assert (th.rowpad_d128_serves(cu, px, bidirectional=False, enabled=on) is not None) == on or L % 64 == 0
                y, gs = T._grads(cu, px, mask, pc, names)
                res[tag] = (y, gs)
            th.ROWPAD_AF2 = False
            rec = {"L": L, "outgoing": outgoing}
            for tag, (y, gs) in res.items():
                rec[f"y_rel_{tag}"] = T._rel(y, gold_y.to(torch.float64))
                rec[f"g_rel_max_{tag}"] = max(T._rel(a, b.to(torch.float64)) for a, b in zip(gs, gold_g))
            rec["y_maxdiff"] = float((res["padded"][0].float() - res["rowpad"][0].float()).abs().max())
            rec["dx_maxdiff"] = float((res["padded"][1][0].float() - res["rowpad"][1][0].float()).abs().max())
            for wgrad in (False, True):
                graphs, ts = {}, {"padded": [], "rowpad": []}
                for tag, on in (("padded", False), ("rowpad", True)):
                    th.ROWPAD_AF2 = on
                    graphs[tag] = graph_us(step_fn(cu, px, mask, pc, wgrad, True), 0)
                th.ROWPAD_AF2 = False
                for r in range(rounds + 2):
                    for tag in ("padded", "rowpad") if r % 2 == 0 else ("rowpad", "padded"):
                        graphs[tag].replay(); torch.cuda.synchronize()
                        ev[0].record()
                        for _ in range(20):
                            graphs[tag].replay()
                        ev[1].record(); torch.cuda.synchronize()
                        if r >= 2:
                            ts[tag].append(ev[0].elapsed_time(ev[1]) / 20 * 1e3)
                m = "train" if wgrad else "design"
                for tag in ts:
                    rec[f"{m}_{tag}_us"] = min(ts[tag])
                    rec[f"{m}_{tag}_spread"] = (max(ts[tag]) - min(ts[tag])) / min(ts[tag])
                rec[f"{m}_speedup"] = min(ts["padded"]) / min(ts["rowpad"])
            print(json.dumps(rec), flush=True)
            open(outp, "a").write(json.dumps(rec) + "\n")


main()
