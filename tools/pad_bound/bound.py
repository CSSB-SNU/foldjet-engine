"""Padding bound A/B (H100, CUDA graph, same process, rounds interleaved over the lengths; min of per-round medians + spread).

usage: python bound.py KIND OUT.jsonl L1,L2,... [--rounds 5] [--A 5] [--dtype bfloat16]
KIND  tdit      TokenDiTProtenix (PXDesign / AlphaProtein-novo diffusion block), eval
      tdit_bias TokenDiTMiniWorldBiasOnly (RFD4 / Proteina pair-bias block), eval
      trimul    TriangleMultiplication d_pair 128 (outgoing, incoming), train (fwd+bwd, bf16 autocast over fp32 masters)
      triattn   TriangleAttention d 128 AF2 flavour + the Boltz-2 flavour (starting, ending), train
Each length is the REAL token count the module is called with (all-true masks).  Kernel routes pad to their own granule inside, so
t(L) at a non-multiple IS the padded cost; t at a served multiple is the floor a finer granule could reach.
"""
import json
import sys

import torch

from foldjet_engine.measure import config as C
from foldjet_engine.measure import speed as S
from foldjet_engine.measure.config import randomize


def flag(k, v):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else v

def build_eval(kind, L, A, dtype):
    cls = {"tdit": "TokenDiTProtenix", "tdit_bias": "TokenDiTMiniWorldBiasOnly"}[kind]
    kw = {"d_single": 768, "d_cond": 384, "d_pair": 128, "n_head": 16, "n": 2} if kind == "tdit" else {}
    case = C.Case(row=0, module=cls, model="af3", stream="token_single", kwargs=kw, length=L, depth=None, samples=A, dtype=dtype, mode="eval", seed=0)
    dev = torch.device("cuda")
    m = C.build(case, device=dev)
    inp = C.inputs(case, m, device=dev)
    return S.make_step(m, inp, backend="cuda", train=False, autocast=C.autocast(case), seed=0, compile_mode=None)

def build_train(kind, L, variant):
    from foldjet_engine.modules.triangle import TriangleAttention, TriangleMultiplication
    torch.manual_seed(0)
    dev = torch.device("cuda")
    if kind.startswith("trimul"):
        extra = {"model": "af2"} if variant.startswith("af2") else {}
        m = TriangleMultiplication(128, d_hidden=128, outgoing=variant.endswith("out"), p_drop=0.0, master_weights=True, backend="cuda", **extra).to(dev)
    else:
        extra = {"model": "af2"} if variant.startswith("af2") else {}
        m = TriangleAttention(128, 4, d_hidden=128, starting=variant.endswith("start"), p_drop=0.0, master_weights=True, backend="cuda", **extra).to(dev)
    with torch.no_grad():
        randomize(m, torch.Generator(device=dev).manual_seed(1))
    pair = (torch.randn(1, L, L, 128, device=dev) * 0.5).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device=dev)
    return S.make_step(m, {"pair": pair, "mask": mask}, backend="cuda", train=True, autocast=torch.bfloat16, seed=0, compile_mode=None)

def main():
    kind, outp, lens = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    rounds, A, dtype = int(flag("--rounds", 5)), int(flag("--A", 5)), flag("--dtype", "bfloat16")
    variants = {"trimul": ["af2out", "af2in"], "trimulb2": ["out"], "triattn": ["b2start", "b2end"]}.get(kind, ["-"])
    timer = S._Timer(torch.device("cuda"), True)
    for v in variants:
        steps = {}
        for L in lens:
            try:
                steps[L] = build_eval(kind, L, A, dtype) if v == "-" else build_train(kind, L, v)
            except Exception as e:
                print(json.dumps({"kind": kind, "v": v, "L": L, "error": f"{type(e).__name__}: {str(e)[:200]}"}), flush=True)
        ts = {L: [] for L in steps}
        for r in range(rounds + 2):   # drop cold + 2nd
            for L, st in steps.items():
                t = S.measure(st, timer, timing="graph", warmup=3, iterations=20)["median_ms"] * 1e3
                if r >= 2:
                    ts[L].append(t)
        for L, x in ts.items():
            rec = {"kind": kind, "v": v, "A": A, "dtype": dtype, "L": L, "us": min(x), "spread": (max(x) - min(x)) / min(x)}
            print(json.dumps(rec), flush=True)
            open(outp, "a").write(json.dumps(rec) + "\n")
main()
