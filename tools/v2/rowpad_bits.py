"""Odd-64 row-padded route on/off: bit equality and error vs the fp64 pytorch module. usage: python rowpad_bits.py"""
import dataclasses, torch
from foldjet_engine.measure import config as C
from foldjet_engine.kernels.integrations import trimul_h100 as I
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as H

cfg = C.from_dict({"modules": ["all"], "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})
dev = torch.device("cuda")
for case0 in C.cases(cfg):
    kw = case0.kwargs
    if case0.module != "TriangleMultiplication" or case0.mode != "eval" or kw.get("d_pair") not in (128, 256):
        continue
    for L in (192, 320, 448, 576, 704, 832):
        torch.manual_seed(0)
        m = C.build(dataclasses.replace(case0, length=L), device=dev).eval()
        pair = torch.randn(1, L, L, kw["d_pair"], device=dev).bfloat16()
        out = {}
        for on in (False, True):
            I.ROWPAD64_SMALL = on
            I.ROWPAD_ODD64 = H.ROWPAD_ODD64 = on and kw["d_pair"] == 256
            with torch.no_grad():
                out[on] = I._update_inference_body(m, pair, None, False, None).double()
        ref = None
        try:
            with torch.no_grad():
                ref = m.double()._forward_pytorch(pair.double(), None).double()
        except Exception as exc:
            print("no fp64 ref:", type(exc).__name__, str(exc)[:200], flush=True)
        line = f"{kw} L{L} equal={torch.equal(out[False], out[True])} maxdiff={(out[False] - out[True]).abs().max().item():.3e}"
        if ref is not None and ref.shape == out[True].shape:
            for on in (False, True):
                d = out[on] - ref
                line += f" | {'new' if on else 'old'} rms={d.pow(2).mean().sqrt().item():.3e} max={d.abs().max().item():.3e}"
        print(line, flush=True)
        del m, pair, out, ref
        torch.cuda.empty_cache()
