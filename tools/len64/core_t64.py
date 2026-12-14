"""The tail-tile fp16 core (triattn_h16_t64_sm90.cu) vs an fp32 torch reference and vs the original core on the 128-padded problem.
usage: python core_t64.py S [S ...]"""
import sys, time
import torch
from foldjet_engine.kernels.triangle_attention.cuda import h100_sm90 as hs, h100_t64 as t64


def ref(q, k, v, bias, scale):
    s = torch.einsum("bnqhd,bnkhd->bnhqk", q.double(), k.double()) * scale + bias.double()[:, None]
    p = torch.softmax(s, -1)
    return torch.einsum("bnhqk,bnkhd->bnqhd", p, v.double())


def err(a, b):
    d = (a.double() - b.double())
    return d.pow(2).mean().sqrt().item() / b.double().pow(2).mean().sqrt().item(), d.abs().max().item()


def bench(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


dev = "cuda"
import os
VARIANTS = [("skip", ()), *([("noskip", ("T64_SKIPK=0", "T64_SKIPQ=0"))] if os.environ.get("NOSKIP") else [])]
torch.manual_seed(0)
for S in map(int, sys.argv[1:]):
    for B, masked in ((1, False), (2, True)):
        N = S
        H, D = 4, 32
        q, k, v = (torch.randn(B, N, S, H, D, device=dev).half() for _ in range(3))
        bias = (torch.randn(B, H, S, S, device=dev) * 2).half()
        mask = None
        if masked:
            mask = torch.ones(B, S, dtype=torch.bool, device=dev)
            mask[:, S - S // 8:] = False
            bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
        scale = D ** -0.5
        r = ref(q, k, v, bias, scale)
        kw = {} if mask is None else hs.key_args(mask, S)
        line = f"S={S} B={B} mask={masked}"
        for vn, vd in VARIANTS:
            o = t64._core_h16(vd).triattn_fwd_h16(q, k, v, t64.pad_bias(bias), scale, False, **kw)[0]
            torch.cuda.synchronize()
            e = err(o, r)
            line += f"         else:
            kw2 = {} if mask is None else hs.key_args(mask, S)
            old = hs.core_h16().triattn_fwd_h16(q, k, v, bias, scale, False, **kw2)[0]
            line += f" | orig (S % 128 == 0) max abs diff to t64: {(old.double() - o.double()).abs().max().item():.2e}"
{vn} vs fp64: rms {e[0]:.2e} max {e[1]:.2e}"
        # the original core on the 128-padded problem (N rows, Sp keys, pad keys -inf)
        Sp = t64.padded_cols(S)
        if Sp != S:
            pad = lambda x: torch.nn.functional.pad(x, (0, 0, 0, 0, 0, Sp - S))
            bp = torch.nn.functional.pad(bias, (0, Sp - S, 0, Sp - S), value=float("-inf"))
            bp[:, :, S:, :] = 0
            kwp = {}
            if mask is not None:
                mp = torch.nn.functional.pad(mask, (0, Sp - S), value=False)
                kwp = hs.key_args(mp, Sp)
            old = hs.core_h16().triattn_fwd_h16(pad(q), pad(k), pad(v), bp, scale, False, **kwp)[0][:, :, :S]
            eo = err(old, r)
            line += f" | orig padded: rms {eo[0]:.2e} max {eo[1]:.2e}"
        else:
            kw2 = {} if mask is None else hs.key_args(mask, S)
            old = hs.core_h16().triattn_fwd_h16(q, k, v, bias, scale, False, **kw2)[0]
            line += f" | orig (S % 128 == 0): max abs diff to t64 {(old.double() - o.double()).abs().max().item():.2e}"
        print(line, flush=True)
    # speed (B=1, no mask, N = S rows)
    B, N, H, D = 1, S, 4, 32
    q, k, v = (torch.randn(B, N, S, H, D, device=dev).half() for _ in range(3))
    bias = torch.randn(B, H, S, S, device=dev).half()
    bpt = t64.pad_bias(bias)
    msg = f"S={S} core ms:"
    for vn, vd in VARIANTS:
        msg += f" {vn} {bench(lambda: t64._core_h16(vd).triattn_fwd_h16(q, k, v, bpt, D ** -0.5, False)):.4f}"
    Sp = t64.padded_cols(S)
    if Sp != S:
        pad = lambda x: torch.nn.functional.pad(x, (0, 0, 0, 0, 0, Sp - S))
        qp, kp, vp = pad(q), pad(k), pad(v)
        bp = torch.zeros(B, H, Sp, Sp, device=dev).half()
        t_old = bench(lambda: hs.core_h16().triattn_fwd_h16(qp, kp, vp, bp, D ** -0.5, False))
        t_old_rows = bench(lambda: hs.core_h16().triattn_fwd_h16(qp[:, :S].contiguous(), kp[:, :S].contiguous(), vp[:, :S].contiguous(), bp, D ** -0.5, False)) if False else None
        msg += f" | orig at padded {Sp}: {t_old:.4f}"
    print(msg, flush=True)
