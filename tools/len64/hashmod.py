"""Bit-equality at 128-multiples: sha256 of the cuda outputs / gradients of TriangleAttention modules (run once per source tree, diff the outputs).
usage: python hashmod.py OUT.txt"""
import hashlib, sys
import torch
from foldjet_engine.modules.triangle import TriangleAttention


def h(t):
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]


out = open(sys.argv[1], "w")
CASES = [(128, 4, {}), (128, 4, {"model": "af3"}), (64, 4, {"model": "af3"}), (64, 4, {}), (256, 8, {}), (320, 10, {}), (64, 2, {})]
for d, hh, kw in CASES:
    for starting in (True, False):
        for L in (128, 256, 384):
            for mode in ("eval", "train"):
                torch.manual_seed(0)
                m = TriangleAttention(d, hh, starting=starting, master_weights=True, backend="cuda", **({**kw, "p_drop": 0.0} if mode == "train" else kw)).cuda()
                with torch.no_grad():
                    for p in m.parameters():
                        if p.dim() == 2:
                            p.normal_(0, p.shape[1] ** -0.5)
                g = torch.Generator(device="cuda").manual_seed(3)
                x = torch.randn(1, L, L, d, device="cuda", generator=g).bfloat16()
                mask = torch.ones(1, L, dtype=torch.bool, device="cuda"); mask[0, L - 17:] = False
                line = f"{d} {hh} {kw} {starting} {L} {mode} "
                try:
                    if mode == "eval":
                        m.eval()
                        with torch.no_grad():
                            line += h(m(x, mask=mask))
                    else:
                        m.train()
                        xi = x.clone().requires_grad_(True)
                        with torch.autocast("cuda", torch.bfloat16):
                            y = m(xi, mask=mask)
                        (y.float() * torch.randn(y.shape, device="cuda", generator=g)).sum().backward()
                        line += h(y) + " " + h(xi.grad) + " " + " ".join(h(p.grad) for p in m.parameters() if p.grad is not None)
                except Exception as e:
                    line += "ERR " + type(e).__name__ + str(e)[:80]
                print(line, file=out, flush=True)
