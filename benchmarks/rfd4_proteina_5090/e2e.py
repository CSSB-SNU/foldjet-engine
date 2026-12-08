"""RFD4-Proteina on one RTX 5090, bf16-mixed: the release training step and the inference trunk pass. One arm per process.

Arms (``--arm``):
  release   upstream as released: TriMul ``cuequivariance`` (0.12: fused in compiled inference, its torch formula in training on sm_120),
            SDPA attention, per-block torch.compile
  triton    the same with the engine TriMul (portable Triton)
  cuda      the same with the engine TriMul (RTX 5090 CUDA)
  +pt       (suffix of an engine arm) the PairTransition on the Triton kernels
  +bias     (suffix) the attention pair bias on one Triton pass and the engine pair-bias attention core (fp32 logits in training)
``--timing compile`` runs the compiled blocks; ``--timing graph`` replays each whole pass from one CUDA graph.

``--mode train``: the step of the prior H100 harness (tag archive/rfd4-proteina-2, bench/e2e_engine.py), B ``--batch`` N ``--length``
(15/16 of the tokens real): AE encoder (12 blocks, no grad) + features (fwd + bwd, stand-in Linears) + 2.05 x no-grad trunk pass + grad
trunk pass (recycle projections + 14 attention + 7 pair updates, fwd + bwd) + heads (fwd + bwd) + fused AdamW.
``--mode infer``: the no-grad trunk pass at B ``--batch``, every ``--length``, modules in eval mode.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

import common
from common import D, DC, DP, L_AE, L_TRUNK

E_NOGRAD = 2.05
F_SEQ, F_COND, F_PAIR = 640, 512, 108


def ac():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def timed(fn, warmup=4, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        out.append(e0.elapsed_time(e1))
    return sorted(out)[len(out) // 2]


def graphed(fn, *, weights_move: bool = False):
    """``fn`` captured into one CUDA graph; returns its replay. ``weights_move``: a no-grad pass inside a training loop. The RTX 5090 CUDA
    TriMul's inference path serves a capture from the weight forms its eager warm-up folded (replays would keep those weights for good):
    they are dropped before the capture, so the graph folds the weights as they are at every replay."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(4):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    if weights_move:
        from foldjet_engine.capture import clear_weight_caches

        clear_weight_caches()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph.replay


class Trunk:
    """The recycle projections and the trunk of one arm, on one batch shape."""

    def __init__(self, arm: str, batch: int, n: int, dev, seed: int = 0):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.attn = [common.randomise(common.attention_block(dev), g) for _ in range(L_TRUNK)]
        self.pairs = [common.randomise(common.pair_update(dev), g) for _ in range(L_TRUNK // 2)]
        mk = common.upnorm.make_norm
        self.recycle = common.randomise(
            torch.nn.ModuleDict({"sn": mk(D), "sp": torch.nn.Linear(D, D, bias=False), "zn": mk(DP), "zp": torch.nn.Linear(DP, DP, bias=False)}).to(dev), g)  # fmt: skip
        common.apply_arm(arm, self.attn, self.pairs)
        self.A = [torch.compile(m, dynamic=False) for m in self.attn]
        self.P = [torch.compile(m, dynamic=False) for m in self.pairs]
        self.params = [p for m in (*self.attn, *self.pairs, self.recycle) for p in m.parameters() if p.requires_grad]
        self.mask = (torch.arange(n, device=dev) < n - n // 16).expand(batch, n).contiguous()
        pm = self.mask[:, :, None] & self.mask[:, None, :]
        self.s0 = (torch.randn(batch, n, D, device=dev, generator=g) * self.mask[..., None]).bfloat16()
        self.z0 = (torch.randn(batch, n, n, DP, device=dev, generator=g) * pm[..., None]).bfloat16()
        self.cond = torch.randn(batch, n, DC, device=dev, generator=g).bfloat16()

    def forward(self):
        rc = self.recycle
        with ac():
            s = self.s0 + rc["sp"](rc["sn"](self.s0))
            z = (self.z0 + rc["zp"](rc["zn"](self.z0))).contiguous()
            return common.trunk(s, z, self.cond, self.mask, self.A, self.P)

    def no_grad_pass(self):
        with torch.no_grad():
            return self.forward()

    def grad_pass(self):
        for p in self.params:  # zero_grad(set_to_none=True), as Lightning
            p.grad = None
        s, _z = self.forward()  # upstream: the final z feeds nothing
        s.float().pow(2).mean().backward()


def shared_parts(batch: int, n: int, dev, timing: str):
    """The parts both sides run unchanged: AE encoder, features, heads (ms each)."""
    from rfproteina.nn.modules.adaptive_ln_scale import AdaptiveLayerNorm
    from rfproteina.nn.modules.seq_transition_af3 import Transition

    g = torch.Generator(device=dev).manual_seed(1)
    ae = [common.randomise(common.ae_block(dev), g).eval().requires_grad_(False) for _ in range(L_AE)]
    mk = common.upnorm.make_norm
    feat = common.randomise(torch.nn.ModuleDict({
        "seq": torch.nn.Linear(F_SEQ, D), "cond": torch.nn.Linear(F_COND, DC), "c1": Transition(DC, 2), "c2": Transition(DC, 2),
        "pair": torch.nn.Linear(F_PAIR, DP), "pair_ln": mk(DP), "pair_cond": torch.nn.Linear(F_COND, DC),
        "pair_adaln": AdaptiveLayerNorm(dim=DP, dim_cond=DC, preserve_dtype=True)}).to(dev), g)  # fmt: skip
    heads = common.randomise(torch.nn.ModuleDict({
        "lat": torch.nn.Sequential(mk(D), torch.nn.Linear(D, 32, bias=False)), "ca": torch.nn.Sequential(mk(D), torch.nn.Linear(D, 3, bias=False)),
        "seq": torch.nn.Sequential(mk(D), torch.nn.Linear(D, 147, bias=False)), "iq": torch.nn.Linear(D, D, bias=False),
        "ik": torch.nn.Linear(D, D, bias=False)}).to(dev), g)  # fmt: skip
    cae = [torch.compile(m, dynamic=False) for m in ae]
    mask = (torch.arange(n, device=dev) < n - n // 16).expand(batch, n).contiguous()
    x_seq, x_cond = torch.randn(batch, n, F_SEQ, device=dev), torch.randn(batch, n, F_COND, device=dev)
    x_pair, x_pc = torch.randn(batch, n, n, F_PAIR, device=dev).bfloat16(), torch.randn(batch, F_COND, device=dev)
    ae_in, ae_c = torch.randn(batch, n, D, device=dev).bfloat16(), torch.randn(batch, n, 128, device=dev).bfloat16()
    s_h = torch.randn(batch, n, D, device=dev).bfloat16()

    def part_ae():
        with torch.no_grad(), ac():
            s = ae_in
            for blk in cae:
                s = blk(s, None, ae_c, mask)

    def part_feat():
        for p in feat.parameters():
            p.grad = None
        with ac():
            cc = feat["c2"](feat["c1"](feat["cond"](x_cond), mask), mask)
            s = feat["seq"](x_seq) * mask[..., None]
            pm = mask[:, :, None] & mask[:, None, :]
            z = feat["pair_adaln"](feat["pair_ln"](feat["pair"](x_pair)), feat["pair_cond"](x_pc), pm)
        (s.float().sum() + z.float().sum() + cc.float().sum()).backward()

    def part_heads():
        for p in heads.parameters():
            p.grad = None
        s = s_h.detach().requires_grad_()
        with ac():
            sd = s.detach()
            loss = (heads["lat"](s).float().pow(2).mean() + heads["ca"](s).float().pow(2).mean() + heads["seq"](sd).float().pow(2).mean()
                    + torch.bmm(heads["iq"](sd), heads["ik"](sd).transpose(1, 2)).float().pow(2).mean())  # fmt: skip
        loss.backward()

    if timing == "graph":
        part_ae = graphed(part_ae)
    times = {"ae": timed(part_ae), "features": timed(part_feat), "heads": timed(part_heads)}
    return times, [p for m in (feat, heads) for p in m.parameters()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="release | triton | cuda, plus engine pieces: cuda+pt")
    ap.add_argument("--mode", required=True, choices=["train", "infer"])
    ap.add_argument("--timing", default="graph", choices=["compile", "graph"])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--length", type=int, nargs="+", default=[256])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 1024
    torch._dynamo.config.recompile_limit = 1024
    dev = torch.device("cuda")
    wrap = graphed if a.timing == "graph" else (lambda f: f)
    base = dict(arm=a.arm, mode=a.mode, timing=a.timing, batch=a.batch)

    def emit(**r):
        line = json.dumps({**base, **r})
        print(line, flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(line + "\n")

    for n in a.length:
        torch.cuda.reset_peak_memory_stats()
        if a.mode == "infer":
            tr = Trunk(a.arm, a.batch, n, dev)
            for m in (*tr.attn, *tr.pairs):
                m.eval()  # the engine pair bias is fp32 in training passes and bf16, as release, in inference
            ms = timed(wrap(tr.no_grad_pass))
            emit(length=n, part="trunk", ms=ms, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
            del tr
            torch._dynamo.reset()
            torch.cuda.empty_cache()
            continue
        times, other = shared_parts(a.batch, n, dev, a.timing)
        tr = Trunk(a.arm, a.batch, n, dev)
        ng = timed(graphed(tr.no_grad_pass, weights_move=True) if a.timing == "graph" else tr.no_grad_pass)
        torch.cuda.reset_peak_memory_stats()
        gp = timed(wrap(tr.grad_pass), warmup=3, iters=7)
        peak = torch.cuda.max_memory_allocated() / 2**30
        reserved = torch.cuda.max_memory_reserved() / 2**30
        params = tr.params + other
        for p in params:
            p.grad = torch.zeros_like(p)
        opt = torch.optim.AdamW(params, lr=1e-4, fused=True)
        t_opt = timed(opt.step)
        step = times["ae"] + times["features"] + E_NOGRAD * ng + gp + times["heads"] + t_opt
        emit(length=n, part="step", ms=step, no_grad_pass=ng, grad_pass=gp, optimizer=t_opt, **times, peak_gb=peak,
             reserved_gb=reserved, total_s=time.time() - t0, params_m=sum(p.numel() for p in params) / 1e6)  # fmt: skip
        assert math.isfinite(step)


if __name__ == "__main__":
    main()
