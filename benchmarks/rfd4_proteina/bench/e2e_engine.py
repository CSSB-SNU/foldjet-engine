"""One RFD4-Proteina release training step (configs/releases/flow/2026_10_19_hero_pretrain.yaml), upstream release vs the engine, on one
H100, bf16-mixed, B 4 N 256 (240 real), per-block torch.compile as the release. Same model / stand-ins as e2e_train_step.py:

  step = AE encoder (12 blocks, no grad) + features (fwd+bwd, stand-in Linears) + 2.05 x no-grad trunk pass + grad trunk pass
         (recycle proj + 14 attn + 7 pair, fwd+bwd of s^2: the final z feeds nothing upstream) + heads (fwd+bwd) + optimizer (fused AdamW stand-in)

Parameter gradients start at None for every grad pass (zero_grad(set_to_none=True), as Lightning), for both sides.
Configs (argv, any of):
  release   upstream: TriMul cuEquivariance in the grad pass (its torch path in no-grad passes: cueq 0.12 inference segfaults), SDPA attention
  engine    engine TriMul + PairTransition, engine shared attention bias (one pass per pair state, dz adds fused)
  graph     the engine config with the AE, the no-grad pass and the grad pass each replayed from one CUDA graph
One JSON line per (config, part) to --out."""
import argparse, copy, json, math, sys, time, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isolate  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
pkg = types.ModuleType("rfproteina"); pkg.__path__ = [str(HERE.parent / "upstream/src/rfproteina")]; sys.modules["rfproteina"] = pkg
u = types.ModuleType("rfproteina.utils"); u.__path__ = [str(HERE.parent / "upstream/src/rfproteina/utils")]; sys.modules["rfproteina.utils"] = u
c = types.ModuleType("rfproteina.utils.common"); c.exists = lambda o: o is not None; c.default = lambda o, d: o if o is not None else d
sys.modules["rfproteina.utils.common"] = c
from rfproteina.nn.modules import norm as upnorm  # noqa: E402
from rfproteina.nn.modules.attn_n_transition import MultiheadAttnAndTransition  # noqa: E402
from rfproteina.nn.modules.pair_update import PairReprUpdate  # noqa: E402
from rfproteina.nn.modules.adaptive_ln_scale import AdaptiveLayerNorm  # noqa: E402
from rfproteina.nn.modules.seq_transition_af3 import Transition  # noqa: E402
import rfd4_engine  # noqa: E402

import os as _os
N = int(_os.environ.get("E2E_N", "256")); NREAL = N - N // 16   # N 256 -> 240 real (the release benchmark), N 384 -> 360
B = int(_os.environ.get("E2E_B", "4"))
D, DP, H, DC, L_TRUNK, L_AE = 768, 384, 12, 256, 14, 12
E_NOGRAD = 2.05
import os
PW = os.environ.get("ENG_PW", "1") == "1"   # the hadamard pair write fused into the outgoing TriMul (training)
RCOMP = os.environ.get("ENG_RCOMP", "0") == "1"   # recycle projections under torch.compile: no gain (2026-11-11), off
TOK = os.environ.get("ENG_TOK", "1") == "1"   # agent tok: the token side of every attention block on engine CUDA kernels (rfd4_tok)
MODS = os.environ.get("ENG_MODS", "0") == "1"   # batched cond modulations: rejected (grad pass 87.5 -> 94.9 ms, 2026-11-11)
AE = os.environ.get("ENG_AE", "1") == "1"   # agent ae: the frozen AE encoder trunk on engine CUDA kernels (rfd4_ae), engine / graph configs
F_SEQ, F_COND, F_PAIR = 640, 512, 108


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("configs", nargs="*", default=["release", "engine", "graph"])
    a = ap.parse_args(); t0 = time.time()
    print(f"[env] engine {_isolate.check()}", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.cache_size_limit = 1024; torch._dynamo.config.recompile_limit = 1024
    dev = torch.device("cuda"); fh = open(a.out, "a")
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    g = torch.Generator(device=dev).manual_seed(0)
    def rnd(m):
        with torch.no_grad():
            for p in m.parameters():
                p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2 else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))
        return m

    upnorm.set_norm_type("layer_norm")
    ae_blocks = [rnd(MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=H, dim_cond=128, residual_mha=True, residual_transition=True,
                 parallel_mha_transition=False, use_attn_pair_bias=False, use_qkln=True).to(dev)).eval() for _ in range(L_AE)]
    for blk in ae_blocks:
        blk.requires_grad_(False)
    upnorm.set_norm_type("rmsnorm_torch_fused")
    mk = upnorm.make_norm
    attn = [rnd(MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=H, dim_cond=DC, residual_mha=True, residual_transition=True,
            parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True, attention_type="torch").to(dev)) for _ in range(L_TRUNK)]
    pairs = [rnd(PairReprUpdate(token_dim=D, pair_dim=DP, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False, pair_write="hadamard",
             checkpoint_tri_mult=False, tri_mult_backend="cuequivariance").to(dev)) for _ in range(7)]
    feat = torch.nn.ModuleDict({"seq": torch.nn.Linear(F_SEQ, D), "cond": torch.nn.Linear(F_COND, DC), "c1": Transition(DC, 2), "c2": Transition(DC, 2),
            "pair": torch.nn.Linear(F_PAIR, DP), "pair_ln": mk(DP), "pair_cond": torch.nn.Linear(F_COND, DC),
            "pair_adaln": AdaptiveLayerNorm(dim=DP, dim_cond=DC, preserve_dtype=True)}).to(dev); rnd(feat)
    recyc = torch.nn.ModuleDict({"sn": mk(D), "sp": torch.nn.Linear(D, D, bias=False), "zn": mk(DP), "zp": torch.nn.Linear(DP, DP, bias=False)}).to(dev); rnd(recyc)
    heads = torch.nn.ModuleDict({"lat": torch.nn.Sequential(mk(D), torch.nn.Linear(D, 32, bias=False)), "ca": torch.nn.Sequential(mk(D), torch.nn.Linear(D, 3, bias=False)),
             "seq": torch.nn.Sequential(mk(D), torch.nn.Linear(D, 147, bias=False)), "iq": torch.nn.Linear(D, D, bias=False), "ik": torch.nn.Linear(D, D, bias=False)}).to(dev); rnd(heads)
    cae = [torch.compile(m, dynamic=False) for m in ae_blocks]

    mask = (torch.arange(N, device=dev) < NREAL).expand(B, N).contiguous()
    x_seq = torch.randn(B, N, F_SEQ, device=dev); x_cond = torch.randn(B, N, F_COND, device=dev)
    x_pair = torch.randn(B, N, N, F_PAIR, device=dev).bfloat16(); x_pc = torch.randn(B, F_COND, device=dev)
    ae_in = torch.randn(B, N, D, device=dev).bfloat16(); ae_c = torch.randn(B, N, 128, device=dev).bfloat16()

    def features():
        with ac():
            cc = feat["c2"](feat["c1"](feat["cond"](x_cond), mask), mask)
            s = feat["seq"](x_seq) * mask[..., None]
            pm = mask[:, :, None] & mask[:, None, :]
            z = feat["pair_ln"](feat["pair"](x_pair))
            z = feat["pair_adaln"](z, feat["pair_cond"](x_pc), pm)
        return s, z, cc
    with torch.no_grad():
        s0, z0, cc0 = features()
    s0, z0, cc0 = s0.contiguous(), z0.contiguous(), cc0.contiguous()

    def timed(fn, iters=6):
        for _ in range(3):
            fn()
        torch.cuda.synchronize(); ts = []
        for _ in range(iters):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
        return sorted(ts)[len(ts) // 2]

    def graphed(fn):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        return gr.replay

    totals = {}
    def rec(cfg, part, ms, mult=1.0, note=""):
        r = {"config": cfg, "part": part, "ms": ms, "mult": mult, "ms_per_step": ms * mult, "note": note}
        fh.write(json.dumps(r) + "\n"); fh.flush()
        totals[cfg] = totals.get(cfg, 0.0) + ms * mult
        print(f"[{cfg:8s}] {part:34s} {ms:8.3f} ms x {mult:4.2f} = {ms * mult:8.3f}  {note}  (t={time.time() - t0:.0f}s)", flush=True)

    # shared parts (the same code on both sides)
    def part_ae():
        with torch.no_grad(), ac():
            s = ae_in
            for blk in cae:
                s = blk(s, None, ae_c, mask)
    def part_feat():
        for p in feat.parameters(): p.grad = None
        s, z, cc = features()
        (s.float().sum() + z.float().sum() + cc.float().sum()).backward()
    def head_out(s):
        with ac():
            sd = s.detach()
            return heads["lat"](s).float().pow(2).mean() + heads["ca"](s).float().pow(2).mean() + heads["seq"](sd).float().pow(2).mean() + \
                torch.bmm(heads["iq"](sd), heads["ik"](sd).transpose(1, 2)).float().pow(2).mean()
    def part_heads():
        for p in heads.parameters(): p.grad = None
        head_out(s0.detach().requires_grad_()).backward()
    t_ae, t_feat, t_heads = timed(part_ae), timed(part_feat), timed(part_heads)
    params_all = [p for m in (*attn, *pairs, feat, recyc, heads) for p in m.parameters()]
    for p in params_all:
        p.grad = torch.zeros_like(p)
    opt = torch.optim.AdamW(params_all, lr=1e-4, fused=True)
    t_opt = timed(opt.step)
    nparam = sum(p.numel() for p in params_all)
    t_ae_graph = timed(graphed(part_ae))
    t_ae_eng, t_ae_eng_graph = t_ae, t_ae_graph
    if AE:
        from foldjet_engine.modules import rfd4_ae
        eng_ae = rfd4_ae.use_engine_ae(ae_blocks)
        def part_ae_eng():
            with torch.no_grad(), ac():
                eng_ae(ae_in, ae_c, mask)
        t_ae_eng, t_ae_eng_graph = timed(part_ae_eng), timed(graphed(part_ae_eng))

    def build(cfg):
        A_mods = attn if cfg == "release" else copy.deepcopy(attn)
        P_mods = pairs if cfg == "release" else copy.deepcopy(pairs)
        if cfg == "release":
            P_ng_mods = copy.deepcopy(pairs)
            for m in P_ng_mods:
                m.tri_mult_out.set_backend("torch"); m.tri_mult_in.set_backend("torch")
            shared = False
        else:
            for m in P_mods:
                rfd4_engine.use_engine_trimul(m, backend="cuda"); rfd4_engine.use_engine_pair_transition(m)
                if PW: rfd4_engine.use_engine_pair_write(m)
            for m in A_mods:
                rfd4_engine.use_engine_attn_bias(m)
            rfd4_engine.use_trunk_shared_bias(A_mods)
            if MODS:
                rfd4_engine.use_block_mods(A_mods)
            if TOK:
                import rfd4_tok
                rfd4_tok.use_engine_token_block(A_mods)
            P_ng_mods = P_mods
            shared = True
        rc = copy.deepcopy(recyc)
        A = A_mods if (cfg != "release" and TOK) else [torch.compile(m, dynamic=False) for m in A_mods]
        P = [torch.compile(m, dynamic=False) for m in P_mods]
        P_ng = P if P_ng_mods is P_mods else [torch.compile(m, dynamic=False) for m in P_ng_mods]
        params = [p for m in (*A_mods, *P_mods, rc) for p in m.parameters() if p.requires_grad]
        groups = rfd4_engine.trunk_groups(L_TRUNK)
        def trunk(s, z, PP):
            with ac():
                if shared:
                    cm = rfd4_tok.cond_mods(A_mods, cc0) if TOK else (rfd4_engine.cond_mods(A_mods, cc0) if MODS else [cc0] * L_TRUNK)
                    for grp in groups:
                        biases, z = rfd4_engine.shared_biases(z, mask, [A_mods[i] for i in grp])
                        for i, bb in zip(grp, biases):
                            s = A[i](s, bb, cm[i], mask)
                        if grp[-1] < L_TRUNK - 1:
                            z = PP[grp[-1] // 2](s, z, mask)
                    return s, z
                for i in range(L_TRUNK):
                    s = A[i](s, z, cc0, mask)
                    if i < L_TRUNK - 1 and i % 2 == 0:
                        z = PP[i // 2](s, z, mask)
            return s, z
        def recycle_eager(s, z):
            with ac():
                return s0 + rc["sp"](rc["sn"](s)), (z0 + rc["zp"](rc["zn"](z))).contiguous()
        recycle = torch.compile(recycle_eager, dynamic=False) if (cfg != "release" and RCOMP) else recycle_eager
        s_in, z_in = s0.clone(), z0.clone()
        def ng():
            with torch.no_grad():
                s, z = recycle(s_in, z_in)
                return trunk(s, z, P_ng)
        def gp(grad_none=True):
            if grad_none:
                for p in params: p.grad = None
            s, z = recycle(s_in, z_in)
            s, z = trunk(s, z, P)
            s.float().pow(2).mean().backward()   # upstream: s, _z = self._run_trunk(...) -- the final z feeds nothing (no z loss)
        return ng, gp, params

    for cfg in a.configs:
        if cfg == "graph" and "engine" in a.configs:
            ng, gp = eng_ng, eng_gp   # noqa: F821 (the engine build, reused)
        else:
            ng, gp, params = build("release" if cfg == "release" else "engine")
            if cfg == "engine":
                eng_ng, eng_gp = ng, gp   # noqa: F841
        if os.environ.get("PROFILE") and cfg == "engine":
            from collections import defaultdict
            for pname, pf in (("no-grad", ng), ("grad", gp)):
                for _ in range(3): pf()
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    pf(); torch.cuda.synchronize()
                ks, kn = defaultdict(float), defaultdict(int)
                for e in prof.events():
                    if e.device_type == torch.autograd.DeviceType.CUDA:
                        ks[e.name[:70]] += e.device_time; kn[e.name[:70]] += 1
                tot = sum(ks.values())
                print(f"== {pname} pass kernel sum {tot / 1e3:.2f} ms", flush=True)
                for k, v in sorted(ks.items(), key=lambda kv: -kv[1])[:30]:
                    print(f"  {v / 1e3:7.3f} ms {100 * v / tot:5.1f} % x{kn[k]:3d}  {k}", flush=True)
        try:
            if cfg == "graph":
                rec(cfg, "AE encoder (CUDA graph)", t_ae_eng_graph, 1.0, "engine rfd4_ae" if AE else "")
                rec(cfg, "features (fwd+bwd)", t_feat)
                rec(cfg, "no-grad trunk pass (CUDA graph)", timed(graphed(ng)), E_NOGRAD)
                # the grad pass captured with grads None: the stolen grads live in the graph pool and are rewritten each replay
                rec(cfg, "grad trunk pass (CUDA graph)", timed(graphed(gp)))
            else:
                rec(cfg, "AE encoder (no grad)", t_ae_eng if cfg != "release" else t_ae, 1.0, "engine rfd4_ae" if AE and cfg != "release" else "")
                rec(cfg, "features (fwd+bwd)", t_feat)
                rec(cfg, "no-grad trunk pass", timed(ng), E_NOGRAD)
                rec(cfg, "grad trunk pass", timed(gp))
            rec(cfg, "heads (fwd+bwd)", t_heads)
            rec(cfg, "optimizer", t_opt, 1.0, f"fused AdamW {nparam / 1e6:.0f} M")
        except Exception as e:  # noqa: BLE001
            rec(cfg, "FAILED", float("nan"), 0, f"{type(e).__name__}: {str(e)[:300]}")
            import traceback; traceback.print_exc()
        print(f"[{cfg:8s}] STEP {totals.get(cfg, float('nan')):8.2f} ms", flush=True)
    if "release" in totals:
        for cfg, t in totals.items():
            print(f"[speedup] {cfg:8s} {totals['release'] / t:5.2f}x vs release", flush=True)
    fh.close(); print("[all done]", flush=True)


if __name__ == "__main__":
    main()
