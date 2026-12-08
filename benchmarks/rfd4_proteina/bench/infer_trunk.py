"""One inference trunk pass (recycle projections + 14 attention blocks + 7 pair updates, no grad, eval mode, bf16-mixed), release
configuration vs the engine, on one H100:

  release         upstream modules, per-block torch.compile, TriMul cuEquivariance (--release-trimul torch: its torch path)
  release+graph   the same compiled pass replayed from one CUDA graph (not what upstream's sampler does; shown for fairness)
  engine          engine TriMul + PairTransition (compiled pair blocks), shared attention bias, engine token blocks
  engine+graph    the engine pass replayed from one CUDA graph

Each graph replay is compared with the eager call it was captured from. One JSON line per (shape, config)."""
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
import rfd4_engine, rfd4_tok  # noqa: E402

D, DP, H, DC, L = 768, 384, 12, 256, 14


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default="1x256,1x384,1x512,4x256")
    ap.add_argument("--configs", default="release,engine")
    ap.add_argument("--release-trimul", default="cuequivariance", choices=("cuequivariance", "torch"))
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
                p.copy_(torch.randn(p.shape, generator=g, device=dev) / math.sqrt(p.shape[-1]) if p.ndim >= 2
                        else 1 + 0.1 * torch.randn(p.shape, generator=g, device=dev))
        return m.eval()

    upnorm.set_norm_type("rmsnorm_torch_fused"); mk = upnorm.make_norm
    attn = [rnd(MultiheadAttnAndTransition(dim_token=D, dim_pair=DP, nheads=H, dim_cond=DC, residual_mha=True, residual_transition=True,
            parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True, attention_type="torch").to(dev)) for _ in range(L)]
    pairs = [rnd(PairReprUpdate(token_dim=D, pair_dim=DP, use_tri_mult=True, tri_mult_c=256, tri_mult_bias=False, pair_write="hadamard",
             checkpoint_tri_mult=False, tri_mult_backend=a.release_trimul).to(dev)) for _ in range(7)]
    rc = rnd(torch.nn.ModuleDict({"sn": mk(D), "sp": torch.nn.Linear(D, D, bias=False), "zn": mk(DP),
                                  "zp": torch.nn.Linear(DP, DP, bias=False)}).to(dev))

    def timed(fn, iters=10):
        for _ in range(3):
            fn()
        torch.cuda.synchronize(); ts = []
        for _ in range(iters):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
        return sorted(ts)[len(ts) // 2]

    for shape in a.shapes.split(","):
        B, N = (int(v) for v in shape.split("x"))
        mask = (torch.arange(N, device=dev) < N - N // 16).expand(B, N).contiguous()
        pm = (mask[:, :, None] & mask[:, None, :])[..., None]
        torch.manual_seed(1)
        s0 = (torch.randn(B, N, D, device=dev) * mask[..., None]).bfloat16()
        z0 = (torch.randn(B, N, N, DP, device=dev) * pm).bfloat16()
        cc = torch.randn(B, N, DC, device=dev).bfloat16()
        for cfg in a.configs.split(","):
            eng = cfg == "engine"
            A_mods, P_mods = (copy.deepcopy(attn), copy.deepcopy(pairs)) if eng else (attn, pairs)
            if eng:
                for m in P_mods:
                    rfd4_engine.use_engine_trimul(m, backend="cuda"); rfd4_engine.use_engine_pair_transition(m)
                for m in A_mods:
                    rfd4_engine.use_engine_attn_bias(m)
                rfd4_engine.use_trunk_shared_bias(A_mods); rfd4_tok.use_engine_token_block(A_mods)
            A = A_mods if eng else [torch.compile(m, dynamic=False) for m in A_mods]
            P = [torch.compile(m, dynamic=False) for m in P_mods]
            out = torch.empty(B, N, D, device=dev, dtype=torch.float32)

            def run():
                with torch.no_grad(), ac():
                    s = s0 + rc["sp"](rc["sn"](s0))
                    z = (z0 + rc["zp"](rc["zn"](z0))).contiguous()
                    if eng:
                        cm = rfd4_tok.cond_mods(A_mods, cc)
                        for grp in rfd4_engine.trunk_groups(L):
                            biases, z = rfd4_engine.shared_biases(z, mask, [A_mods[i] for i in grp])
                            for i, bb in zip(grp, biases):
                                s = A[i](s, bb, cm[i], mask)
                            if grp[-1] < L - 1:
                                z = P[grp[-1] // 2](s, z, mask)
                    else:
                        for i in range(L):
                            s = A[i](s, z, cc, mask)
                            if i < L - 1 and i % 2 == 0:
                                z = P[i // 2](s, z, mask)
                    out.copy_(s)

            def rec(name, ms, note=""):
                r = {"B": B, "N": N, "config": name, "ms": ms, "note": note}
                fh.write(json.dumps(r) + "\n"); fh.flush()
                print(f"[B{B} N{N}] {name:14s} {ms:9.3f} ms  {note}  (t={time.time() - t0:.0f}s)", flush=True)

            try:
                rec(cfg, timed(run), f"trimul {'engine' if eng else a.release_trimul}")
                st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(3):
                        run()
                torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
                run(); torch.cuda.synchronize(); ref = out.clone()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    run()
                out.zero_()
                ms = timed(gr.replay)
                diff = ((out - ref).abs().max() / ref.abs().max()).item()
                rec(cfg + "+graph", ms, f"replay vs eager max rel {diff:.1e}")
                del gr
            except Exception as e:  # noqa: BLE001
                rec(cfg + " FAILED", float("nan"), f"{type(e).__name__}: {str(e)[:300]}")
            torch.cuda.empty_cache()
    print("[all done]", flush=True)


if __name__ == "__main__":
    main()
