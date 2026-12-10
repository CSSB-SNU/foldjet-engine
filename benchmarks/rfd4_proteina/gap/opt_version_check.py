"""Do the optimizers bump param._version (the key of the RFD4 per-version bf16 weight caches: rfd4_tok TokBlock / CondMods, rfd4_ae)?
And does a token block see a weight update made by each optimizer: block output after the step vs the same block with its cache cleared."""
import importlib.util, math, sys, types
from pathlib import Path
B_ = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(B_))
import _isolate  # noqa: E402
import torch  # noqa: E402
UP = B_.parent / "upstream/src/rfproteina"
pkg = types.ModuleType("rfproteina"); pkg.__path__ = [str(UP)]; sys.modules["rfproteina"] = pkg
u = types.ModuleType("rfproteina.utils"); u.__path__ = [str(UP / "utils")]; sys.modules["rfproteina.utils"] = u
c_ = types.ModuleType("rfproteina.utils.common"); c_.exists = lambda o: o is not None; c_.default = lambda o, d: o if o is not None else d
sys.modules["rfproteina.utils.common"] = c_
spec = importlib.util.spec_from_file_location("grouped_muon", str(UP / "utils/grouped_muon.py")); gm = importlib.util.module_from_spec(spec); spec.loader.exec_module(gm)
from rfproteina.nn.modules import norm as upnorm  # noqa: E402
from rfproteina.nn.modules.attn_n_transition import MultiheadAttnAndTransition  # noqa: E402
import rfd4_engine, rfd4_tok  # noqa: E402
import foldjet_engine.kernels.rfd4_token.cuda.ops as TOK  # noqa: E402
dev = torch.device("cuda")
def mk_params():
    return [torch.nn.Parameter(torch.randn(64, 64, device=dev)), torch.nn.Parameter(torch.randn(64, device=dev))]
opts = {"AdamW fused": lambda p: torch.optim.AdamW(p, lr=1e-2, fused=True),
        "AdamW foreach": lambda p: torch.optim.AdamW(p, lr=1e-2, foreach=True),
        "Adam (default, as the release)": lambda p: torch.optim.Adam(p, lr=1e-2),
        "GroupedMuon (release)": lambda p: gm.GroupedMuon([p[0]], lr=1e-2, adjust_lr_fn="match_rms_adamw")}
for name, mkopt in opts.items():
    ps = mk_params(); o = mkopt(ps)
    for q in ps: q.grad = torch.randn_like(q)
    v0 = [q._version for q in ps]; o.step(); v1 = [q._version for q in ps]
    print(f"[version] {name:32s} 2D param _version {v0[0]} -> {v1[0]}" + (f", 1D {v0[1]} -> {v1[1]}" if "Muon" not in name else ""), flush=True)
# a token block: does its cached bf16 weight follow an update by each optimizer?
upnorm.set_norm_type("rmsnorm_torch_fused")
B, N = 2, 256
mask = (torch.arange(N, device=dev) < 240).expand(B, N).contiguous()
x = torch.randn(B, N, 768, device=dev).bfloat16(); cond = torch.randn(B, N, 256, device=dev).bfloat16()
bias = torch.randn(B, 12, N, N, device=dev).bfloat16()
for name, mkopt in opts.items():
    torch.manual_seed(0)
    blk = MultiheadAttnAndTransition(dim_token=768, dim_pair=384, nheads=12, dim_cond=256, residual_mha=True, residual_transition=True,
                                     parallel_mha_transition=False, use_attn_pair_bias=True, use_qkln=True).to(dev)
    with torch.no_grad():
        for sc in (blk.mhba.scale_output, blk.transition.scale_output):
            sc.to_adaln_zero_gamma[0].bias.fill_(0.0)   # let the token path through
    rfd4_engine.use_engine_attn_bias(blk); rfd4_engine.use_trunk_shared_bias([blk]); rfd4_tok.use_engine_token_block([blk])
    two_d = [p for p in blk.parameters() if p.ndim == 2]
    o = mkopt(two_d) if "Muon" in name else mkopt(list(blk.parameters()))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        blk(x, bias, cond, mask)   # fills the cache
    for p in blk.parameters(): p.grad = torch.randn_like(p) * 10
    o.step()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y_cached = blk(x, bias, cond, mask).float()
        for k in [k for k in dir(TOK) if "cache" in k.lower() and isinstance(getattr(TOK, k), dict)]:
            getattr(TOK, k).clear()
        y_fresh = blk(x, bias, cond, mask).float()
    d = ((y_cached - y_fresh).abs().max() / y_fresh.abs().max()).item()
    print(f"[token block] {name:32s} after the step: cached vs fresh-cast output max rel diff {d:.2e}  -> {'STALE weights' if d > 1e-6 else 'ok'}", flush=True)
print("[done]", flush=True)
