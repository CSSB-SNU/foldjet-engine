"""RFD4-Proteina trunk attention block, token side, on H100: ``tok.cu`` row kernels + mma.sync pair-bias attention + cuBLAS GEMMs.

:class:`TokBlock` (one autograd Function per block) computes, from x [M, D] bf16, the precomputed pair bias [B, H, N, N] bf16 (natural units,
masked as upstream) and the block's cond-only pre-activations ya = (pg1 | b1), yb = (pg2 | b2), ys = (ps1 | ps2) (each [M, 2D]; rows may be
strided views of the all-block cond GEMM outputs of :class:`CondMods`)::

    x0 = m x
    a  = m (RMS(x0) sigmoid(pg1) + b1);   h = RMS_w(a)                                    R1
    P  = h [Wq; Wk; Wv; Wg]^T + [bq; bk; bv; bg]                                          cuBLAS
    qn = RMS_wq(q), kn = RMS_wk(k)                                                        R2
    og = sigmoid(g) softmax(qn kn^T / 8 + bias) v                                         attention (mma.sync)
    y1 = og Wo^T + bo                                                                     cuBLAS
    x1 = m (y1 sigmoid(ps1) + x0);   t = m (RMS(x1) sigmoid(pg2) + b2)                    R3
    U  = t Win^T;  hs = silu(U_z) U_u                                                     cuBLAS + SwiGLU
    y2 = hs Wout^T;  out = m (y2 sigmoid(ps2) + x1)                                       cuBLAS + R4

the upstream statements (``attn_n_transition.py``, ``pair_bias_attn.py``, ``adaptive_ln_scale.py``, ``seq_transition_af3.py``) for a 0/1 mask.
:class:`CondMods` computes every block's (ya, yb, ys) from one cond: ``norm_cond(cond)`` of the 2 L AdaLNs (one row pass writes the 2 L
bf16 copies, as upstream rounds them), one batched GEMM for their gamma | beta Linears, one GEMM for the 2 L output-scale Linears.
Backward: analytic (fp32 row math, bf16 storage, fp32 weight gradients, fixed-order sums only: bitwise repeatable). The blocks write their
cond gradients straight into CondMods' gradient buffers (``_SLOTS``), so the cond backward needs no stacking copy.

bf16 weight copies are cached per parameter set and refreshed when any parameter's version counter moves (an optimizer step), never under
CUDA-graph capture (there the cast is part of the graph).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

from foldjet_engine.kernels._capture import tensor_serial, weight_cache
from foldjet_engine.kernels._grad_into import accumulate, fresh, target

_dir = Path(__file__).parent


_ARCH = {"sm90": "90a", "sm86": "86"}


def _default_arch() -> str:
    from foldjet_engine.kernels._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6" if arch == "sm86" else "9.0")
    extra = ["-DRFD4_SM86"] if arch == "sm86" else []
    return load_extension(name=f"rfd4_tok_{arch}", sources=[str(_dir / "tok.cu")], verbose=False,
                extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "--expt-relaxed-constexpr",
                                                *extra, "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-lineinfo", f"-I{_dir}"]),
                extra_cflags=["-std=c++17", "-O3", *extra], extra_ldflags=["-lcublas"])


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


#: The extents an inference forward takes (the ragged attention, ``attn_rg.cu``): a multiple of 16 rows, not of the 64-row tile.
RAGGED_QUANTUM = 16


@functools.lru_cache(maxsize=None)
def _ext_rg_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6" if arch == "sm86" else "9.0")
    extra = ["-DRFD4_SM86"] if arch == "sm86" else []
    return load_extension(name=f"rfd4_tok_rg_{arch}", sources=[str(_dir / "attn_rg.cu")], verbose=False,
                extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "--expt-relaxed-constexpr",
                                                *extra, "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-lineinfo", f"-I{_dir}"]),
                extra_cflags=["-std=c++17", "-O3", *extra])


def ext_rg(arch: str | None = None):
    return _ext_rg_for(_default_arch() if arch is None else arch)


def supported(x: torch.Tensor, bias: torch.Tensor, heads: int, dim_head: int) -> str | None:
    """None when :class:`TokBlock` serves the call, else the reason."""
    if not (x.is_cuda and torch.cuda.get_device_capability(x.device) in ((9, 0), (8, 6))):
        return "H100 (sm_90) or Ampere (sm_86) only"
    if x.dim() != 3 or x.shape[-1] != 768:
        return "token width 768 only (row kernels)"
    if heads * dim_head != x.shape[-1] or dim_head != 64:
        return "head width 64"
    if bias.dim() != 4 or tuple(bias.shape) != (x.shape[0], heads, x.shape[1], x.shape[1]) or bias.dtype not in (torch.bfloat16, torch.float32):
        return "bias [B, H, N, N] bf16 / fp32"
    if x.shape[1] > 512 or x.shape[1] % (64 if torch.is_grad_enabled() else RAGGED_QUANTUM):
        return f"N a multiple of {64 if torch.is_grad_enabled() else RAGGED_QUANTUM} (inference {RAGGED_QUANTUM}, training 64), <= 512"
    return None


# ------------------------------------------------------------------------------------------------ bf16 weight copies
_WCACHE = weight_cache("rfd4_token_bf16_weights")
#: set False to recast the weights on every call (the cast is then part of every forward, as under graph capture)
CACHE_WEIGHTS = True


def _cast_flat(segs, ts):
    numel = [s.numel() if torch.is_tensor(s) else int(s) for s in segs]
    flat = torch.empty(sum(numel), device=ts[0].device, dtype=torch.bfloat16)
    ext().cast_seg([s.detach().float().contiguous() if torch.is_tensor(s) else None for s in segs], numel, flat)
    return flat


def bf16_flat(segs, split=None, static=False):
    """segs: list of fp32 tensors or ints (that many zeros); one launch casts them into one flat bf16 buffer (returned). Cached on the
    tensors' identities + version counters (not under graph capture).

    ``static`` (inference: the caller has no autograd on the weights): the buffer is a ``param_forms`` form of the tensors, eager or
    captured alike -- a graph captured after an eager call reads that call's buffer and a replay re-runs no cast (the cast kernels of
    all blocks were ~12 % of a captured RFD4 trunk pass). The caller then gets the whole buffer at once (``split``'s side stream is
    not needed)."""
    ts = [s for s in segs if torch.is_tensor(s)]
    if static and CACHE_WEIGHTS and not any(t.is_inference() for t in ts):
        from foldjet_engine.kernels._capture import param_forms

        flat = param_forms(("rfd4_token_bf16", tuple(int(s) for s in segs if not torch.is_tensor(s)), tuple(torch.is_tensor(s) for s in segs)),
                           ts, lambda: _cast_flat(segs, ts), capture_reads_eager=True)
        return flat if split is None else (flat, None)
    key = tuple((tensor_serial(t), t.data_ptr()) for t in ts) + tuple(s for s in segs if not torch.is_tensor(s))
    # inference tensors have no version counter: a change in place could not be seen, so their casts are never cached
    use = CACHE_WEIGHTS and not torch.cuda.is_current_stream_capturing() and not any(t.is_inference() for t in ts)
    ver = tuple(t._version for t in ts) if use else None
    if use:
        hit = _WCACHE.get(key)
        if hit is not None and hit[0] == ver:
            return hit[1] if split is None else (hit[1], None)
    numel = [s.numel() if torch.is_tensor(s) else int(s) for s in segs]
    flat = torch.empty(sum(numel), device=ts[0].device, dtype=torch.bfloat16)
    src = [s.detach().float().contiguous() if torch.is_tensor(s) else None for s in segs]
    sd = None
    if split is None:
        ext().cast_seg(src, numel, flat)
    else:
        # segs[:split] now (needed first); the rest on the side stream, overlapped with the first kernels: join with sd.join()
        n0 = sum(numel[:split])
        ext().cast_seg(src[:split], numel[:split], flat[:n0])
        sd = _Side(flat.device)
        sd.run(lambda: (ext().cast_seg(src[split:], numel[split:], flat[n0:]), flat)[1])
    if use:
        _WCACHE[key] = (ver, flat)
    return flat if split is None else (flat, sd)


def _split(flat, shapes):
    out, o = [], 0
    for s in shapes:
        n = 1
        for d in s:
            n *= d
        out.append(flat[o:o + n].view(s)); o += n
    return out


def colsum(t2d: torch.Tensor) -> torch.Tensor:
    """fp32 column sums of a [R, C] (row stride free) bf16 / fp32 tensor, fixed order."""
    R, C = t2d.shape
    out = torch.empty(C, device=t2d.device, dtype=torch.float32)
    ext().colsum(t2d, 1, R, C, t2d.stride(0), 0, out)
    return out


# tunables of the attention core: forward key splits (1 or 2), backward query splits (1 or 2); 2 only when N / 64 is even
FWD_KS = 1
BWD_QS = 1
#: the weight-gradient GEMMs run on a side stream, overlapped with the data-gradient chain (joined before backward returns)
OVERLAP = True
_SIDE: dict = {}


class _Side:
    """``run(f, *a)``: f(*a) on the side stream after everything queued so far on the current stream; ``join()`` before returning."""

    def __init__(self, dev):
        self.main = torch.cuda.current_stream(dev)
        s = _SIDE.get(dev) if OVERLAP else None
        if OVERLAP and s is None:
            s = _SIDE[dev] = torch.cuda.Stream(device=dev)
        self.side = s

    def run(self, f, *a):
        if self.side is None:
            return f(*a)
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            r = f(*a)
        if r is not None:
            r.record_stream(self.main)  # allocated on the side stream, consumed on the main one
        return r

    def call(self, f, *a):
        """``run`` for an f returning a list of tensors / None."""
        if self.side is None:
            return f(*a)
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            r = f(*a)
        for t in r:
            if t is not None:
                t.record_stream(self.main)
        return r

    def join(self):
        if self.side is not None:
            self.main.wait_stream(self.side)


def _wg(a, b):
    return torch.mm(a.t(), b, out_dtype=torch.float32)


def _wgf(p, a, b):
    """_wg written straight into p.grad when it is zero and nothing else wrote it (_grad_into.fresh): None; else returned."""
    g = fresh(p)
    if g is None:
        return _wg(a, b)
    torch.mm(a.t(), b, out_dtype=torch.float32, out=g)
    return None


_TICKETS: dict = {}


def _tickets(dev):
    t = _TICKETS.get(dev)
    if t is None:
        t = _TICKETS[dev] = torch.zeros(1 << 16, device=dev, dtype=torch.int32)   # colsum_multi tickets (each launch leaves them 0)
    return t


def _wg_group(As, Bs, params):
    """A_i^T B_i (fp32) for each parameter: written / added straight into its .grad (_grad_into) by grouped cuBLAS GEMMs (one per
    write / add kind and 96 entries; all A_i one shape and row stride, all B_i too), else into a new tensor returned in its place."""
    ret, groups = [], {0: ([], [], []), 1: ([], [], [])}
    for a, b, p in zip(As, Bs, params, strict=True):
        g, add = fresh(p), 0
        if g is None:
            g, add = target(p), 1
        if g is None:
            g, add = torch.empty(p.shape, device=a.device, dtype=torch.float32), 0
            ret.append(g)
        else:
            ret.append(None)
        for lst, v in zip(groups[add], (a, b, g)):
            lst.append(v)
    for add, (A, B, O) in groups.items():
        for i in range(0, len(A), 96):
            ext().wgrad_group(A[i:i + 96], B[i:i + 96], O[i:i + 96], add)
    return ret


def _dbias_slot(bias):
    from foldjet_engine.kernels.rfd4_pair_bias.cuda.attn_ops import dbias_slot

    return dbias_slot(bias)


# grad slots: (data_ptr, shape, stride) of a CondMods output -> the view of CondMods' gradient buffer its gradient goes to
_SLOTS: dict = {}


def _key(v):
    return (v.data_ptr(), tuple(v.shape), tuple(v.stride()))


class TokBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bias, ya, yb, ys, bga, bgb, mask, wn, wq, wk, Wqkv, bqkv, Wg, bg, Wo, bo, Win, Wout, eps, train):
        E = ext()
        B, N, D = x.shape
        M, H = B * N, bias.shape[1]
        dev = x.device
        x2 = x.reshape(M, D).contiguous()
        ya2, yb2, ys2 = (t.reshape(M, 2 * D) for t in (ya, yb, ys))
        assert ya2.stride(1) == 1 and yb2.stride(1) == 1 and ys2.stride(1) == 1
        m8 = mask.reshape(M).contiguous()
        m8 = m8.view(torch.uint8) if m8.dtype == torch.bool else m8.to(torch.uint8)   # bool is one byte: no conversion kernel
        dslot = _dbias_slot(bias) if train and bias.dtype == torch.float32 else None   # its gradient: bf16 into the bias pass's buffer
        bias = bias.contiguous()
        nq, ng, F2 = Wqkv.shape[0], Wg.shape[0], Win.shape[0]
        flat, csd = bf16_flat([Wqkv, Wg, bqkv, bg, bo, Wo, Win, Wout], split=5, static=not train)
        # [Wq; Wk; Wv; Wg] [4D, D] and [bq; bk; bv; bg] are adjacent in the flat buffer: views, no copy
        Wcat, bcat, bo16, Wo16, Win16, Wout16 = _split(flat, [(nq + ng, D), (nq + ng,), (D,), (D, D), (F2, D), (D, F2 // 2)])
        f32 = dict(device=dev, dtype=torch.float32)
        h = torch.empty(M, D, device=dev, dtype=torch.bfloat16)
        r1, r2, r3, rq, rk = (torch.empty(M, **f32) for _ in range(5))
        bga, bgb = bga.detach().float().contiguous(), bgb.detach().float().contiguous()
        E.r1_fwd(x2, m8, ya2, bga, wn.detach().float().contiguous(), h, r1, r2, eps)
        P = torch.addmm(bcat, h, Wcat.t())                            # [M, 4D] q | k | v | g
        QK = torch.empty(M, 2 * D, device=dev, dtype=torch.bfloat16)
        E.qk_fwd(P, wq.detach().float().contiguous(), wk.detach().float().contiguous(), QK, rq, rk, eps)
        OG = torch.empty(M, D, device=dev, dtype=torch.bfloat16)
        O = torch.empty_like(OG) if train else OG
        lse = torch.empty(B, H, N, **f32) if train else r1
        if N % 64:   # an inference extent off the 64-row tile: the ragged forward (one more kernel; the 64-multiples keep theirs)
            ext_rg().attn_fwd_rg(QK, P, bias, OG, FWD_KS if ((N + 63) // 64) % 2 == 0 else 1)
        else:
            E.attn_fwd(QK, P, bias, O, OG, lse, train, FWD_KS if (N // 64) % 2 == 0 else 1)
        if csd is not None:
            csd.join()                       # Wo / Win / Wout cast on the side stream meanwhile
        y1 = torch.addmm(bo16, OG, Wo16.t())
        x1 = torch.empty_like(h, dtype=torch.bfloat16 if train else torch.float32); t = torch.empty_like(h)   # no autograd: x1 unrounded
        E.r3_fwd(y1, x2, m8, yb2, bgb, ys2, x1, t, r3, eps)
        U = torch.mm(t, Win16.t())                                    # [M, 2F]
        hs = torch.empty(M, F2 // 2, device=dev, dtype=torch.bfloat16)
        E.swiglu_fwd(U, hs)
        y2 = torch.mm(hs, Wout16.t())
        out = torch.empty_like(h)
        E.r4_fwd(y2, x1, ys2, m8, out)
        if train:
            ctx.save_for_backward(x2, bias, ya2, yb2, ys2, bga, bgb, m8, wn, wq, wk, Wcat, Wo16, Win16, Wout16, h, P, QK, O, OG, lse, y1, x1, t, U, hs, y2,
                                  r1, r2, r3, rq, rk)
            ctx.meta = (B, N, D, H, ya.shape, yb.shape, ys.shape, nq, [_key(v) for v in (ya, yb, ys)])
            ctx.params = (wn, wq, wk, Wqkv, bqkv, Wg, bg, Wo, bo, Win, Wout)   # gradients added into their .grad (_grad_into)
            ctx.dslot = dslot
        return out.view(B, N, D)

    @staticmethod
    def backward(ctx, dout):
        E = ext()
        (x2, bias, ya2, yb2, ys2, bga, bgb, m8, wn, wq, wk, Wcat, Wo16, Win16, Wout16, h, P, QK, O, OG, lse, y1, x1, t, U, hs, y2,
         r1, r2, r3, rq, rk) = ctx.saved_tensors
        B, N, D, H, ashape, bshape, sshape, nq, keys = ctx.meta
        M, dev = B * N, x2.device
        bfl = dict(device=dev, dtype=torch.bfloat16)
        f32 = dict(device=dev, dtype=torch.float32)
        do2 = dout.reshape(M, D).to(torch.bfloat16).contiguous()
        sd = _Side(dev)
        # the cond gradients go straight into CondMods' buffers when the inputs came from it
        gs = [_SLOTS.get(k) for k in keys]
        gs = [g if g is not None else torch.empty(s, **bfl) for g, s in zip(gs, (ashape, bshape, sshape))]
        dya, dyb, dys = gs
        dya2, dyb2, dys2 = (g.reshape(M, 2 * D) for g in gs)
        assert all(a.data_ptr() == b.data_ptr() for a, b in zip((dya2, dyb2, dys2), gs))
        dy2 = torch.empty(M, D, **bfl)
        E.r4_bwd(do2, y2, ys2, m8, dy2, dys2)
        pwn, pwq, pwk, pWqkv, pbqkv, pWg, pbg, pWo, pbo, pWin, pWout = ctx.params
        dWout = sd.run(_wgf, pWout, dy2, hs)
        dhs = torch.mm(dy2, Wout16)
        dU = torch.empty_like(U)
        E.swiglu_bwd(dhs, U, dU)
        dWin = sd.run(_wgf, pWin, dU, t)
        dt = torch.mm(dU, Win16)
        dy1 = torch.empty(M, D, **bfl); dx0p = torch.empty(M, D, **f32)
        bpart = torch.empty(M // 4, D, **f32)
        E.r3_bwd(dt, do2, x1, r3, yb2, bgb, ys2, y1, m8, dy1, dyb2, dys2, dx0p, bpart)
        dWo = sd.run(_wgf, pWo, dy1, OG)
        dog = torch.mm(dy1, Wo16)
        dO = torch.empty(M, D, **bfl); Dd = torch.empty(B, H, N, **f32)
        dP = torch.empty(M, 4 * D, **bfl)
        E.attn_prep(dog, O, P, dO, dP, Dd, N, H)
        NT = N // 64
        QS = BWD_QS if NT % 2 == 0 else 1     # the backward core splits the queries over QS CTAs per key tile
        dslot, ctx.dslot = ctx.dslot, None
        dbias = dslot[0].buffer()[dslot[1]] if dslot is not None else torch.empty_like(bias)
        dqp = torch.empty(NT, M, D, **f32)
        dkf = torch.empty(QS, M, D, **f32); dvf = torch.empty(QS, M, D, **f32)
        E.attn_bwd(QK, P, dO, bias, lse, Dd, dbias, dqp, dkf, dvf)
        if dslot is not None:
            dslot[0].written[dslot[1]] = True
            dbias = None
        qkpart = torch.empty(M // 4, 2 * D, **f32)
        E.qk_bwd(dqp, dkf, dvf, P, wq.detach().float().contiguous(), wk.detach().float().contiguous(), rq, rk, dP, qkpart)
        gq, gg = fresh(pWqkv), fresh(pWg)
        if gq is not None and gg is not None:     # zero .grad: both written by their GEMMs
            sd.run(lambda: (torch.mm(dP[:, :nq].t(), h, out_dtype=torch.float32, out=gq), torch.mm(dP[:, nq:].t(), h, out_dtype=torch.float32, out=gg), None)[-1])
            dWqkv = dWg = None
        else:
            dWcat = sd.run(_wg, dP, h)
            dWqkv, dWg = dWcat[:nq], dWcat[nq:]
        dh = torch.mm(dP, Wcat)
        dx = torch.empty(M, D, **bfl); npart = torch.empty(M // 4, D, **f32)
        E.r1_bwd(dh, x2, m8, ya2, bga, wn.detach().float().contiguous(), r1, r2, dx0p, dx, dya2, npart)
        # the small gradients: column sums, written into (or added to, in place) their outputs in one launch
        segs = [(dP[:, :nq], pbqkv), (dP[:, nq:], pbg), (bpart, pbo), (qkpart[:, :D], pwq), (qkpart[:, D:], pwk), (npart, pwn)]
        outs = [target(p) for _, p in segs]
        res = [o if o is not None else torch.empty(s.shape[1], **f32) for (s, _), o in zip(segs, outs)]
        E.colsum_multi_acc([s for s, _ in segs], res, [int(o is not None) for o in outs], _tickets(dev))
        dbqkv, dbg, dbo, dwq, dwk, dwn = (None if o is not None else r for o, r in zip(outs, res))
        # the weight matrices: one multi-tensor add into their .grad, on the side stream after their GEMMs (_grad_into)
        dWqkv, dWg, dWo, dWin, dWout = sd.call(accumulate, [pWqkv, pWg, pWo, pWin, pWout], [dWqkv, dWg, dWo, dWin, dWout])
        sd.join()
        return (dx.view(B, N, D), dbias, dya, dyb, dys, None, None, None, dwn, dwq, dwk,
                dWqkv, dbqkv, dWg, dbg, dWo, dbo, dWin, dWout, None, None)


def tok_block(x, bias, ya, yb, ys, bga, bgb, mask, wn, wq, wk, Wqkv, bqkv, Wg, bg, Wo, bo, Win, Wout, eps=1e-5):
    """See :class:`TokBlock`; x / ya / yb / ys bf16 (cast here if not), bias [B, H, N, N] bf16 or fp32 (training: the logits unrounded;
    its gradient comes back in the same dtype), mask [B, N] bool."""
    bf = torch.bfloat16
    train = torch.is_grad_enabled() and any(t.requires_grad for t in (x, bias, ya, yb, ys, wn, Wqkv, Wo, Win, Wout))
    return TokBlock.apply(x.to(bf), bias, ya.to(bf), yb.to(bf), ys.to(bf), bga, bgb, mask, wn, wq, wk, Wqkv, bqkv, Wg, bg, Wo, bo, Win, Wout,
                          float(eps), train)


# ------------------------------------------------------------------------------------------------ cond side of all blocks
class CondMods(torch.autograd.Function):
    """forward(cond [B, N, C], eps, L, train, *params), params per AdaLN k = 2 l + (0 attention, 1 transition) of block l:
    (norm_cond.weight, to_gamma.weight, to_gamma.bias, to_beta.weight, scale.weight, scale.bias) -> per block (ya, yb, ys) [B, N, 2D] bf16:
    y{a,b} = norm_cond(cond) [to_gamma; to_beta]^T + [b_gamma; 0] (one batched GEMM over the 2 L AdaLNs), ys = cond [Ws_1; Ws_2]^T + bs."""

    @staticmethod
    def forward(ctx, cond, eps, L, train, *params):
        E = ext()
        B, N, C = cond.shape
        M, K = B * N, 2 * L
        dev = cond.device
        P6 = [params[6 * k: 6 * k + 6] for k in range(K)]
        D = P6[0][1].shape[0]
        segs = []
        for p in P6:
            segs += [p[1], p[3]]                 # [to_gamma; to_beta] per AdaLN
        for p in P6:
            segs.append(p[4])                    # output scales, (l, k) order
        for p in P6:
            segs.append(p[5])
        flat = bf16_flat(segs, static=not train)
        Wab, Ws, bs = _split(flat, [(K, 2 * D, C), (K * D, C), (K * D,)])
        if train:
            wc = torch.stack([p[0].detach().float() for p in P6])             # [K, C]
        else:   # inference: a cached form of the norm weights, a replay re-runs no stack
            from foldjet_engine.kernels._capture import param_forms

            wc = param_forms(("rfd4_cond_wc", K), [p[0] for p in P6], lambda: torch.stack([p[0].detach().float() for p in P6]), capture_reads_eager=True)
        c16 = cond.reshape(M, C).to(torch.bfloat16).contiguous()
        chs = torch.empty(K, M, C, device=dev, dtype=torch.bfloat16)
        rs = torch.empty(M, device=dev, dtype=torch.float32)
        E.cond_fwd(c16, wc, chs, rs, eps)
        Yab = torch.bmm(chs, Wab.transpose(1, 2))                               # [K, M, 2D]; b_gamma is added by TokBlock
        Ys = torch.addmm(bs, c16, Ws.t())                                      # [M, K D] = [M, L, 2D]
        Ys3 = Ys.view(M, L, 2 * D)
        outs = []
        for l in range(L):
            outs += [Yab[2 * l].view(B, N, 2 * D), Yab[2 * l + 1].view(B, N, 2 * D), Ys3[:, l].view(B, N, 2 * D)]
        if train:
            gab = torch.empty_like(Yab); gsb = torch.empty_like(Ys)
            gs3 = gsb.view(M, L, 2 * D)
            slots = []
            for l in range(L):
                for o, g in ((outs[3 * l], gab[2 * l].view(B, N, 2 * D)), (outs[3 * l + 1], gab[2 * l + 1].view(B, N, 2 * D)),
                             (outs[3 * l + 2], gs3[:, l].view(B, N, 2 * D))):
                    k_ = _key(o)
                    _SLOTS[k_] = g
                    slots.append((k_, g))
            ctx.slots = slots
            ctx.gbuf = (gab, gsb)
            ctx.save_for_backward(c16, chs, rs, wc, Wab, Ws)
            ctx.meta = (B, N, C, D, L, cond.dtype)
            ctx.params = params
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        E = ext()
        c16, chs, rs, wc, Wab, Ws = ctx.saved_tensors
        B, N, C, D, L, cdt = ctx.meta
        M, K = B * N, 2 * L
        gab, gsb = ctx.gbuf
        for k_, _ in ctx.slots:
            _SLOTS.pop(k_, None)
        # every gradient should be the slot itself (written in place by TokBlock); anything else is copied in (None: zeros)
        for (k_, slot), g in zip(ctx.slots, grads):
            if g is None:
                slot.zero_()
            elif g.data_ptr() != slot.data_ptr():
                slot.copy_(g)
        ctx.slots = ctx.gbuf = None
        sd = _Side(gab.device)
        gs2 = gsb.view(M, K * D)
        P6 = [ctx.params[6 * k: 6 * k + 6] for k in range(K)]
        # the weight matrices [D, C]: grouped GEMMs straight into their .grad, on the side stream meanwhile
        gab_w = sd.call(_wg_group, [gab[k, :, h * D:(h + 1) * D] for k in range(K) for h in (0, 1)], [chs[k] for k in range(K) for _ in (0, 1)],
                        [P6[k][1 + 2 * h] for k in range(K) for h in (0, 1)])
        s_w = sd.call(_wg_group, [gs2[:, k * D:(k + 1) * D] for k in range(K)], [c16] * K, [P6[k][4] for k in range(K)])
        dchs = torch.bmm(gab, Wab, torch.float32)                             # [K, M, C]
        dcs = torch.mm(gs2, Ws, out_dtype=torch.float32)                      # [M, C]
        dev = gab.device
        ctx.params = None
        # biases: column sums into (or added to, in place) their outputs, one launch
        segs = [(gab[k, :, :D], P6[k][2]) for k in range(K)] + [(gs2[:, k * D:(k + 1) * D], P6[k][5]) for k in range(K)]
        tg = [target(p) for _, p in segs]
        res = [t if t is not None else torch.empty(D, device=dev, dtype=torch.float32) for t in tg]
        E.colsum_multi_acc([s for s, _ in segs], res, [int(t is not None) for t in tg], _tickets(dev))
        dbab = [None if t is not None else r for t, r in zip(tg[:K], res[:K])]
        dbs2 = [None if t is not None else r for t, r in zip(tg[K:], res[K:])]
        dcond = torch.empty(M, C, device=dev, dtype=cdt if cdt in (torch.float32, torch.bfloat16) else torch.float32)
        tw = [target(p[0]) for p in P6]
        rows = [t if t is not None else torch.empty(C, device=dev, dtype=torch.float32) for t in tw]
        E.cond_bwd_acc(dchs, c16, rs, wc, dcs, dcond, rows, [int(t is not None) for t in tw])
        dwc = [None if t is not None else r for t, r in zip(tw, rows)]
        big = [g for k in range(K) for g in (gab_w[2 * k], gab_w[2 * k + 1], s_w[k])]
        sd.join()
        out = [dcond.view(B, N, C).to(cdt), None, None, None]   # (no-op for an fp32 / bf16 cond)
        for k in range(K):
            out += [dwc[k], big[3 * k], dbab[k], big[3 * k + 1], big[3 * k + 2], dbs2[k]]
        return tuple(out)


def cond_mods(blocks_params, cond, eps):
    """blocks_params: per block ((norm_cond.weight, to_gamma.weight, to_gamma.bias, to_beta.weight, scale.weight, scale.bias) of the
    attention AdaLN, same of the transition AdaLN). Returns per block (ya, yb, ys)."""
    flat = [p for blk in blocks_params for k in blk for p in k]
    L = len(blocks_params)
    train = torch.is_grad_enabled() and (cond.requires_grad or any(p.requires_grad for p in flat))
    outs = CondMods.apply(cond, float(eps), L, train, *flat)
    return [tuple(outs[3 * l: 3 * l + 3]) for l in range(L)]
