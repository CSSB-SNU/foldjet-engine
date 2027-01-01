"""RFD4-Proteina frozen AE encoder on H100, eval only: ``ae.cu`` row kernels + mask-only mma.sync attention + cuBLAS GEMMs.

The encoder trunk is L x upstream ``MultiheadAttnAndTransition`` (token 768, 12 x 64, cond 128, sequential, both residuals, q / k norm,
no pair bias) built with norm type ``layer_norm``: torch.nn.LayerNorm everywhere (AdaLN norm without affine, norm_cond / node_norm / q, k
norms with weight and bias). :class:`AEEncoder` runs all L blocks from x [B, N, 768], cond [B, N, 128], mask [B, N]::

    once:  ch_k = LN_k(cond) (k = 2 l attention AdaLN, 2 l + 1 transition AdaLN of block l)                 cond_ln (one pass, 2 L outputs)
           (pg | b)_k = ch_k [to_gamma_k; to_beta_k]^T                                                       one batched GEMM
           (ps)_k = cond Ws_k^T + bs_k                                                                       one GEMM
    per block:
           x0 = m x;  a = m (LN(x0) sigmoid(pg1 + bg1) + b1);  h = LN(a) wn + bn                             R1
           P  = h [Wq; Wk; Wv; Wg]^T + [bq; bk; bv; bg]                                                      cuBLAS
           qn = LN(q) wq + bq,  kn = LN(k) wk + bk  (over the full 768)                                       R2
           og = sigmoid(g) softmax(qn kn^T / 8 - 1e4 [key masked]) v                                         attention (mma.sync)
           y1 = og Wo^T + bo                                                                                 cuBLAS
           x1 = m (y1 sigmoid(ps1) + x0) (fp32);  t = m (LN(x1) sigmoid(pg2 + bg2) + b2)                       R3
           U  = t Win^T;  hs = silu(U_z) U_u;  y2 = hs Wout^T                                                 cuBLAS + SwiGLU + cuBLAS
           out = bf16(m (y2 sigmoid(ps2) + x1))                                                              R4 (inside the next block's R1)

the upstream statements (``attn_n_transition.py``, ``pair_bias_attn.py``, ``adaptive_ln_scale.py``, ``seq_transition_af3.py``) for a 0/1
mask under bf16 autocast (LayerNorm outputs kept fp32 inside the row kernels as autocast does; bf16 at every GEMM input; the residual
stream rounded to bf16 once per block, at the block output, as the compiled upstream block does).
The AE is frozen: every weight is cast to bf16 once and kept (refreshed only if a parameter's version counter moves, never under CUDA-graph
capture, where the kept copies are read). No backward.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

_dir = Path(__file__).parent
_tok_dir = _dir.parent.parent / "rfd4_token" / "cuda"          # attn_core.cuh (mma.sync / ldmatrix / cp.async helpers)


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
    return load_extension(name=f"rfd4_ae_{arch}", sources=[str(_dir / "ae.cu")], verbose=False,
                extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "--expt-relaxed-constexpr",
                                                *extra, "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-lineinfo", f"-I{_tok_dir}"]),
                extra_cflags=["-std=c++17", "-O3", *extra])


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


def supported(x: torch.Tensor, cond: torch.Tensor, heads: int, dim_head: int) -> str | None:
    """None when :class:`AEEncoder` serves the call, else the reason."""
    if not (x.is_cuda and torch.cuda.get_device_capability(x.device) in ((9, 0), (8, 6))):
        return "H100 (sm_90) or Ampere (sm_86) only"
    if x.dim() != 3 or x.shape[-1] != 768:
        return "token width 768 only (row kernels)"
    if cond.dim() != 3 or cond.shape[-1] != 128 or cond.shape[:2] != x.shape[:2]:
        return "cond [B, N, 128] only"
    if heads * dim_head != 768 or dim_head != 64:
        return "head width 64"
    if x.shape[1] % 64 or x.shape[1] > 512:
        return "N a multiple of 64, <= 512"
    return None


#: block l's R4 (output scale + residual) runs inside block l + 1's R1 (one row pass, the block output written there)
FUSE_R4 = True
#: key groups per attention CTA (1, 2, 4: 128 threads each, merged in smem)
ATTN_KS = 1
#: the attention residual x1 kept in fp32 up to the block output (else bf16)
X1_FP32 = True
#: SwiGLU grid (0: one 8-vector per thread)
SWIGLU_GRID = 0
#: the cond GEMMs of blocks 1.. on a side stream, overlapped with block 0
COND_OVERLAP = False
_SIDE: dict = {}


def _side(dev):
    s = _SIDE.get(dev)
    if s is None:
        s = _SIDE[dev] = torch.cuda.Stream(device=dev)
    return s


def _bf(t):
    return t.detach().to(torch.bfloat16).contiguous()


def _f32(t):
    return t.detach().float().contiguous()


class AEEncoder:
    """``blocks``: per block a dict of the upstream fp32 parameters (see ``rfd4_ae._block_params`` in the adapter for the keys).
    ``__call__(x, cond, mask)`` runs every block; returns bf16 [B, N, 768]."""

    def __init__(self, blocks, eps=1e-5):
        self.blocks = blocks
        self.eps = float(eps)
        self.params = [p for b in blocks for p in b.values()]
        self._ver = None

    # ------------------------------------------------------------------------------------------------ frozen bf16 / fp32 copies
    def _versions(self):
        # version counters only grow: their sum moves on any in-place change (optimizer step, load_state_dict, copy_); a parameter
        # swapped for another tensor is not seen (rebuild the AEEncoder then). One cheap pass per call.
        return sum(p._version for p in self.params)

    def prepare(self):
        """(Re)build the kept copies when a parameter changed (or on first use); never under graph capture."""
        if self._ver is not None and (torch.cuda.is_current_stream_capturing() or self._ver == self._versions()):
            return
        assert not torch.cuda.is_current_stream_capturing(), "AEEncoder.prepare: call once before capturing a CUDA graph"
        with torch.no_grad():
            bl = self.blocks
            self.wc = torch.stack([_f32(b[k]) for b in bl for k in ("a_nc_w", "t_nc_w")])                    # [K, 128]
            self.bc = torch.stack([_f32(b[k]) for b in bl for k in ("a_nc_b", "t_nc_b")])
            self.Wab = torch.stack([_bf(torch.cat([b[p + "_g_w"], b[p + "_b_w"]])) for b in bl for p in ("a", "t")])   # [K, 2D, 128]
            self.Ws = _bf(torch.cat([b[p + "_s_w"] for b in bl for p in ("a", "t")]))                       # [K D, 128]
            self.bs = _bf(torch.cat([b[p + "_s_b"] for b in bl for p in ("a", "t")]))
            self.W = []
            for b in bl:
                self.W.append(dict(
                    Wcat=_bf(torch.cat([b["qkv_w"], b["g_w"]])), bcat=_bf(torch.cat([b["qkv_b"], b["g_b"]])),
                    Wo=_bf(b["o_w"]), bo=_bf(b["o_b"]), Win=_bf(b["in_w"]), Wout=_bf(b["out_w"]),
                    vec=torch.stack([_f32(b[k]) for k in ("a_g_b", "t_g_b", "nn_w", "nn_b", "q_w", "q_b", "k_w", "k_b")])))
            for W in self.W:
                W["v"] = list(W["vec"].unbind(0))           # bga, bgb, wn, bn, wq, bq, wk, bk (views made once)
                for k in ("Wcat", "Wo", "Win", "Wout"):
                    W[k + "T"] = W[k].t()
        self._ver = self._versions()

    @torch.no_grad()
    def __call__(self, x, cond, mask):
        with torch.autocast("cuda", enabled=False):      # every operand is bf16 already: skip the autocast dispatch (CPU time, eager)
            return self._run(x, cond, mask)

    def _run(self, x, cond, mask):
        self.prepare()
        E = ext()
        B, N, D = x.shape
        M, L = B * N, len(self.blocks)
        K, H = 2 * L, D // 64
        dev = x.device
        bfl = dict(device=dev, dtype=torch.bfloat16)
        m8 = mask.reshape(M)
        m8 = (m8 if m8.dtype == torch.bool else m8 != 0).contiguous().view(torch.uint8)
        c16 = cond.reshape(M, 128).to(torch.bfloat16).contiguous()
        chs = torch.empty(K, M, 128, **bfl)
        E.cond_ln(c16, self.wc, self.bc, chs, self.eps)
        # cond factors: ya_k = Yab[k] [M, 2D] (pg | b), ps_k = Ys[k] (row stride ldys); block 0's first, the rest on the side stream
        # (overlapped with block 0) when COND_OVERLAP
        if COND_OVERLAP and L > 1:
            ya0 = torch.bmm(chs[:2], self.Wab[:2].transpose(1, 2))
            ys0 = torch.addmm(self.bs[:2 * D], c16, self.Ws[:2 * D].t())
            main = torch.cuda.current_stream(dev)
            side = _side(dev)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                yar = torch.bmm(chs[2:], self.Wab[2:].transpose(1, 2))
                ysr = torch.addmm(self.bs[2 * D:], c16, self.Ws[2 * D:].t())
            for tt in (yar, ysr):
                tt.record_stream(main)      # side-stream allocations read on the main stream
            ya = lambda k: ya0[k] if k < 2 else yar[k - 2]
            ys = lambda k: ys0[:, k * D:] if k < 2 else ysr[:, (k - 2) * D:]
        else:
            side = None
            Yab = torch.bmm(chs, self.Wab.transpose(1, 2))                   # [K, M, 2D]
            Ys = torch.addmm(self.bs, c16, self.Ws.t())                      # [M, K D]
            ya = lambda k: Yab[k]
            ys = lambda k: Ys[:, k * D:]
        xc = x.reshape(M, D).to(torch.bfloat16).contiguous()
        x1dt = torch.float32 if X1_FP32 else torch.bfloat16
        h = torch.empty(M, D, **bfl)
        QK = torch.empty(M, 2 * D, **bfl)
        OG = torch.empty(M, D, **bfl)
        t = torch.empty(M, D, **bfl)
        hs = torch.empty(M, 4 * D, **bfl)
        y2 = x1 = None
        for l, W in enumerate(self.W):
            v = W["v"]
            if l == 1 and side is not None:
                torch.cuda.current_stream(dev).wait_stream(side)
            if y2 is None:
                E.r1(xc, m8, ya(2 * l), v[0], v[2], v[3], h, self.eps, None, None, None)
            else:                                                             # the previous block's R4 in front of this R1
                xn = torch.empty(M, D, **bfl)
                E.r1(x1, m8, ya(2 * l), v[0], v[2], v[3], h, self.eps, y2, ys(2 * l - 1), xn)
                xc = xn
            P = torch.addmm(W["bcat"], h, W["WcatT"])                      # [M, 4D] q | k | v | g
            E.qk(P, v[4], v[5], v[6], v[7], QK, self.eps)
            E.attn(QK, P, m8, OG, B, H, ATTN_KS)
            y1 = torch.addmm(W["bo"], OG, W["WoT"])
            x1 = torch.empty(M, D, device=dev, dtype=x1dt)
            E.r3(y1, xc, m8, ya(2 * l + 1), v[1], ys(2 * l), x1, t, self.eps)
            U = torch.mm(t, W["WinT"])                                     # [M, 2F] u | z
            E.swiglu(U, hs, SWIGLU_GRID)
            y2 = torch.mm(hs, W["WoutT"])
            if not FUSE_R4 or l == L - 1:
                out = torch.empty(M, D, **bfl)
                E.r4(y2, x1, ys(2 * l + 1), m8, out)
                xc, y2 = out, None
        return xc.view(B, N, D)
