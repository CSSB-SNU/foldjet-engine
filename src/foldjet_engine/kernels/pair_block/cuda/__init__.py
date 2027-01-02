"""CUDA kernels that fuse two updates of one PairformerBlock across their boundary (H100, sm_90a, bf16, d_pair 128).

- ``tail_front_sm90.cu``: the starting-node TriangleAttention TAIL (gate from LN(x), out-projection, residual) and the ending node's
  FRONT (LN, q | k | v, bias), one kernel (:func:`tail_front`).
- ``tail_transition_sm90.cu``: the ending node's TAIL and the pair TRANSITION that follows it, one kernel: the tail's output pair never
  reaches HBM (:func:`tail_transition`).
- ``trimul_tail_front_sm90_cf.cu`` (:func:`trimul_tail_front`), ``tail_front_sm90_cf.cu`` (:func:`tail_front_cf`), ``tail_transition_sm90_cf.cu``
  (:func:`tail_transition_cf`): colabfold-cuda's device code for the incoming triangle multiplication's tail + the starting node's front and for the
  two boundaries above. fp16 weights with the LayerNorm affines folded in (from the fp32 master parameters), fp32 accumulation: not the bits of the
  modules' own kernels, but a smaller error against fp64.

Launched on torch's current stream (CUDA-graph capturable); built ahead of time by the prebuild (:func:`prebuild`), never at import.  The
numerics of the first two are the engine's own module kernels' (``tri_tail_sm90<true>``, ``tri_front_sm90<3>``, the fragment-LayerNorm
``transition_fwd_fused``), statement for statement; the module routing is ``kernels/integrations/pair_block_h100_sm90.py``."""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

from foldjet_engine.kernels import _capture, _pdl
from foldjet_engine.kernels._compile import opaque

_dir = Path(__file__).parent
_TA_SRC = Path(__file__).resolve().parents[2] / "triangle_attention" / "cuda" / "h100_sources"
#: tail_transition_sm90's schedule: 1 = the gate GEMM as two n64 halves (sigmoid(g) o O of half 0 and Wo's first four k blocks under half 1)
#: (0.5-1.5 % faster from L 384, no faster below; same bits)
SPLIT_MIN_LENGTH = 384
#: tail_front_sm90's schedule: the next tile's x taken into registers mid-tile (its buffer then stages q / k / v); same bits either way
PREFETCH = True


def split(length: int) -> int:
    """``tail_transition``'s ``split`` argument for a pair of this length."""
    return int(length >= SPLIT_MIN_LENGTH)


def _load(name: str, source: str, *flags: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(
        name=name,
        sources=[str(_dir / source)],
        extra_cuda_cflags=[
            *host_flags(),
            "-std=c++17",
            "-O3",
            *gencodes("90a"),
            "--use_fast_math",
            "-DNDEBUG",
            f"-I{_TA_SRC}",
            *flags,
            "-Xptxas=-v",
        ],
        extra_cflags=["-std=c++17"],
        verbose=True,
    )


@functools.lru_cache(maxsize=None)
def ext():
    return _load("pair_block_tail_transition_sm90_v1", "tail_transition_sm90.cu")


@functools.lru_cache(maxsize=None)
def ext_tail_front():
    return _load("pair_block_tail_front_sm90_v1", "tail_front_sm90.cu")


@functools.lru_cache(maxsize=None)
def ext_tail_front_train():
    return _load("pair_block_tail_front_train_sm90_v2", "tail_front_train_sm90.cu")


@functools.lru_cache(maxsize=None)
def ext_tail_transition_train():
    return _load("pair_block_tail_transition_train_sm90_v3", "tail_transition_train_sm90.cu", f"-I{_pdl.INCLUDE}")


@functools.lru_cache(maxsize=None)
def ext_trimul_k3_transition_train():
    return _load("pair_block_trimul_k3_transition_train_sm90_v2", "trimul_k3_transition_train_sm90.cu")


def trimul_k3_transition_train(
    x,
    tri,
    wg,
    wo,
    gi,
    bi,
    go,
    bo,
    wa,
    wb,
    wst,
    tgw,
    tgb,
    eps_tm: float,
    eps_tr: float,
    k1_groups: int = 1,
    tr_groups: int = 1,
    norm_mode: int = 0,
):
    """MiniWorld training boundary fusion: Bidirectional TriMul K3 + Pair Transition forward in one BF16 kernel.
    Returns (out, y, xn_tm, ro_tm, xn_tr, rstd_tr, c1_tr) without reading y back from HBM.
    When norm_mode=4 (GroupRMSNorm G=4), ro_tm and rstd_tr have shape [M, 4] fp32."""
    extra = (int(k1_groups), int(tr_groups), int(norm_mode)) if (k1_groups != 1 or tr_groups != 1 or norm_mode != 0) else ()
    return ext_trimul_k3_transition_train().trimul_k3_transition_train(
        x,
        tri,
        wg,
        wo,
        gi,
        bi,
        go,
        bo,
        wa,
        wb,
        wst,
        tgw,
        tgb,
        float(eps_tm),
        float(eps_tr),
        *extra,
    )


def tail_front_train(
    x,
    o,
    g1,
    wo1,
    w4,
    wb16,
    lnw2,
    lnb2,
    mask,
    length: int,
    eps2: float,
    scale: float,
    flip: bool,
    h16: bool = False,
):
    """Training Boundary C fusion: starting-node TriAttn tail + ending-node TriAttn front in one BF16/H16 kernel.
    Returns (y, q2, k2, v2, g2, sbias2) without reading y back from HBM; when h16=True, q2/k2/v2/sbias2 are FP16."""
    return ext_tail_front_train().tail_front_train(
        x, o, g1, wo1, w4, wb16, lnw2, lnb2, mask, int(length), float(eps2), float(scale), bool(flip), bool(h16)
    )


def tail_transition_train(y1, o2, g2, wo2, wa, wb, wst, tgw, tgb, length: int, eps_tr: float):
    """Training Boundary D fusion: ending-node TriAttn tail + pair Transition forward in one BF16 kernel.
    Returns (out, z, xn_tr, rstd_tr, c1_tr) without reading z back from HBM."""
    return ext_tail_transition_train().tail_transition_train(
        y1, o2, g2, wo2, wa, wb, wst, tgw, tgb, int(length), float(eps_tr), PDL
    )


def _tail_transition_fake(x, o, wg, wo, lnw, lnb, wa, wb, wst, tgw, tgb, length, eps_tail, eps_tr, split):
    return torch.empty_like(x)


@opaque(fake=_tail_transition_fake, name="pair_block_tail_transition_sm90")
def tail_transition(
    x: torch.Tensor,
    o: torch.Tensor,
    wg: torch.Tensor,
    wo: torch.Tensor,
    lnw: torch.Tensor,
    lnb: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    wst: torch.Tensor,
    tgw: torch.Tensor,
    tgb: torch.Tensor,
    length: int,
    eps_tail: float,
    eps_tr: float,
    split: int = 0,
) -> torch.Tensor:
    """``x'`` = bf16(x + tail); ``out`` = bf16(x' + Transition(x')) for the pair ``x`` [B, L, L, 128] and the ending node's core output
    ``o`` [B L L, 128] (the transposed frame).  ``wg`` / ``wo`` [128, 128] bf16, ``wa`` / ``wb`` / ``wst`` [512, 128] bf16 (``wst`` = Ws^T),
    the four LayerNorm vectors fp32 [128]."""
    return ext().tail_transition(x, o, wg, wo, lnw, lnb, wa, wb, wst, tgw, tgb, int(length), float(eps_tail), float(eps_tr), int(split))


def tail_front(x, o, wg1, wo1, lnw1, lnb1, w4, wb16, lnw2, lnb2, mask, length: int, eps1: float, eps2: float, scale: float, flip: bool):
    """The starting node's tail and the ending node's front: ``(y, q, k, v, sbias)`` for the pair ``x`` [B, L, L, 128] and the starting node's
    core output ``o`` [B L L, 128].  ``y`` = bf16(x + tail) OVERWRITES ``o`` (the caller owns it); ``q`` / ``k`` / ``v`` fp16 [B L L, 128] in the ending
    node's frame; ``sbias`` fp16 [B, 4, L, L] = the bias of pair (i, j) at [i, j]: the core's plain orientation with ``flip`` (AlphaFold 3's
    ending node), else to be read transposed.  The key mask is applied.  Called inside an opaque op (it writes an argument)."""
    return ext_tail_front().tail_front(
        x, o, wg1, wo1, lnw1, lnb1, w4, wb16, lnw2, lnb2, mask, int(length), float(eps1), float(eps2), float(scale), bool(flip), PREFETCH
    )


# ------------------------------------------------------------------------------- the colabfold-cuda forms (fp16 weights, folded LayerNorms)
#: programmatic dependent launch of the cf-derived kernels (``kernels/_pdl.py``); same bits either way
PDL = _pdl.enabled()


@functools.lru_cache(maxsize=None)
def ext_trimul_tail_front():
    return _load("pair_block_trimul_tail_front_sm90_cf_v1", "trimul_tail_front_sm90_cf.cu", f"-I{_pdl.INCLUDE}")


@functools.lru_cache(maxsize=None)
def ext_tail_front_cf():
    return _load("pair_block_tail_front_sm90_cf_v1", "tail_front_sm90_cf.cu", f"-I{_pdl.INCLUDE}")


@functools.lru_cache(maxsize=None)
def ext_tail_transition_cf():
    return _load("pair_block_tail_transition_sm90_cf_v1", "tail_transition_sm90_cf.cu", f"-I{_pdl.INCLUDE}")


#: OPT-IN, default 0 (batch-5 measurement of colabfold-cuda's approximations): 1 = cf's fp16-accumulated Transition hidden products in
#: :func:`tail_transition_cf` (goutTrans3F16K at cf level 0, AF3_GT_HACC), 2 = also the gate, out-projection and Ws products in fp16 (cf level 1,
#: HACC_W2) with cf's non-finite flag (:func:`hacc_overflow_flag`; cf reruns without HACC when it is set, the engine does not), 3 = 2 with
#: cf's AB128 (Wa | Wb as one m64n128 fp16 chain: cf level 1's launch). 0 = the fp32 form.
HACC = int(os.environ.get("FOLDJET_ENGINE_CF_HACC", "0") or 0)
#: HACC 1 only where it is faster than the fp32 form (kernel and PairformerBlock, H100: from L 384; slower at L 128-320); 2 and 3 have no gate
HACC_MIN_LENGTH = int(os.environ.get("FOLDJET_ENGINE_CF_HACC_MIN_LENGTH", "384") or 384)
#: OPT-IN, default 0: cf's level-2 HACC arms of the other two boundaries, toutGin90K (B, :func:`trimul_tail_front`) and goutgGin90K (C,
#: :func:`tail_front_cf`): their gate, out-projection, q / k / v and bias products accumulated in fp16 (``*_cf_hacc.cu``)
HACC_TG = int(os.environ.get("FOLDJET_ENGINE_CF_HACC_TG", "0") or 0)
HACC_GG = int(os.environ.get("FOLDJET_ENGINE_CF_HACC_GG", "0") or 0)
_HACC_OVF: dict = {}


@functools.lru_cache(maxsize=None)
def ext_tail_transition_cf_hacc():
    return _load("pair_block_tail_transition_sm90_cf_hacc_v1", "tail_transition_sm90_cf_hacc.cu", f"-I{_pdl.INCLUDE}")


@functools.lru_cache(maxsize=None)
def ext_trimul_tail_front_cf_hacc():
    return _load("pair_block_trimul_tail_front_sm90_cf_hacc_v1", "trimul_tail_front_sm90_cf_hacc.cu", f"-I{_pdl.INCLUDE}")


@functools.lru_cache(maxsize=None)
def ext_tail_front_cf_hacc():
    return _load("pair_block_tail_front_sm90_cf_hacc_v1", "tail_front_sm90_cf_hacc.cu", f"-I{_pdl.INCLUDE}")


def hacc_overflow_flag(device) -> torch.Tensor:
    """The int32 [1] flag HACC 2 sets where its stored pair is not finite (zero it before a call to read one call's result)."""
    key = torch.device(device)
    if key.index is None:
        key = torch.device(key.type, torch.cuda.current_device())
    if key not in _HACC_OVF:
        _HACC_OVF[key] = torch.zeros(1, dtype=torch.int32, device=key)
    return _HACC_OVF[key]


def _fold(w: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``LN(x) W^T = n(x) (g o W)^T + b W^T``: the fp16 weight [n, k] and the fp32 bias [n] (cf ``foldLnK``)."""
    w = w.float()
    return (w * g.float()).half().contiguous(), (w * b.float()).sum(1)


def _fold_zero_sum(w: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The fp16 ``W'`` [n, k] with ``(n(x) + 1/4) W'^T = LN(x) W^T`` (``n(x)`` sums to zero): ``g W + (4 sum b W - sum g W) / 128`` (cf
    ``foldZeroSumRowsK``)."""
    a = w.float() * g.float()
    delta = (4.0 * (w.float() * b.float()).sum(1, keepdim=True) - a.sum(1, keepdim=True)) / w.shape[1]
    return (a + delta).half().contiguous()


@torch.no_grad()
def _front_folds(wq, wk, wv, wb, lnw, lnb) -> tuple[torch.Tensor, torch.Tensor]:
    """A node front's folded [Wq; Wk; Wv] [384, 128] and Wb [8, 128] (four heads, four zero rows)."""
    b8 = torch.cat([_fold_zero_sum(wb, lnw, lnb), wb.new_zeros((4, 128), dtype=torch.float16)])
    return torch.cat([_fold_zero_sum(w, lnw, lnb) for w in (wq, wk, wv)]), b8


def trimul_folds(tri: list[torch.Tensor], attn: list[torch.Tensor], also=()):
    """The folded weights of :func:`trimul_tail_front`, once per parameter version: ``tri`` = (to_out, ln_out weight / bias, to_gate, ln_pair
    weight / bias) of the triangle multiplication, ``attn`` = (ln weight / bias, wq, wk, wv, wb) of the starting node; ``also``: more parameters
    whose modification remakes the entry."""

    def build():
        with torch.no_grad():
            wo, gc, bc, wg, gi, bi = tri
            lnw, lnb, wq, wk, wv, wb = attn
            return (*_fold(wo, gc, bc), *_fold(wg, gi, bi), *_front_folds(wq, wk, wv, wb, lnw, lnb))

    return _capture.param_forms("pair_block_trimul_tail_front_cf", (*tri, *attn, *also), build, capture_reads_eager=True)


def tail_front_folds(tail: list[torch.Tensor], attn: list[torch.Tensor]):
    """The folded weights of :func:`tail_front_cf`: ``tail`` = (wo, wg, ln weight / bias) of the starting node, ``attn`` = (ln weight / bias, wq,
    wk, wv, wb) of the ending one."""

    def build():
        with torch.no_grad():
            wo, wg, g1, b1 = tail
            lnw, lnb, wq, wk, wv, wb = attn
            return (wo.half().contiguous(), _fold_zero_sum(wg, g1, b1), *_front_folds(wq, wk, wv, wb, lnw, lnb))

    return _capture.param_forms("pair_block_tail_front_cf", (*tail, *attn), build, capture_reads_eager=True)


def tail_transition_folds(tail: list[torch.Tensor], trans: list[torch.Tensor]):
    """The folded weights of :func:`tail_transition_cf`: ``tail`` = (wo, wg, ln weight / bias) of the ending node, ``trans`` = (ln weight / bias,
    wa, wb, ws) of the Transition. The third is the kernel's ring [24 x 128, 64]: per 64 hidden units Wa and Wb (each as the two halves of its
    128 input channels) and Ws^T."""

    def build():
        with torch.no_grad():
            wo, wg, g1, b1 = tail
            g2, b2, wa, wb, ws = trans
            ring = torch.empty(8, 3, 128, 64, dtype=torch.float16, device=ws.device)
            for h, w in enumerate((wa, wb)):
                ring[:, h] = _fold_zero_sum(w, g2, b2).view(8, 64, 2, 64).transpose(1, 2).reshape(8, 128, 64)
            ring[:, 2] = ws.half().view(128, 8, 64).transpose(0, 1)
            return wo.half().contiguous(), _fold_zero_sum(wg, g1, b1), ring.view(-1, 64)

    return _capture.param_forms("pair_block_tail_transition_cf", (*tail, *trans), build, capture_reads_eager=True)


def trimul_tail_front(x, tri, folds, mask, scale: float):
    """The triangle multiplication's tail and the starting node's front: ``(y, q, k, v, sbias)`` for the update's input ``x`` [B, L, L, 128] and the
    contraction ``tri`` [128, B L, L]; ``folds`` from :func:`trimul_folds`.  ``y`` is a new tensor; ``sbias`` [B, 4, L, L] with the key mask."""
    if HACC_TG:
        return ext_trimul_tail_front_cf_hacc().trimul_tail_front(x, tri, *folds, mask, float(scale), PDL)
    return ext_trimul_tail_front().trimul_tail_front(x, tri, *folds, mask, float(scale), PDL)


def tail_front_cf(x, o, folds, mask, length: int, scale: float, flip: bool):
    """:func:`tail_front` in cf's form (LayerNorm eps 1e-5): ``folds`` from :func:`tail_front_folds`; ``y`` overwrites ``o``."""
    if HACC_GG:
        return ext_tail_front_cf_hacc().tail_front(x, o, *folds, mask, int(length), float(scale), bool(flip), PDL)
    return ext_tail_front_cf().tail_front(x, o, *folds, mask, int(length), float(scale), bool(flip), PDL)


def _ring_ab(ring: torch.Tensor) -> torch.Tensor:
    """HACC 3 (cf's AB128, packF16RingFoldAbK): the ring with per 64 hidden units the slots [0.5 Wa | Wb] of input channels 0..63, the same of
    64..127, Ws^T -- from :func:`tail_transition_folds`' ring (fp16; the 0.5 is exact above fp16's subnormals)."""

    def build():
        with torch.no_grad():
            r = ring.view(8, 3, 2, 64, 64)  # (unit, Wa | Wb | -, k-half, n, k)
            ab = torch.empty(8, 3, 128, 64, dtype=ring.dtype, device=ring.device)
            for kh in range(2):
                ab[:, kh, :64] = r[:, 0, kh] * 0.5
                ab[:, kh, 64:] = r[:, 1, kh]
            ab[:, 2] = ring.view(8, 3, 128, 64)[:, 2]
            return ab.view(-1, 64)

    return _capture.param_forms("pair_block_tail_transition_cf_ab", (ring,), build, capture_reads_eager=True)


def tail_transition_cf(x, o, folds, length: int):
    """:func:`tail_transition` in cf's form (both LayerNorm eps 1e-5): ``folds`` from :func:`tail_transition_folds`; a new tensor."""
    if HACC and (HACC != 1 or length >= HACC_MIN_LENGTH):
        if HACC == 3:
            folds = (*folds[:2], _ring_ab(folds[2]))
        return ext_tail_transition_cf_hacc().tail_transition(x, o, *folds, int(length), int(HACC), hacc_overflow_flag(x.device), PDL)
    return ext_tail_transition_cf().tail_transition(x, o, *folds, int(length), PDL)


def prebuild(target, rows):
    """The builds of the ``pair_block`` family (kernels/_prebuild.py): the H100 extensions, once, when a requirements row of a module that
    launches them (``PairformerBlock``) needs the family."""
    if rows and target.arch == "sm90":
        yield ext
        yield ext_tail_front
        yield ext_trimul_tail_front
        yield ext_tail_front_cf
        yield ext_tail_transition_cf
        yield ext_tail_transition_cf_hacc
