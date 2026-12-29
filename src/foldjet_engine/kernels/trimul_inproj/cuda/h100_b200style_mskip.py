# SPDX-License-Identifier: Apache-2.0
# Carries modified fragments of tmn_kernels.cuh (Anthropic, uplifting-biomolecular-modeling) that it patches into the build source;
# see licenses/THIRD_PARTY_NOTICES.md.
"""Exact masked-row tile skipping for the one-direction hidden != pair Hopper TriMul (pair 384 / hidden 256: RFD4-Proteina's release).

Enabled only by an explicit caller flag (``TriangleMultiplication.skip_masked_rows = True``, set by the RFD4 adapter, whose engine TriMul
has no biases and LayerNorm biases frozen at zero). With a bool token mask m [B N] and ln_out bias bo == 0, a pair row (b, i) with
m[b, i] false has a = b = 0 (the token mask multiplies the gated projections), t = 0, LN_out(t) = bo = 0, P = 0, y = x exactly; in the
backward dx = dy there and the row adds nothing to any trained weight gradient. (Not exact when bo != 0, and the bo gradient itself is not
produced: bo must be frozen.)

The plan (one tiny kernel per forward / backward call, no host sync): for the token mask, the pair rows ordered unmasked first then masked
(both in index order), and the same for row PAIRS (a pair is masked when both rows are). Persistent tile kernels walk work items
k = blockIdx.x + it gridDim.x over this order -- tile(k) = list[k / tpg] tpg + k % tpg (tpg tiles per group) -- so each CTA's unmasked
items are a prefix of its sequence (its ring / barrier counters see only those) and the cheap masked items (zero / copy writes) come last,
spread over every CTA. Per-tile outputs do not depend on the order: results stay bitwise.

    plan int32 [2 + R + R / 2]: plan[0] = unmasked rows, plan[1] = unmasked row pairs, plan[2 : 2 + R] the row order,
                                plan[2 + R :] the row-pair order (R = B N)
"""

import contextlib
import functools
import hashlib
import re
from pathlib import Path

import torch

from . import _h100_runtime as T

#: The dt GEMM + LN_out backward (h100_b200style_dtl) also skips masked token tiles: it rebalances tiles over the CTAs, so dg_o / db_o
#: are the same nonzero terms in another fp32 order (every other output stays bitwise)
SKIP_DTL = True

_SOURCE = r"""
template <int G>
__device__ __forceinline__ void mskip_order(const unsigned char* __restrict__ tok, int R, int* __restrict__ cnt, int* __restrict__ list) {
  __shared__ int wsum[32];
  const int n = R / G, t = threadIdx.x, lane = t & 31, w = t >> 5;
  auto live = [&](int e) {
    bool u = false;
#pragma unroll
    for (int g = 0; g < G; ++g) u |= tok[e * G + g] != 0;
    return u;
  };
  int nu = 0;
  for (int c = 0; c < n; c += 1024) nu += __syncthreads_count(c + t < n && live(c + t));
  int bu = 0, bm = 0;
  for (int c = 0; c < n; c += 1024) {
    const int e = c + t;
    const bool valid = e < n, u = valid && live(e);
    const unsigned bal = __ballot_sync(0xffffffffu, u);
    if (lane == 0) wsum[w] = __popc(bal);
    __syncthreads();
    int pre = 0, tot = 0;
#pragma unroll 1
    for (int k = 0; k < 32; ++k) { const int v = wsum[k]; tot += v; if (k < w) pre += v; }
    const int ru = pre + __popc(bal & ((1u << lane) - 1u));
    if (valid) list[u ? bu + ru : nu + bm + (t - ru)] = e;
    bu += tot; bm += min(1024, n - c) - tot;
    __syncthreads();
  }
  if (t == 0) *cnt = nu;
}
extern "C" __global__ void __launch_bounds__(1024) mw_mskip_plan(const unsigned char* __restrict__ tok, int* __restrict__ plan, int R) {
  mskip_order<1>(tok, R, plan, plan + 2);
  mskip_order<2>(tok, R, plan + 1, plan + 2 + R);
}
"""


@T.device_cache
def _unit():
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo"]
    return T.load_unit(str(T.compile_text(_SOURCE, flags)), "b200style_mskip")


#: ``shared_plan`` on: one plan per scope (set False to make one per call, as before)
SHARE = True
_SHARED: list = []


@contextlib.contextmanager
def shared_plan(token_mask):
    """Within the block every ``plan`` of a mask at this address and shape is the one plan made at the first call: a trunk pass (no autograd)
    runs its TriMuls over one token mask, and the plan is a function of that mask only (7 pair updates x 2 TriMuls of an RFD4 pass: 14
    launches of the plan kernel, one needed). The caller guarantees the mask is not written to inside the block. A graph captured inside
    the block makes the plan in the graph, once per replay."""
    if not SHARE or torch.is_grad_enabled():
        yield
        return
    _SHARED.append([(token_mask.data_ptr(), tuple(token_mask.shape), token_mask.dtype), None])
    try:
        yield
    finally:
        _SHARED.pop()


def plan(token_mask):
    """The skip plan of a bool token mask [B N] (contiguous; B N even)."""
    r = token_mask.numel()
    assert token_mask.dtype == torch.bool and token_mask.is_contiguous() and r % 2 == 0
    shared = _SHARED[-1] if _SHARED else None
    key = (token_mask.data_ptr(), tuple(token_mask.shape), token_mask.dtype)
    if shared is not None and shared[0] == key and shared[1] is not None:
        return shared[1]
    out = torch.empty((2 + r + r // 2,), device=token_mask.device, dtype=torch.int32)
    _unit().kernel("mw_mskip_plan").launch((1, 1, 1), (1024, 1, 1), [token_mask, out, r])
    if shared is not None and shared[0] == key:
        shared[1] = out
    return out


def serves(x, mask, ds, direction, h):
    """The skip contract: one direction at a (pair, hidden) of ``h100_b200style.HIDDEN_NE_WIDTH`` or both at one of ``BIDIR_TUNED``, a contiguous bool token mask [B N], no
    dropout scale, N a multiple of 128."""
    from .h100_b200style import BIDIR_TUNED, HIDDEN_NE_WIDTH

    shape = (x.shape[-1], h)
    return ((direction in (1, 2) and shape in HIDDEN_NE_WIDTH or direction == 0 and shape in BIDIR_TUNED) and ds is None and mask.dtype == torch.bool
            and mask.is_contiguous() and mask.numel() == x.shape[0] * x.shape[1] and x.shape[1] % 128 == 0)


# ------------------------------------------------------------------------------------------------------------ K1 (tmn_kernels.cuh) patch
# TMN_K1_SKIP 1: the forward K1 (masked row-pair tile: zero planes, zero LN_in statistics, zero z1 when skip_z1 is set -- the pair-write K1);
# 2: the backward K1 (masked tile: zero dcat front columns [0, 4 C_H) and zero normalized input xn). K1Params gains the skip fields at its
# end (skip builds only). The producer and consumer loops see the CTA's unmasked items only (n_iter), mapped through the row-pair order.
#: Inserted directly after ``K1Params``'s ``stats_t``, which is where the host packs them:
#: ``h100_b200style_k1_uring.front`` emits ``[0, plan, None, None, None, 0]`` -- ``stats_t`` and then
#: these five, in this order -- so they must stay the fields that follow it, ahead of anything added
#: to the struct later (AlphaFold 2's ``bias_g`` / ``bias_p``, which that caller leaves unset).
_K1_FIELDS = """#if TMN_K1_SKIP
  const int* skip_plan;            // h100_b200style_mskip.plan
  __nv_bfloat16* skip_z1;          // nullable: the pair-write K1's z1 [M][C_Z]
  __nv_bfloat16* skip_dcat;        // backward: dcat [M][ldcat]
  __nv_bfloat16* skip_xn;          // backward: xn [M][C_Z]
  int skip_ldcat;
#endif
"""

_K1_HELPERS = r"""
#ifndef TMN_K1_SKIP
#define TMN_K1_SKIP 0
#endif
#if TMN_K1_SKIP
// work item k (CTA-strided over the row-pair order: unmasked groups first) -> tile; groups = BI 2 pair rows, tiles_j tiles each
TMN_DEVI int k1_skip_tile(const K1Params& p, int k) { return __ldg(p.skip_plan + 2 + k1_skip_rows(p) + k / p.tiles_j) * p.tiles_j + k % p.tiles_j; }
TMN_DEVI void stz128(void* q) { asm volatile("st.global.cs.v4.b32 [%0], {%1,%1,%1,%1};" :: "l"(q), "r"(0u) : "memory"); }
// a masked tile, warpgroup cw (tid128 = thread in the warpgroup): its pair row iw = i0 + cw, tokens jw .. jw + 63 (BI 2, BJ 64)
template <int CZ, int CH>
TMN_DEVI void k1_skip_fill(const K1Params& p, int tile, int cw, int tid128) {
  const int i0 = (tile / p.tiles_j) * 2, j0 = (tile % p.tiles_j) * 64;
  const int iw = i0 + cw;
  const size_t tok0 = (size_t)iw * p.N + j0;
#if TMN_K1_SKIP == 1
  const int NPI = p.rows > 0 ? p.rows : p.Np;
  const size_t plane = (size_t)NPI * (size_t)p.Np;
  for (int e = tid128; e < 2 * CH * 8; e += 128) stz128(p.ab + (size_t)(e >> 3) * plane + (size_t)iw * p.Np + j0 + 8 * (e & 7));
  if (p.stats != nullptr && tid128 < 64) reinterpret_cast<float2*>(p.stats)[tok0 + tid128] = make_float2(0.f, 0.f);
  if (p.skip_z1 != nullptr)
    for (int e = tid128; e < 64 * CZ / 8; e += 128) stz128(p.skip_z1 + tok0 * CZ + 8 * e);
#else
  for (int e = tid128; e < 64 * (4 * CH / 8); e += 128) {
    const int t = e / (4 * CH / 8), c = e % (4 * CH / 8);
    stz128(p.skip_dcat + (tok0 + t) * (size_t)p.skip_ldcat + 8 * c);
  }
  for (int e = tid128; e < 64 * CZ / 8; e += 128) stz128(p.skip_xn + tok0 * CZ + 8 * e);
#endif
}
#define K1_TILE(k) k1_skip_tile(p, (k))
#else
#define K1_TILE(k) (k)
#endif
"""

_N_ITER = re.compile(r"const int n_iter = ([^;]+);")
_LOOP_END = "#pragma unroll\n    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);\n#endif\n  }\n"
_FILL = (_LOOP_END
         + "#if TMN_K1_SKIP   // the masked items of this CTA: zero writes only\n"
         "  static_assert(BI == 2 && BJ == 64 && G::NCWG == 2, \"skip: one warpgroup per pair row of a 2 x 64 tile\");\n"
         "  for (int it = n_iter; it < n_all; ++it) k1_skip_fill<CZ, G::CH>(p, K1_TILE((int)blockIdx.x + it * (int)gridDim.x), cw, tid - 128 * wg);\n"
         "#endif\n")


def _n_iter_skip(m):
    return ("#if TMN_K1_SKIP   // n_iter: this CTA's unmasked items (a prefix of its sequence); n_all: all of them\n"
            "  const int n_all = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;\n"
            "  const int n_live = min(p.num_tiles, __ldg(p.skip_plan + 1) * p.tiles_j);\n"
            "  const int n_iter = max(0, (n_live - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x);\n"
            "#else\n  " + m.group(0) + "\n#endif")


def patch_k1(source):
    """Add TMN_K1_SKIP to a (patched) tmn_kernels.cuh text; default builds (TMN_K1_SKIP 0) compile the unchanged K1 code. Apply after
    every other patch of the K1 body (its anchors are the final text). Cluster multicast (TMN_K1_MC > 1) is not supported."""
    from .h100_b200style_balance import drop_af2_bias_fields

    source = drop_af2_bias_fields(source)  # (the skip build never instantiates BIAS; the host layout of these builds is the pre-AF2 one)
    stats = "  int stats_t;\n"
    assert source.count(stats) == 1
    source = source.replace(stats, stats + _K1_FIELDS, 1)
    anchor = "// Rows of the slow token axis and the first token of row i's sample"
    assert source.count(anchor) == 1
    source = source.replace(anchor, "TMN_DEVI int k1_skip_rows(const K1Params& p) { return p.rows > 0 ? p.rows : p.N; }\n"
                            + _K1_HELPERS + anchor, 1)
    start = source.index("TMN_DEVI void k1_body(")
    end = source.index("// ============================================================================================================ K3", start)
    body = source[start:end]
    assert len(_N_ITER.findall(body)) == 1, _N_ITER.findall(body)
    body = _N_ITER.sub(_n_iter_skip, body, count=1)
    pat = re.compile(r"const int tile = \(int\)blockIdx\.x \+ ([^;]+);")
    assert len(pat.findall(body)) >= 2, pat.findall(body)
    body = pat.sub(lambda m: f"const int tile = K1_TILE((int)blockIdx.x + {m.group(1)});", body)
    assert body.count(_LOOP_END) == 1, body.count(_LOOP_END)
    body = body.replace(_LOOP_END, _FILL, 1)
    return source[:start] + body + source[end:]


@functools.lru_cache(None)
def headers(base):
    """A header directory ``base`` (K1 headers: tmn_kernels.cuh + its includes) with ``patch_k1`` applied (the backward K1 chain)."""
    names = ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh")
    texts = {name: T.read_header(Path(base) / name) for name in names}
    texts["tmn_kernels.cuh"] = patch_k1(texts["tmn_kernels.cuh"])
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1_mskip_" + digest)
    for name, text in texts.items():
        T.publish_header(dest / name, text)
    return dest


def k3_fields(plan, n, x, y):
    """The k3pipe.cu skip fields (K3OV_SKIP builds): the plan, tiles per pair row, x / y."""
    return [plan, n // 128, x, y]
