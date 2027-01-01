"""Cross-Module Backward Fusion launcher & verification harness: Transition LN_bwd + TriMul B1 (sm_90a).

Fuses `ln_bwd_only_k<true>` (Transition LayerNorm backward + residual) directly into
`b1_split_bidir` (Bidirectional TriMul B1 backward), eliminating the 151 MB HBM round-trip
of `dy_tm`, the `ln_bwd_only_k` kernel launch, and the separate `dgamma_tr`/`dbeta_tr` reduction.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b1_v2 as B1V2

_DIR = Path(__file__).resolve().parent
_COUNTS_CACHE: dict[tuple[int, int], torch.Tensor] = {}

SMEM_FUSED = 227968
PART_W = 49152
PART_LN = 768
PART_ALL = PART_W + PART_LN


def _persistent_counts(device) -> torch.Tensor:
    dev = device.index if device.index is not None else torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev, stream)
    buf = _COUNTS_CACHE.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(2, device=device, dtype=torch.int32)
        buf = torch.zeros(2, device=device, dtype=torch.int32)
        _COUNTS_CACHE[key] = buf
    return buf


@T.device_cache
def build(
    count=132,
    length=384,
    batched=False,
    master=False,
    dtri_store_c=64,
    emit_dxngate=False,
    defines=(),
):
    inc = T._upstream() / "csrc"
    src = _DIR / "transition_ln_b1_bwd_sm90.cu"
    defs = dict(
        B1B_UCOUNT=int(count),
        B1B_L=int(length),
        B1B_BATCHED=int(batched),
        MASTER_FP32=int(master),
        B1B_DTRI_STORE_C=int(dtri_store_c),
        B1B_AFFINE_UNROLL=4 if int(length) <= 384 else 8,
        B1B_GATE_DEMOTE_X=1,
        B1B_EMIT_DXNGATE=int(emit_dxngate),
    )
    defs.update(dict(defines))
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        "-Xptxas=-v",
        "-I" + str(inc),
        "-I" + str(T.ANTHROPIC_V5),
        "-I" + str(T.SOURCES / "common"),
        "-I" + str(T.SOURCES / "common_b7"),
        "-I" + str(T.SOURCES / "b1"),
    ] + ["-D%s=%s" % kv for kv in defs.items()]
    out = T.compile(src, flags)
    log = out.with_suffix(".ptxas.log").read_text()
    if "C7507" in log:
        raise RuntimeError("Rejected: requested register redistribution was ignored by ptxas")
    u = T.load_unit(str(out), "transition_ln_b1_bwd_sm90")
    k = u.kernel("transition_ln_b1_bwd_sm90")
    k.set_max_dynamic_smem(SMEM_FUSED)
    red = u.kernel("transition_ln_b1_reduce")
    return k, red, SMEM_FUSED, out


class Plan(T.CooperativePlan):
    """Fused Transition LN_bwd + TriMul B1 backward plan.

    Outputs tuple (9 tensors):
        emit_dxngate=False: (dy_tm, dgamma_tr, dbeta_tr, dg, dwg, dt, dgo, dbo, dwp)
        emit_dxngate=True:  (dy_tm, dgamma_tr, dbeta_tr, dxn_buf_b7, dwg, dt, dgo, dbo, dwp)
    """

    def __init__(
        self,
        d,
        dxn_buf,
        y,
        dy_in,
        rstd_tr,
        c1_tr,
        gamma_tr,
        xhat,
        rstd,
        count=132,
        part=2,
        defines=None,
        emit_dxngate=False,
        dxn_buf_b7=None,
    ):
        if (
            d["n"] % 64
            or d["n"] < 64
            or d["x"].dtype != torch.bfloat16
            or d["x"].numel() % (d["n"] ** 2 * 128)
        ):
            raise ValueError("transition_ln_b1_bwd_sm90 requires BF16 D128 and L a multiple of 64")
        if not 1 <= count <= 132:
            raise ValueError("transition_ln_b1_bwd_sm90 requires 1..132 CTAs")
        defs = dict(defines or {})
        master = bool(defs.pop("MASTER_FP32", d.get("master_weights", False)))
        dtri_store_c = int(defs.pop("B1B_DTRI_STORE_C", 128))
        emit_dxngate = bool(defs.pop("B1B_EMIT_DXNGATE", emit_dxngate))
        if dtri_store_c not in (16, 32, 64, 128, 256):
            raise ValueError("invalid B1B_DTRI_STORE_C")
        allowed_defs = {k: v for k, v in defs.items() if k.startswith(("B1B_", "TRB1_"))}
        self.count = count
        self.part = part
        self.d = d
        self.threads = 256
        self.dtri_store_c = dtri_store_c
        self.emit_dxngate = emit_dxngate
        batched = d["x"].numel() > d["n"] ** 2 * 128
        self.k, self.reduce, self.smem, self.cubin_path = build(
            count=count,
            length=d["n"],
            batched=batched,
            master=master,
            dtri_store_c=dtri_store_c,
            emit_dxngate=emit_dxngate,
            defines=tuple(sorted(allowed_defs.items())),
        )
        x = d["x"]
        m = x.numel() // 128
        bf = lambda shape: torch.empty(shape, device=x.device, dtype=x.dtype)
        dw_dtype = torch.float32 if master else x.dtype
        if emit_dxngate:
            self.dg_scratch = bf((m, 128))
            slot3 = dxn_buf_b7 if dxn_buf_b7 is not None else bf((m, 128))
        else:
            self.dg_scratch = None
            slot3 = bf((m, 128))
        self.outputs = (
            bf((m, 128)),                                                 # dy_tm
            torch.empty(128, device=x.device, dtype=torch.float32),       # dgamma_tr
            torch.empty(128, device=x.device, dtype=torch.float32),       # dbeta_tr
            slot3,                                                        # dg or dxn_buf_b7
            torch.empty((128, 128), device=x.device, dtype=dw_dtype),     # dwg
            bf((256, m // d["n"], d["n"])),                               # dt
            torch.empty(256, device=x.device, dtype=torch.float32),       # dgo
            torch.empty(256, device=x.device, dtype=torch.float32),       # dbo
            torch.empty((128, 256), device=x.device, dtype=dw_dtype),     # dwp
        )
        self.partw = torch.empty((count, PART_W), device=x.device, dtype=torch.float32)
        self.partln = torch.empty((count, PART_LN), device=x.device, dtype=torch.float32)
        self.counts = _persistent_counts(x.device)
        self.bind(dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, xhat, rstd)

    def bind(self, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, xhat, rstd):
        self.xhat, self.rstd = xhat, rstd
        d = self.d
        n = d["n"]
        m = d["x"].numel() // 128
        L = T._launch_module()

        self.wpt = d["wp"].t().contiguous()
        self.wgt = d["wt"][4]
        tm = lambda t, box, dims, strides: L.tensor_map(
            t, box, dims=dims, strides_bytes=strides, swizzle="128B", l2="128B"
        )
        row = lambda t: tm(t, [64, 64], [128, m], [256])
        dy_tm, dgamma_tr, dbeta_tr, slot3, dwg, dt, dgo, dbo, dwp = self.outputs
        dg_tensor = self.dg_scratch if self.emit_dxngate else slot3
        maps = [
            row(d["x"]),
            tm(xhat, [64, 256], [m, 256], [m * 2]),
            L.tensor_map(rstd, [64, 1], dims=[m, 2], strides_bytes=[m * 4], swizzle="none", l2="128B"),
            tm(self.wpt, [64, 64], [128, 256], [256]),
            tm(self.wgt, [64, 64], [128, 128], [256]),
            tm(dt, [64, self.dtri_store_c], [m, 256], [m * 2]),
            row(dg_tensor),
            row(dy_tm),
        ]
        if self.emit_dxngate:
            maps.append(row(slot3))
        struct_key = "transition_ln_b1_bwd_sm90_dxng:1" if self.emit_dxngate else "transition_ln_b1_bwd_sm90:4"
        self.p = L.Struct.fixed(
            struct_key,
            [
                *maps,
                d["ds"],
                d["go"],
                d["bo"],
                rstd,
                dxn_buf,
                y,
                dy_in,
                rstd_tr,
                c1_tr,
                gamma_tr,
                dwg,
                dwp,
                dgo,
                dbo,
                dgamma_tr,
                dbeta_tr,
                self.partw,
                self.partln,
                self.counts,
                m,
                n,
                m // 64,
            ],
        )
        self.inputs = (dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, self.wpt, self.wgt, xhat, rstd)


def run(
    d,
    dxn_buf,
    y,
    dy_in,
    rstd_tr,
    c1_tr,
    gamma_tr,
    xhat,
    rstd,
    count=132,
    part=2,
    defines=None,
    emit_dxngate=False,
    dxn_buf_b7=None,
):
    return Plan(
        d,
        dxn_buf,
        y,
        dy_in,
        rstd_tr,
        c1_tr,
        gamma_tr,
        xhat,
        rstd,
        count=count,
        part=part,
        defines=defines,
        emit_dxngate=emit_dxngate,
        dxn_buf_b7=dxn_buf_b7,
    )()


# ======================================================================================
# Standalone Baseline `ln_bwd_only_k<true>` (exact mirror of transition_bwd_unified_sm90a.cu)
# for same-node interleaved A/B benchmarking and bit-parity verification.
# ======================================================================================
_LN_BWD_ONLY_SRC = r"""
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int k = 16; k; k >>= 1) x += __shfl_xor_sync(0xffffffffu, x, k);
    return x;
}
__device__ __forceinline__ float bf16lo(uint32_t v) { return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v)); }
__device__ __forceinline__ float bf16hi(uint32_t v) { return __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&v) + 1)); }
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" __global__ void __launch_bounds__(128, 8)
ln_bwd_only_bf16_k(const __nv_bfloat16* __restrict__ dxn_buf,
                   const __nv_bfloat16* __restrict__ x,
                   const __nv_bfloat16* __restrict__ dy,
                   const float* __restrict__ rstd,
                   const float* __restrict__ c1,
                   const float* __restrict__ gamma,
                   __nv_bfloat16* __restrict__ dx,
                   float* __restrict__ dgbw,
                   int M) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gw = blockIdx.x * 4 + warp;
    const int nw = gridDim.x * 4;
    const int c = 4 * lane;

    const float4 gm = __ldg(reinterpret_cast<const float4*>(gamma + c));
    const float g0 = gm.x, g1 = gm.y, g2 = gm.z, g3 = gm.w;

    float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
    float db0 = 0.f, db1 = 0.f, db2 = 0.f, db3 = 0.f;

    for (int row = gw; row < M; row += nw) {
        const size_t ro = (size_t)row * 128 + c;
        const float R = __ldg(rstd + row);
        const float off1 = __ldg(c1 + row);
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + ro));
        const uint2 dyv = __ldg(reinterpret_cast<const uint2*>(dy + ro));
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(dxn_buf + ro));
        const uint32_t dn0 = v.x, dn1 = v.y;

        const float n0 = bf16lo(dn0), n1 = bf16hi(dn0), n2 = bf16lo(dn1), n3 = bf16hi(dn1);
        const float xh0 = fmaf(bf16lo(xv.x), R, -off1);
        const float xh1 = fmaf(bf16hi(xv.x), R, -off1);
        const float xh2 = fmaf(bf16lo(xv.y), R, -off1);
        const float xh3 = fmaf(bf16hi(xv.y), R, -off1);
        const float w0 = g0 * n0, w1 = g1 * n1, w2 = g2 * n2, w3 = g3 * n3;
        float ca = (xh0 * w0 + xh1 * w1) + (xh2 * w2 + xh3 * w3);
        float cbt = (w0 + w1) + (w2 + w3);
        dg0 += n0 * xh0; dg1 += n1 * xh1; dg2 += n2 * xh2; dg3 += n3 * xh3;
        db0 += n0; db1 += n1; db2 += n2; db3 += n3;
        ca = warp_sum(ca) * (1.f / 128.f);
        cbt = warp_sum(cbt) * (1.f / 128.f);
        const uint32_t o0 = pack_bf16((w0 - (xh0 * ca + cbt)) * R, (w1 - (xh1 * ca + cbt)) * R);
        const uint32_t o1 = pack_bf16((w2 - (xh2 * ca + cbt)) * R, (w3 - (xh3 * ca + cbt)) * R);
        uint2 o;
        o.x = pack_bf16(bf16lo(o0) + bf16lo(dyv.x), bf16hi(o0) + bf16hi(dyv.x));
        o.y = pack_bf16(bf16lo(o1) + bf16lo(dyv.y), bf16hi(o1) + bf16hi(dyv.y));
        *reinterpret_cast<uint2*>(dx + ro) = o;
    }

    __shared__ float sg[4][128];
    __shared__ float sb[4][128];
    sg[warp][c + 0] = dg0; sg[warp][c + 1] = dg1; sg[warp][c + 2] = dg2; sg[warp][c + 3] = dg3;
    sb[warp][c + 0] = db0; sb[warp][c + 1] = db1; sb[warp][c + 2] = db2; sb[warp][c + 3] = db3;
    __syncthreads();
    if (warp == 0) {
        float* out_row = dgbw + (size_t)blockIdx.x * 256 + c;
        *reinterpret_cast<float4*>(out_row) = make_float4(
            (sg[0][c + 0] + sg[1][c + 0]) + (sg[2][c + 0] + sg[3][c + 0]),
            (sg[0][c + 1] + sg[1][c + 1]) + (sg[2][c + 1] + sg[3][c + 1]),
            (sg[0][c + 2] + sg[1][c + 2]) + (sg[2][c + 2] + sg[3][c + 2]),
            (sg[0][c + 3] + sg[1][c + 3]) + (sg[2][c + 3] + sg[3][c + 3]));
        *reinterpret_cast<float4*>(out_row + 128) = make_float4(
            (sb[0][c + 0] + sb[1][c + 0]) + (sb[2][c + 0] + sb[3][c + 0]),
            (sb[0][c + 1] + sb[1][c + 1]) + (sb[2][c + 1] + sb[3][c + 1]),
            (sb[0][c + 2] + sb[1][c + 2]) + (sb[2][c + 2] + sb[3][c + 2]),
            (sb[0][c + 3] + sb[1][c + 3]) + (sb[2][c + 3] + sb[3][c + 3]));
    }
}

extern "C" __global__ void ln_bwd_reduce_k(const float* __restrict__ dgbw,
                                           int affine_rows,
                                           float* __restrict__ dgam,
                                           float* __restrict__ dbeta) {
    const int tid = threadIdx.x;
    const int c = blockIdx.x * 32 + (tid & 31);
    const int part = tid >> 5;
    float g = 0.f, b = 0.f;
    for (int r = part; r < affine_rows; r += 8) {
        g += dgbw[(size_t)r * 256 + c];
        b += dgbw[(size_t)r * 256 + 128 + c];
    }
    __shared__ float scratch[512];
    scratch[tid] = g;
    scratch[256 + tid] = b;
    __syncthreads();
    if (tid < 32) {
        float gs = 0.f, bs = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            gs += scratch[p * 32 + tid];
            bs += scratch[256 + p * 32 + tid];
        }
        dgam[c] = gs;
        dbeta[c] = bs;
    }
}
"""


@T.device_cache
def _build_ln_bwd_baseline():
    from foldjet_engine.kernels._nvcc import engine_jit_root

    tmp = engine_jit_root() / "ln_bwd_only_baseline_sm90.cu"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    if not tmp.exists() or tmp.read_text() != _LN_BWD_ONLY_SRC:
        tmp.write_text(_LN_BWD_ONLY_SRC)
    flags = ["-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo"]
    out = T.compile(tmp, flags)
    u = T.load_unit(str(out), "ln_bwd_only_baseline_sm90")
    return u.kernel("ln_bwd_only_bf16_k"), u.kernel("ln_bwd_reduce_k")


def _make_inputs(B: int, L: int, seed: int = 0, master: bool = False, device="cuda"):
    torch.manual_seed(seed)
    M = B * L * L
    x = torch.randn(B, L, L, 128, device=device, dtype=torch.bfloat16)
    tri = torch.randn(256, B * L, L, device=device, dtype=torch.bfloat16)
    # Stats [2, M] fp32: row 0 = rstd, row 1 = mu
    tri_f = tri.float().permute(1, 2, 0).reshape(M, 256)
    mu = tri_f.mean(dim=-1)
    rstd_val = torch.rsqrt(tri_f.var(dim=-1, unbiased=False) + 1e-5)
    stats = torch.stack([rstd_val, mu], dim=0).contiguous()  # [2, M]

    go = (1.0 + 0.1 * torch.randn(256, device=device, dtype=torch.float32)).contiguous()
    bo = (0.1 * torch.randn(256, device=device, dtype=torch.float32)).contiguous()
    wp = (torch.randn(128, 256, device=device, dtype=torch.bfloat16) * (256 ** -0.5)).contiguous()
    wg = (torch.randn(128, 128, device=device, dtype=torch.bfloat16) * (128 ** -0.5)).contiguous()
    wgt = wg.t().contiguous()
    ds = (torch.rand(B, L, 128, device=device) > 0.1).to(torch.bfloat16).contiguous()
    if B == 1:
        ds = ds.squeeze(0)

    # Transition LN inputs
    y = torch.randn(M, 128, device=device, dtype=torch.bfloat16)
    y_f = y.float()
    y_mu = y_f.mean(dim=-1)
    rstd_tr = torch.rsqrt(y_f.var(dim=-1, unbiased=False) + 1e-5).contiguous()
    c1_tr = (y_mu * rstd_tr).contiguous()
    gamma_tr = (1.0 + 0.1 * torch.randn(128, device=device, dtype=torch.float32)).contiguous()
    dxn_buf = torch.randn(M, 128, device=device, dtype=torch.bfloat16)
    dy_in = torch.randn(M, 128, device=device, dtype=torch.bfloat16)

    d = {
        "n": L,
        "x": x,
        "wp": wp,
        "wt": (None, None, None, None, wgt),
        "ds": ds,
        "go": go,
        "bo": bo,
        "master_weights": master,
    }
    return d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats


def _fp64_oracle(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats):
    """Exact FP64 oracle for Transition LN_bwd + residual followed by TriMul B1 backward."""
    L = d["n"]
    M = d["x"].numel() // 128
    B = M // (L * L)

    # 1. Transition LN backward + residual in FP64
    y64 = y.double()
    rstd_tr64 = rstd_tr.double().unsqueeze(-1)
    c1_tr64 = c1_tr.double().unsqueeze(-1)
    g_tr64 = gamma_tr.double().unsqueeze(0)
    dxn64 = dxn_buf.double()
    dy_in64 = dy_in.double()

    xh = y64 * rstd_tr64 - c1_tr64
    w = dxn64 * g_tr64
    ca = (xh * w).mean(dim=-1, keepdim=True)
    cbt = w.mean(dim=-1, keepdim=True)
    dx_ln = (w - (xh * ca + cbt)) * rstd_tr64
    dy_tm = dx_ln + dy_in64
    dgamma_tr = (dxn64 * xh).sum(dim=0)
    dbeta_tr = dxn64.sum(dim=0)

    # 2. TriMul B1 backward in FP64
    x64 = d["x"].reshape(M, 128).double()
    wg64 = d["wt"][4].double()  # [128, 128] = Wg^T -> proj is x @ Wg^T
    wp64 = d["wp"].double()     # [128, 256]
    go64 = d["go"].double()
    bo64 = d["bo"].double()
    tri64 = tri.double().permute(1, 2, 0).reshape(M, 256)
    rstd64 = stats[0].double().unsqueeze(-1)
    mu64 = stats[1].double().unsqueeze(-1)

    ds64 = d["ds"].double()
    if B == 1:
        ds64 = ds64.unsqueeze(0).expand(L, L, 128).reshape(M, 128)
    else:
        ds64 = ds64.unsqueeze(1).expand(B, L, L, 128).reshape(M, 128)

    # Gate & norm forward
    gate = torch.sigmoid(x64 @ wg64)
    xhat_o = (tri64 - mu64) * rstd64
    norm = xhat_o * go64 + bo64
    proj = norm @ wp64.t()

    # Epilogue
    dy_ds = dy_tm * ds64
    dp = dy_ds * gate
    dg = dy_ds * proj * gate * (1.0 - gate)

    dwg = x64.t() @ dg
    dwp = dp.t() @ norm
    dn = dp @ wp64

    dgo = (dn * xhat_o).sum(dim=0)
    dbo = dn.sum(dim=0)

    h = dn * go64
    c1 = (h * xhat_o).mean(dim=-1, keepdim=True)
    c2 = h.mean(dim=-1, keepdim=True)
    dt = ((h - c2) - xhat_o * c1) * rstd64
    dt = dt.reshape(B * L, L, 256).permute(2, 0, 1).contiguous()

    return dy_tm, dgamma_tr, dbeta_tr, dg, dwg, dt, dgo, dbo, dwp


def _run_baseline(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats):
    ln_k, red_k = _build_ln_bwd_baseline()
    M = y.shape[0]
    sms = torch.cuda.get_device_properties(y.device).multi_processor_count
    ln_grid = sms * 8
    dy_tm = torch.empty_like(y)
    dgbw = torch.empty((ln_grid, 256), device=y.device, dtype=torch.float32)
    dgamma_tr = torch.empty(128, device=y.device, dtype=torch.float32)
    dbeta_tr = torch.empty(128, device=y.device, dtype=torch.float32)

    ln_k.launch((ln_grid, 1, 1), (128, 1, 1), [dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, dy_tm, dgbw, M])
    red_k.launch((4, 1, 1), (256, 1, 1), [dgbw, ln_grid, dgamma_tr, dbeta_tr])

    b1 = B1V2.Plan(d, dy_tm, tri, stats)
    dg, dwg, dt, dgo, dbo, dwp = b1()
    return dy_tm, dgamma_tr, dbeta_tr, dg, dwg, dt, dgo, dbo, dwp


def cmd_ptxas():
    print("=== ptxas -v audit: transition_ln_b1_bwd_sm90.cu ===")
    for L in (384, 768):
        for master in (False, True):
            _, _, smem, cubin = build(count=132, length=L, batched=False, master=master, dtri_store_c=64)
            log = cubin.with_suffix(".ptxas.log").read_text()
            print(f"--- L={L} master={master} smem={smem} ---")
            for line in log.splitlines():
                if any(k in line for k in ("Compiling entry", "registers", "smem", "spill", "stack", "gmem")):
                    print(" ", line.strip())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double(), b.double()
    denom = bf.norm().item()
    return (af - bf).norm().item() / max(denom, 1e-12)


def cmd_accuracy(cases=((1, 384), (1, 768), (2, 128))):
    names = ("dy_tm", "dgamma_tr", "dbeta_tr", "dg", "dwg", "dt", "dgo", "dbo", "dwp")
    for B, L in cases:
        for master in (False, True):
            d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats = _make_inputs(B, L, seed=42, master=master)
            fused = run(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats)
            base = _run_baseline(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats)
            ref64 = _fp64_oracle(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats)
            torch.cuda.synchronize()
            print(f"\n[ACCURACY B={B} L={L} fp32_dw={master}]")
            print(f"  {'tensor':10s} | {'fused vs base (max)':20s} | {'fused vs base (relL2)':22s} | {'fused vs fp64 (relL2)':22s} | {'base vs fp64 (relL2)':20s}")
            for name, fo, bo, ro in zip(names, fused, base, ref64):
                max_fb = (fo.double() - bo.double()).abs().max().item()
                rel_fb = _rel_l2(fo, bo)
                rel_f64 = _rel_l2(fo, ro)
                rel_b64 = _rel_l2(bo, ro)
                print(f"  {name:10s} | {max_fb:20.3e} | {rel_fb:22.3e} | {rel_f64:22.3e} | {rel_b64:20.3e}")
                assert rel_fb < 5e-3, f"Parity failure on {name}: rel_fb={rel_fb}"
                assert rel_f64 <= max(rel_b64 * 1.15 + 1e-4, 2e-2), f"FP64 oracle regression on {name}: {rel_f64} vs {rel_b64}"
    print("\nALL ACCURACY & PARITY GATES PASSED!")


def cmd_unit():
    """Minimal deterministic unit test for compute-sanitizer (memcheck/synccheck/initcheck)."""
    for B, L in ((1, 384), (2, 128)):
        for master in (False, True):
            d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats = _make_inputs(B, L, seed=7, master=master)
            out = run(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats)
            torch.cuda.synchronize()
            for t in out:
                assert torch.isfinite(t).all(), "Non-finite output!"
    print("UNIT SANITIZER RUN PASSED!")


def cmd_bench(lengths=(384, 768), warmup=10, iters=40, include_ln_reduce=False):
    """Same-node interleaved A/B CUDA-Graph Cold-L2 benchmark."""
    l2_flush = torch.empty(256 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)

    def flush_l2():
        l2_flush.zero_()

    for L in lengths:
        d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats = _make_inputs(1, L, seed=0, master=False)
        M = y.shape[0]
        sms = torch.cuda.get_device_properties(y.device).multi_processor_count
        ln_grid = sms * 8
        ln_k, red_k = _build_ln_bwd_baseline()

        dy_tm_base = torch.empty_like(y)
        dgbw = torch.empty((ln_grid, 256), device=y.device, dtype=torch.float32)
        dgamma_base = torch.empty(128, device=y.device, dtype=torch.float32)
        dbeta_base = torch.empty(128, device=y.device, dtype=torch.float32)
        b1_plan = B1V2.Plan(d, dy_tm_base, tri, stats)
        fused_plan = Plan(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats)

        # Warmup outside graph
        for _ in range(3):
            ln_k.launch((ln_grid, 1, 1), (128, 1, 1), [dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, dy_tm_base, dgbw, M])
            if include_ln_reduce:
                red_k.launch((4, 1, 1), (256, 1, 1), [dgbw, ln_grid, dgamma_base, dbeta_base])
            b1_plan()
            fused_plan()
        torch.cuda.synchronize()

        # Capture CUDA graphs for: (A) ln_bwd_only + b1_split_bidir, (B) fused, plus individual breakdown
        g_ln = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ln):
            ln_k.launch((ln_grid, 1, 1), (128, 1, 1), [dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, dy_tm_base, dgbw, M])
            if include_ln_reduce:
                red_k.launch((4, 1, 1), (256, 1, 1), [dgbw, ln_grid, dgamma_base, dbeta_base])

        g_b1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_b1):
            b1_plan()

        g_base = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_base):
            ln_k.launch((ln_grid, 1, 1), (128, 1, 1), [dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, dy_tm_base, dgbw, M])
            if include_ln_reduce:
                red_k.launch((4, 1, 1), (256, 1, 1), [dgbw, ln_grid, dgamma_base, dbeta_base])
            b1_plan()

        g_fused = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fused):
            fused_plan()

        torch.cuda.synchronize()

        def time_one(graph):
            flush_l2()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            graph.replay()
            e.record()
            e.synchronize()
            return s.elapsed_time(e) * 1000.0  # us

        # Warmup replays
        for _ in range(warmup):
            time_one(g_base)
            time_one(g_fused)

        # Interleaved A/B measurement (A, B, A, B, ...)
        t_base, t_fused, t_ln, t_b1 = [], [], [], []
        for _ in range(iters):
            t_base.append(time_one(g_base))
            t_fused.append(time_one(g_fused))
            t_ln.append(time_one(g_ln))
            t_b1.append(time_one(g_b1))

        def stats_str(xs):
            xs_s = sorted(xs)
            med = statistics.median(xs_s)
            q1 = xs_s[len(xs_s) // 4]
            q3 = xs_s[(3 * len(xs_s)) // 4]
            return f"{med:7.2f} us [IQR {q1:6.2f}-{q3:6.2f}, min {xs_s[0]:6.2f}]"

        med_base = statistics.median(t_base)
        med_fused = statistics.median(t_fused)
        delta = med_fused - med_base
        speedup = med_base / med_fused
        print(f"\n=== Cold-L2 Interleaved A/B CUDA-Graph Benchmark (L={L}, M={M}) ===")
        print(f"  ln_bwd_only_k<true> : {stats_str(t_ln)}")
        print(f"  b1_split_bidir      : {stats_str(t_b1)}")
        print(f"  Baseline (ln + b1)  : {stats_str(t_base)}")
        print(f"  Fused (tr_ln_b1)    : {stats_str(t_fused)}")
        print(f"  Delta               : {delta:+.2f} us ({speedup:.3f}x)")


def cmd_tune():
    """Quick ablation over L2 prefetch, evict_first reads, and 4-row MLP."""
    l2_flush = torch.empty(256 * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)
    configs = [
        ("gr0_ev0_gd0", {"TRB1_GATE_ROWS": 0, "TRB1_EVICT_READ": 0, "B1B_GATE_DEMOTE_X": 0}),
        ("gr0_ev0_gd1", {"TRB1_GATE_ROWS": 0, "TRB1_EVICT_READ": 0, "B1B_GATE_DEMOTE_X": 1}),
        ("gr0_ev1_gd1", {"TRB1_GATE_ROWS": 0, "TRB1_EVICT_READ": 1, "B1B_GATE_DEMOTE_X": 1}),
        ("gr2_ev0_gd1", {"TRB1_GATE_ROWS": 2, "TRB1_EVICT_READ": 0, "B1B_GATE_DEMOTE_X": 1}),
        ("gr4_ev0_gd1", {"TRB1_GATE_ROWS": 4, "TRB1_EVICT_READ": 0, "B1B_GATE_DEMOTE_X": 1}),
    ]
    for L in (384, 768):
        d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats = _make_inputs(1, L, seed=0, master=False)
        print(f"\n=== Tune L={L} ===")
        for name, defs in configs:
            pl = Plan(d, dxn_buf, y, dy_in, rstd_tr, c1_tr, gamma_tr, tri, stats, defines=defs)
            log = pl.cubin_path.with_suffix(".ptxas.log").read_text()
            spill = [ln.strip() for ln in log.splitlines() if "spill" in ln or "Used" in ln][-2:]
            for _ in range(3):
                pl()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                pl()
            torch.cuda.synchronize()
            ts = []
            for _ in range(25):
                l2_flush.zero_()
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                g.replay()
                e.record()
                e.synchronize()
                ts.append(s.elapsed_time(e) * 1000.0)
            print(f"  {name:14s}: {statistics.median(ts):7.2f} us | {' / '.join(spill)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("ptxas", "unit", "accuracy", "bench", "tune", "all"), default="all")
    args = p.parse_args()
    if args.mode in ("ptxas", "all"):
        cmd_ptxas()
    if args.mode in ("unit",):
        cmd_unit()
    if args.mode in ("accuracy", "all"):
        cmd_accuracy()
    if args.mode in ("bench", "all"):
        cmd_bench()
    if args.mode == "tune":
        cmd_tune()


if __name__ == "__main__":
    main()
