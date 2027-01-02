"""Next-generation H100 (sm_90a) bidirectional TriMul B1 backward launcher (D=128, C_tri=256).

Exposes the exact ``Plan`` and ``run`` contract of ``h100_b1.py`` backed by
``h100_sources/b1/b1_split_bidir.cu`` (0-spill register-resident 2-phase kernel
with Gate-before-LN async dTri TMA store overlap, L2::evict_first dTri store,
warpgroup-local sync_group param reduction, 4-slot wgmma_wait<1> LIFO gate_phase,
and in-kernel U=33 unrolled __ldg cooperative reduction).
"""

import torch
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T

_COUNTS_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _persistent_counts(device) -> torch.Tensor:
    dev = device.index if device.index is not None else torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev, stream)
    buf = _COUNTS_CACHE.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            from ._h100_pack import zeros_native

            zeros = zeros_native if T.preserve_d128_training() else torch.zeros
            return zeros(2, device=device, dtype=torch.int32)
        buf = torch.zeros(2, device=device, dtype=torch.int32)
        _COUNTS_CACHE[key] = buf
    return buf

R = T.SOURCES / "b1"
SMEM_BIDIR = 219264
PART_ALL = 49664


@T.device_cache
def build(count=132, length=384, batched=False, master=False, dtri_store_c=64, defines=()):
    inc = T._upstream() / "csrc"
    src = R / "b1_split_bidir.cu"
    defs = dict(
        B1B_UCOUNT=int(count),
        B1B_L=int(length),
        B1B_BATCHED=int(batched),
        MASTER_FP32=int(master),
        B1B_DTRI_STORE_C=int(dtri_store_c),
        B1B_AFFINE_UNROLL=4 if int(length) <= 384 else 8,
        B1B_GATE_DEMOTE_X=1 if int(length) <= 384 else 0,
        **dict(defines),
    )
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
        "-I" + str(R),
    ] + ["-D%s=%s" % kv for kv in defs.items()]
    out = T.compile(src, flags)
    log = out.with_suffix(".ptxas.log").read_text()
    if "C7507" in log:
        raise RuntimeError("Rejected: requested register redistribution was ignored by ptxas")
    u = T.load_unit(str(out), "b1_split_bidir")
    k = u.kernel("b1_split_bidir")
    k.set_max_dynamic_smem(SMEM_BIDIR)
    red = u.kernel("b1_reduce_bidir")
    return k, red, SMEM_BIDIR, out


class Plan(T.CooperativePlan):
    def __init__(self, d, dy, xhat, rstd, count=132, part=2, defines=None):
        if (
            d["n"] % 64
            or d["n"] < 64
            or d["x"].dtype != torch.bfloat16
            or d["x"].numel() % (d["n"] ** 2 * 128)
        ):
            raise ValueError("b1_split_bidir requires BF16 D128 and L a multiple of 64")
        if not 1 <= count <= 132:
            raise ValueError("b1_split_bidir requires 1..132 CTAs")
        defs = dict(defines or {})
        master = bool(defs.pop("MASTER_FP32", d.get("master_weights", False)))
        dtri_store_c = int(defs.pop("B1B_DTRI_STORE_C", 128))
        if dtri_store_c not in (16, 32, 64, 128, 256):
            raise ValueError("invalid B1B_DTRI_STORE_C")
        allowed_defs = {k: v for k, v in defs.items() if k.startswith("B1B_")}
        self.count = count
        self.part = part
        self.d = d
        self.threads = 256
        self.dtri_store_c = dtri_store_c
        batched = d["x"].numel() > d["n"] ** 2 * 128
        self.k, self.reduce, self.smem, self.cubin_path = build(
            count=count,
            length=d["n"],
            batched=batched,
            master=master,
            dtri_store_c=dtri_store_c,
            defines=tuple(sorted(allowed_defs.items())),
        )
        x = d["x"]
        m = x.numel() // 128
        bf = lambda shape: torch.empty(shape, device=x.device, dtype=x.dtype)
        dw_dtype = torch.float32 if master else x.dtype
        self.outputs = (
            bf((m, 128)),
            torch.empty((128, 128), device=x.device, dtype=dw_dtype),
            bf((256, m // d["n"], d["n"])),
            torch.empty(256, device=x.device, dtype=torch.float32),
            torch.empty(256, device=x.device, dtype=torch.float32),
            torch.empty((128, 256), device=x.device, dtype=dw_dtype),
        )
        self.partw = torch.empty((count, 49152), device=x.device, dtype=torch.float32)
        self.partln = torch.empty((count, 512), device=x.device, dtype=torch.float32)
        self.counts = _persistent_counts(x.device)
        self.bind(dy, xhat, rstd)

    def bind(self, dy, xhat, rstd):
        self.xhat, self.rstd = xhat, rstd
        d = self.d
        n = d["n"]
        m = d["x"].numel() // 128
        L = T._launch_module()
        from ._h100_pack import dense_native

        self.wpt = dense_native(d["wp"].t()) if T.preserve_d128_training() else d["wp"].t().contiguous()
        self.wgt = d["wt"][4]
        tm = lambda t, box, dims, strides: L.tensor_map(t, box, dims=dims, strides_bytes=strides, swizzle="128B", l2="128B")
        row = lambda t: tm(t, [64, 64], [128, m], [256])
        dg, dwg, dt, dgo, dbo, dwp = self.outputs
        maps = [
            row(dy),
            row(d["x"]),
            tm(xhat, [64, 256], [m, 256], [m * 2]),
            L.tensor_map(rstd, [64, 1], dims=[m, 2], strides_bytes=[m * 4], swizzle="none", l2="128B"),
            tm(self.wpt, [64, 64], [128, 256], [256]),
            tm(self.wgt, [64, 64], [128, 128], [256]),
            tm(dt, [64, self.dtri_store_c], [m, 256], [m * 2]),
            row(dg),
        ]
        self.p = L.Struct.fixed(
            "h100_b1_v2:3",
            [
                *maps,
                d["ds"],
                d["go"],
                d["bo"],
                rstd,
                dwg,
                dwp,
                dgo,
                dbo,
                self.partw,
                self.partln,
                self.counts,
                m,
                n,
                m // 64,
            ],
        )
        self.inputs = (dy, self.wpt, self.wgt, xhat, rstd)


def run(d, dy, xhat, rstd, count=132, part=2, defines=None):
    return Plan(d, dy, xhat, rstd, count=count, part=part, defines=defines)()
