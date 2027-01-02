"""Next-generation H100 (sm_90a) bidirectional TriMul B7 backward launcher (b7_bidir_v2)."""

import ctypes
from types import SimpleNamespace

import torch

from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T

_FLAGS_CACHE: dict[tuple[int, int, int, int], torch.Tensor] = {}


def _persistent_flags(device, clusters: int, rings: int, zeros_fn) -> torch.Tensor:
    dev = device.index if device.index is not None else torch.cuda.current_device()
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev, stream, clusters, rings)
    buf = _FLAGS_CACHE.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return zeros_fn((clusters, rings, 18), device=device, dtype=torch.int32)
        buf = torch.zeros((clusters, rings, 18), device=device, dtype=torch.int32)
        _FLAGS_CACHE[key] = buf
    return buf


def _default_cfg(n):
    """Default tuned (clusters, consumers, hwcluster, rings, multicast, cons_multicast, overlap_wgmma, src_ss, src_overlap_dw, evict_first, tma_l2_hint, cache_gamma) per length."""
    return (10, 10, 2, 16, 0, 0, 0, 1, 0, 1, 1, 0)


@T.device_cache
def kernel_plan(
    n,
    clusters=10,
    mode=52,
    consumers=10,
    hwcluster=2,
    rings=16,
    multicast=0,
    cons_multicast=0,
    overlap_wgmma=0,
    src_ss=1,
    src_overlap_dw=0,
    evict_first=1,
    tma_l2_hint=1,
    cache_gamma=0,
):
    R = T.SOURCES / "b7_bidir_v2"
    cfg_values = SimpleNamespace()
    cfg_values.hwcluster = int(hwcluster)
    cfg_values.multicast = int(multicast)
    cfg_values.cons_multicast = int(cons_multicast)
    cfg_values.rings = int(rings)
    cfg_values.clusters = int(clusters)
    cfg_values.consumers = int(consumers)
    cfg_values.reuse_dp = 1
    cfg_values.count = cfg_values.clusters * (16 + cfg_values.consumers)
    inc = T._upstream() / "csrc"
    flags = [
        f"-DB7_HW_CLUSTER={cfg_values.hwcluster}",
        f"-DB7_MULTICAST={cfg_values.multicast}",
        f"-DB7_CONS_MULTICAST={cfg_values.cons_multicast}",
        f"-DB7_OVERLAP_WGMMA={int(overlap_wgmma)}",
        f"-DB7_SRC_SS={int(src_ss)}",
        f"-DB7_SRC_OVERLAP_DW={int(src_overlap_dw)}",
        f"-DB7_EVICT_FIRST={int(evict_first)}",
        f"-DB7_TMA_L2_HINT={int(tma_l2_hint)}",
        f"-DB7_CACHE_GAMMA={int(cache_gamma)}",
        f"-DB7_RING_DEPTH={cfg_values.rings}",
        f"-DB7_TRANSPOSE_PART={int(bool(mode & 16))}",
        f"-DB7_REDUCE_NATIVE={int(bool(mode & 32))}",
        "-DB7_PRODUCER_REGS=32",
        f"-DB7_RING_CHUNK={8192 if mode & 8 else 16384 if mode & 4 else 32768}",
        f"-DB7_RING_TENSOR={mode & 1}",
        f"-DB7_CONSUMERS={cfg_values.consumers}",
        f"-DB7_WT_MN={int(bool(mode & 64))}",
        f"-DB7_TOKEN_MASK={int(bool(mode & 128))}",
        f"-DMASTER_FP32={int(bool(mode & 256))}",
        f"-DB7_N={n}",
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
    ]
    out = T.compile(R / "joint.cu", flags)
    unit = T.load_unit(str(out), "joint_bidir_v2")
    cfg_values.k = unit.kernel("b7_joint")
    cfg_values.k.set_max_dynamic_smem(114688)
    assert cfg_values.clusters > 0 and (16 + cfg_values.consumers) % cfg_values.hwcluster == 0
    dd = unit.drv.d
    cfg = dd.CUlaunchConfig()
    cfg.gridDimX = cfg_values.count
    cfg.gridDimY = 1
    cfg.gridDimZ = 1
    cfg.blockDimX = 256
    cfg.blockDimY = 1
    cfg.blockDimZ = 1
    cfg.sharedMemBytes = 114688
    cfg.hStream = dd.CUstream(int(torch.cuda.current_stream().cuda_stream))
    occ = dd.cuOccupancyMaxActiveClusters(dd.CUfunction(int(cfg_values.k.handle)), cfg)
    assert int(occ[0]) == 0 and cfg_values.count <= int(occ[1]) * cfg_values.hwcluster, (
        f"Cooperative occupancy failed: count={cfg_values.count}, max_clusters={int(occ[1])}, hwcluster={cfg_values.hwcluster}"
    )
    return cfg_values


def front_row_major(leaves):
    """True when the four front weights (W_l, W_lg, W_r, W_rg) are row-major [256, 128]."""
    return all(w.stride() == (w.shape[1], 1) for w in leaves[1:5])


class Plan:
    def __init__(
        self,
        d,
        dy,
        dl,
        dr,
        dg,
        xn,
        clusters=None,
        mode=52,
        consumers=None,
        hwcluster=None,
        rings=None,
        multicast=None,
        cons_multicast=None,
        overlap_wgmma=None,
        src_ss=None,
        src_overlap_dw=None,
        evict_first=None,
        tma_l2_hint=None,
        cache_gamma=None,
    ):
        def_cl, def_co, def_hw, def_r, def_mc, def_cmc, def_ov, def_ss, def_odw, def_ef, def_tlh, def_cg = _default_cfg(d["n"])
        clusters = def_cl if clusters is None else clusters
        consumers = def_co if consumers is None else consumers
        hwcluster = def_hw if hwcluster is None else hwcluster
        rings = def_r if rings is None else rings
        multicast = def_mc if multicast is None else multicast
        cons_multicast = def_cmc if cons_multicast is None else cons_multicast
        overlap_wgmma = def_ov if overlap_wgmma is None else overlap_wgmma
        src_ss = def_ss if src_ss is None else src_ss
        src_overlap_dw = def_odw if src_overlap_dw is None else src_overlap_dw
        evict_first = def_ef if evict_first is None else evict_first
        tma_l2_hint = def_tlh if tma_l2_hint is None else tma_l2_hint
        cache_gamma = def_cg if cache_gamma is None else cache_gamma

        self.d = d
        self.xn = xn
        if d["mask"].ndim == 1:
            mode |= 128
        if front_row_major(d["leaves"]):
            mode |= 64
        if d.get("master_weights"):
            mode |= 256
        self.mode = mode
        static = kernel_plan(
            d["n"],
            clusters,
            mode,
            consumers=consumers,
            hwcluster=hwcluster,
            rings=rings,
            multicast=multicast,
            cons_multicast=cons_multicast,
            overlap_wgmma=overlap_wgmma,
            src_ss=src_ss,
            src_overlap_dw=src_overlap_dw,
            evict_first=evict_first,
            tma_l2_hint=tma_l2_hint,
            cache_gamma=cache_gamma,
        )
        self.hwcluster, self.multicast, self.rings = static.hwcluster, static.multicast, static.rings
        self.clusters, self.consumers = static.clusters, static.consumers
        self.reuse_dp, self.count, self.k = static.reuse_dp, static.count, static.k
        x = d["x"]
        m = x.numel() // 128
        self.dx = T.take_input_grad(x).view(m, 128)
        self.dw = torch.empty((4, 128, 256), device=x.device, dtype=torch.float32 if d.get("master_weights") else x.dtype)
        self.dgam = torch.empty(128, device=x.device)
        self.dbeta = torch.empty_like(self.dgam)
        from ._h100_pack import zeros_native

        zeros = zeros_native if T.preserve_d128_training() else torch.zeros
        self.partw = torch.empty((self.clusters, 16, 64, 128), device=x.device)
        self.partln = torch.empty((self.clusters * self.consumers, 256), device=x.device)
        self.counts = torch.empty(2, device=x.device, dtype=torch.int32)
        self.mask = d["mask"] if mode & 128 else d["mask"].bfloat16().reshape(-1)
        self.ring = torch.empty((self.clusters, self.rings, 131072), device=x.device, dtype=torch.uint8)
        self.xring = torch.empty((self.clusters, self.rings, 16384), device=x.device, dtype=torch.uint8)
        self.flags = _persistent_flags(x.device, self.clusters, self.rings, zeros)
        self.outputs = (self.dx, *self.dw.unbind(), self.dgam, self.dbeta)
        self.bind(dl, dr, dg, dy, xn)

    def bind(self, dl, dr, dg, dy, xn=None):
        if xn is not None:
            self.xn = xn
        d = self.d
        m = d["x"].numel() // 128
        L = T._launch_module()
        tm = lambda t, box, dims, strides: L.tensor_map(t, box, dims=dims, strides_bytes=strides, swizzle="128B", l2="256B")
        row = lambda t: tm(t, [64, 64], [128, m], [256])
        wg = d["wt"][4]
        lv = d["leaves"]
        self.params = L.Struct.fixed(
            "h100_b7_v2:1",
            [
                row(self.xn),
                tm(d["w1"], [64, 64], [128, 1024], [256]),
                tm(dl, [64, 32], [m, 256], [m * 2]),
                tm(dr, [64, 32], [m, 256], [m * 2]),
                row(dg),
                tm(wg, [64, 128], [128, 128], [256]),
                row(d["x"]),
                row(dy),
                row(self.dx),
                *(
                    [tm(w, [64, 64], [128, 256], [256]) for w in (lv[2], lv[1], lv[4], lv[3])]
                    if self.mode & 64
                    else [tm(w, [64, 128], [256, 128], [512]) for w in (d["wt"][1], d["wt"][0], d["wt"][3], d["wt"][2])]
                ),
                L.tensor_map(
                    self.ring.view(torch.bfloat16),
                    [256, 8, 2],
                    dims=[256, 64, 4 * self.clusters * self.rings],
                    strides_bytes=[512, 32768],
                    swizzle="none",
                ),
                self.mask,
                d["gi"],
                d["bi"],
                self.dx,
                self.dw,
                self.dgam,
                self.dbeta,
                self.partw,
                self.partln,
                self.counts,
                self.dx.numel() // 128,
                m // 64,
                self.ring,
                self.xring,
                self.flags,
            ],
        )
        self.inputs = (dl, dr, dg, dy, d["w1"], self.xn, wg)

    def __call__(self):
        L = T._launch_module()
        drv = self.k.unit.drv
        args = L._Packed([self.params])
        drv._unwrap(
            "cuLaunchCooperativeKernel",
            drv.d.cuLaunchCooperativeKernel(
                drv.d.CUfunction(int(self.k.handle)),
                self.count,
                1,
                1,
                256,
                1,
                1,
                114688,
                drv.d.CUstream(int(torch.cuda.current_stream().cuda_stream)),
                ctypes.addressof(args.array),
            ),
        )
        return self.outputs


def run(d, dy, dl, dr, dg, xn, **kwargs):
    """Standalone convenience runner matching h100_b7.Plan(...)( )."""
    return Plan(d, dy, dl, dr, dg, xn, **kwargs)()
