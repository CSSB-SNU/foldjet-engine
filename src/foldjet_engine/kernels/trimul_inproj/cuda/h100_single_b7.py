"""D128/H128 producer-consumer port of the selected bidirectional B7 CUDA kernel."""

import ctypes

import torch
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T

#: Ablation switch, 0 in every served build and never set by the engine: 1 makes the AlphaFold 2 (``_c1``) B7 read its four constants
#: with one ``__ldg`` per value per ``pair_glu`` (the first form) instead of holding a lane's sixteen in registers, so the two can be
#: A / B'd in one process.  Set it from a benchmark, not from code.
BIAS_LDG = 0


@T.device_cache
def _build(master, debug, hwcluster, multicast, rings, consumers, mode, clusters, bias=False, bias_ldg=0, nores=False, frozen=False, unpad=False):
    """The cubin of the joint B7 kernel for one configuration, its kernel handle (smem opt-in done) and the cooperative-launch occupancy
    check: once per process and configuration (the flags, the source and header hashing of ``T.compile`` and the occupancy query cost
    ~1 ms of host time per backward when repeated)."""
    R = T.SOURCES / "single_b7"
    count = clusters * (8 + consumers)
    inc = T._upstream() / "csrc"
    flags = [
        "-DMASTER_FP32=" + str(int(master)),
        "-DB7_DEBUG_DXN=" + str(int(debug)),
        "-DB7_HW_CLUSTER=" + str(hwcluster),
        "-DB7_MULTICAST=" + str(multicast),
        "-DB7_RING_DEPTH=" + str(rings),
        "-DB7_TRANSPOSE_PART=" + str(bool(mode & 16) * 1),
        "-DB7_REDUCE_NATIVE=" + str(bool(mode & 32) * 1),
        "-DB7_PRODUCER_REGS=" + ("32"),
        "-DB7_RING_CHUNK=" + str(8192 if mode & 8 else 16384 if mode & 4 else 32768),
        "-DB7_GATEFIRST=" + str(bool(mode & 2) * 1),
        "-DB7_RING_TENSOR=" + str(mode & 1),
        "-DB7_ROLLING=" + str(bool(mode & 4) * 1),
        "-DB7_LNPREFETCH=" + str(bool(mode & 8) * 1),
        "-DB7_PREFETCH=" + str(mode & 3),
        "-DB7_CONSUMERS=" + str(consumers),
        "-DB7_REUSE_DP=" + str(1),
        # ablation only (0 in every served build): 1 restores the first form of the AlphaFold 2 constants, one __ldg per value per
        # ``pair_glu``, so the register-resident form can be A / B'd against it in one process
        "-DB7_BIAS_LDG=" + str(int(bias_ldg)),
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
        "-I" + str(T.SOURCES / "b7_384"),
    ]
    # frozen: no weight-side results (kernel_nowg / joint_nowg); unpad: x / dy / dx through 3-D maps over the unpadded pair (joint_unpad / joint_nowg_unpad)
    out = T.compile(R / (("joint_nowg" if frozen else "joint") + ("_unpad" if unpad else "") + ".cu"), flags)
    unit = T.load_unit(str(out), ("joint_nowg" if frozen else "joint") + ("_unpad" if unpad else ""))
    name = ("b7_joint_c1u" if nores else "b7_joint_c1") if bias else "b7_joint"
    k = unit.kernel(name + "_nowg" if frozen else name)
    k.set_max_dynamic_smem(114688)
    assert clusters > 0 and (8 + consumers) % hwcluster == 0
    dd = unit.drv.d
    cfg = dd.CUlaunchConfig()
    cfg.gridDimX = count
    cfg.gridDimY = 1
    cfg.gridDimZ = 1
    cfg.blockDimX = 256
    cfg.blockDimY = 1
    cfg.blockDimZ = 1
    cfg.sharedMemBytes = 114688
    cfg.hStream = dd.CUstream(int(torch.cuda.current_stream().cuda_stream))
    occ = dd.cuOccupancyMaxActiveClusters(dd.CUfunction(int(k.handle)), cfg)
    assert int(occ[0]) == 0 and count <= int(occ[1]) * hwcluster
    return k


class Plan:
    def __init__(
        self,
        d,
        dy,
        dl,
        dr,
        dg,
        xn,
        clusters=14,
        mode=52,
        debug=None,
        consumers=10,
        rings=12,
        bias=None,
        bias_ldg=None,
        nores=False,
        frozen=False,
        plane=None,
    ):
        """``plane`` (R, Lp): the pair x, the cotangent dy and dx are the UNPADDED [1, L, L, 128] tensors (``joint_unpad.cu``: 3-D maps, padded tokens zero-filled on load
        and dropped on store); xn, dg, dl, dr and the pair mask are the row-padded [R, Lp] planes (R Lp tokens).
        ``bias` (AlphaFold 2): the front's four constants as one [4 x 128] fp32 vector in the PACKED W1 row order (the same pack
        the weights take); the kernel adds each row's constant to the recomputed preactivation and reduces the gradients' column sums
        into ``dbiasf`` [4 x 128], which the caller unpacks."""
        self.d = d
        self.xn = xn
        self.bias = bias
        self.hwcluster = 2
        self.multicast = 0
        self.rings = rings
        self.clusters = clusters
        self.consumers = consumers
        self.reuse_dp = 1
        self.count = clusters * (8 + self.consumers)
        self.k = _build(
            bool(d.get("master_weights", False)) and not frozen,  # the frozen members make no dW: one cubin for both
            debug is not None,
            self.hwcluster,
            self.multicast,
            rings,
            consumers,
            mode,
            clusters,
            bias is not None,
            BIAS_LDG if bias_ldg is None else bias_ldg,   # ablation only: 0 in every served call
            nores,   # AlphaFold 2 residual=False: dx without the identity term
            frozen,  # no parameter wants a gradient: only dx is made
            plane is not None,
        )
        self.plane = plane
        self.frozen = frozen
        x = d["x"]
        m = x.numel() // 128  # batched samples: B n n tokens, b-major (the pair mask is [B n, n])
        self.dx = T.take_input_grad(x).view(m, 128)  # (plane: the unpadded dx; M / tiles below count the R Lp plane tokens)
        from ._h100_pack import zeros_native

        zeros = zeros_native if T.preserve_d128_training() else torch.zeros
        if frozen:  # no weight-side result (joint_nowg.cu never reads these pointers): no 14 MB partial memset either
            self.dw = self.dgam = self.dbeta = self.partw = self.partln = None
        else:
            self.dw = torch.empty((4, 128, 128), device=x.device, dtype=torch.float32 if d.get("master_weights", False) else x.dtype)
            self.dgam = torch.empty(128, device=x.device)
            self.dbeta = torch.empty_like(self.dgam)
            self.partw = zeros((self.clusters * 2, 8, 64, 128), device=x.device)
            self.partln = torch.empty((self.clusters * self.consumers, 256), device=x.device)
        self.counts = zeros(2, device=x.device, dtype=torch.int32)
        self.mask = d["mask"].bfloat16().reshape(-1)
        self.ring = torch.empty((self.clusters, self.rings, 65536), device=x.device, dtype=torch.uint8)
        self.xring = debug
        self.flags = zeros((self.clusters, self.rings, 10), device=x.device, dtype=torch.int32)
        # AlphaFold 2: one fp32 column-sum partial per (cluster, source rank) over the source's 64 packed W1 rows, reduced to [4, 128]
        self.partb = None if bias is None or frozen else torch.empty((self.clusters, 8, 64), device=x.device)
        self.dbiasf = None if bias is None or frozen else torch.empty(512, device=x.device)
        self.outputs = (self.dx,) if frozen else (self.dx, *self.dw.unbind(), self.dgam, self.dbeta)
        if bias is not None and not frozen:
            self.outputs = (*self.outputs, self.dbiasf)
        self.bind(dl, dr, dg, dy, xn)

    def bind(self, dl, dr, dg, dy, xn=None):
        if xn is not None:
            self.xn = xn
        d = self.d
        plane = getattr(self, "plane", None)
        m = d["x"].numel() // 128 if plane is None else plane[0] * plane[1]
        L = T._launch_module()
        tm = lambda t, box, dims, strides: L.tensor_map(t, box, dims=dims, strides_bytes=strides, swizzle="128B", l2="256B")
        row = lambda t: tm(t, [64, 64], [128, m], [256])
        wg = d["wt"][4]
        if plane is None:
            pair = row
        else:  # the unpadded pair / cotangent / dx: 3-D maps (key, row) over [L, L, 128], box = 64 tokens of one row
            pair = lambda t: L.tensor_map(t, [64, 64, 1], dims=[128, d["x"].shape[2], d["x"].shape[1]], strides_bytes=[256, d["x"].shape[2] * 256], swizzle="128B", l2="256B")
        self.params = L.Struct(
            [
                row(self.xn),
                tm(d["w1"], [64, 64], [128, 512], [256]),
                tm(dl, [64, 32], [m, 128], [m * 2]),
                tm(dr, [64, 32], [m, 128], [m * 2]),
                row(dg),
                tm(wg, [64, 128], [128, 128], [256]),
                pair(d["x"]),
                pair(dy),
                pair(self.dx),
                *[tm(w, [64, 128], [128, 128], [256]) for w in (d["wt"][1], d["wt"][0], d["wt"][3], d["wt"][2])],
                L.tensor_map(
                    self.ring.view(torch.bfloat16),
                    [128, 8, 2],
                    dims=[128, 64, 4 * self.clusters * self.rings],
                    strides_bytes=[256, 16384],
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
                m,
                m // 64,
                self.ring,
                self.xring,
                self.flags,
                # Params.biasf / partb / dbiasf (AlphaFold 2; null pointers on the bias-free call)
                self.bias,
                self.partb,
                self.dbiasf,
                *(() if plane is None else (plane[1],)),  # Params.lp (the unpad members)
            ]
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
