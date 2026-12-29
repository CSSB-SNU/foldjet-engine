"""Single-direction output forward and on-chip B1 derivatives."""

import torch

from foldjet_engine.kernels._device import num_sms
from foldjet_engine.kernels.trimul_inproj.cuda import _h100_runtime as T

SMEM = 230400  # 181248 + the second (prefetched) input set 49152
#: the AlphaFold 2 (_c1) members stage their two [128] fp32 constants past the kernel's own shared memory
SMEM_BIAS = SMEM + 1024
SMEM_SPLIT = 231552  # SMEM_SPLIT of b1_split.cuh: weights 64 KB, two slots of five 16 KB tile buffers, statistics, gamma / beta, mbarriers
# B1: the warp-specialised kernel (b1_split.cuh); False: the serial body it replaces (bit-identical, kept as the test reference).
# It is the plain member's alone: the AlphaFold 2 (_c1), frozen (kernel_nowg.cu) and unpadded (kernel_unpad.cu) builds keep the serial B1.
ROLE_SPLIT = True


@T.device_cache
def build(debug=False, master=False, extra=(), unpad=False):
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        "-Xptxas=-v",
        "-DSINGLE_DEBUG=" + str(int(debug)),
        "-DMASTER_FP32=" + str(int(master)),
        *extra,  # test / ablation macros of kernel.cu (B1_VEC, B1_LNI, ...): empty in every served build
        "-I" + str(T._upstream() / "csrc"),
        "-I" + str(T.ANTHROPIC_V5),
        "-I" + str(T.SOURCES / "common"),
        "-I" + str(T.SOURCES / "common_b7"),
    ]
    path = T.compile(T.SOURCES / ("single_output/kernel_unpad.cu" if unpad else "single_output/kernel.cu"), flags)  # unpad: dy through the 3-D map over the unpadded cotangent
    u = T.load_unit(str(path), "single_output_unpad" if unpad else "single_output")
    # the _c1 members are AlphaFold 2's: the gating-linear / output-projection constants on the recomputed preactivations and the two
    # column sums their gradients are (``PART_BIAS`` = a longer per-CTA partial, so the reduction has its own member too)
    ks = {
        name: u.kernel("single_" + name)
        for name in ("output", "b1", "reduce", "output_c1", "b1_c1", "reduce_c1", "output_c1u")
    }
    if not unpad:  # b1_split.cuh is kernel.cu's (the unpadded variant has no warp-specialised member)
        ks["b1_split"] = u.kernel("single_b1_split")
        ks["b1_split"].set_max_dynamic_smem(SMEM_SPLIT)
    for name in ("output", "b1"):
        ks[name].set_max_dynamic_smem(SMEM)
    for name in ("output_c1", "b1_c1", "output_c1u"):
        ks[name].set_max_dynamic_smem(SMEM_BIAS)
    return ks, path


@T.device_cache
def build_nowg(unpad=False):
    """The frozen-weights B1 (``single_output/kernel_nowg.cu``: no dW / dgamma / dbeta partials, no reduction kernel): the cubin of the
    two backward members (plain and AlphaFold 2), the smem opt-in done."""
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        "-Xptxas=-v",
        "-DSINGLE_DEBUG=0",
        "-DMASTER_FP32=0",  # the struct's dW pointers are null in these members: the type does not matter
        "-I" + str(T._upstream() / "csrc"),
        "-I" + str(T.ANTHROPIC_V5),
        "-I" + str(T.SOURCES / "common"),
        "-I" + str(T.SOURCES / "common_b7"),
    ]
    path = T.compile(T.SOURCES / ("single_output/kernel_nowg_unpad.cu" if unpad else "single_output/kernel_nowg.cu"), flags)
    u = T.load_unit(str(path), "single_output_nowg_unpad" if unpad else "single_output_nowg")
    ks = {"b1": u.kernel("single_b1_nowg"), "b1_c1": u.kernel("single_b1_c1_nowg")}
    ks["b1"].set_max_dynamic_smem(SMEM)
    ks["b1_c1"].set_max_dynamic_smem(SMEM_BIAS)
    return ks, path


#: Per-CTA partial of the B1 kernel: dW_og, dW_o, dgamma_out, dbeta_out; the AlphaFold 2 member appends db_og and db_o
#: (``PART_PLAIN`` / ``PART_BIAS`` of ``single_output/kernel.cu``).
PARTIAL, PARTIAL_BIAS = 33024, 33280


class Plan:
    def __init__(
        self, x, xn, tri, wp, wg, gamma, beta, ds, dy, count=132, debug=False, master=False, bias=None, residual=True, frozen=False, plane=None
    ):
        """``plane`` (R, Lp): x and dy are the UNPADDED [1, L, L, 128] pair and cotangent (``kernel_unpad.cu``: dy through a 3-D map, padded tokens zero-filled); xn / tri are the row-padded [R, Lp] planes."""
        """``bias`` (AlphaFold 2): ``(gating linear, output projection)`` fp32 [128] constants; the kernel adds them to the recomputed
        preactivations and reduces their gradients' column sums into ``dbias_og`` / ``dbias_o``."""
        self.frozen = frozen  # no parameter wants a gradient: the backward is kernel_nowg.cu's (only dG and dT come out)
        self.unpad = plane is not None
        self.ks, self.path = build_nowg(True) if frozen and self.unpad else build_nowg() if frozen else build(debug, master, (), True) if self.unpad else build(debug, master)
        self.count = count
        self.bias = bias
        # kernel.cu's Params carries the dropout-scale map (``dsm``) in every member; kernel_unpad.cu / kernel_nowg.cu have no such field
        self.kernel_cu = not frozen and not self.unpad
        self.split = ROLE_SPLIT and bias is None and self.kernel_cu
        self.residual = residual
        n = x.shape[2]  # the key axis (row-padded plane [1, R, Lp, 128]: Lp)
        m = x.numel() // 128  # batched samples: B n n tokens, b-major (the kernels read row s n + j of ds [B n, 128])
        if plane is not None:  # x is the unpadded pair: the plane tokens are R Lp
            n, m = plane[1], plane[0] * plane[1]
        self.y = torch.empty_like(x)
        self.dg = x.new_empty((m, 128))
        self.dt = torch.empty_like(tri)
        if frozen:  # no weight-side result: null pointers (kernel_nowg.cu never reads them)
            self.dwg = self.dwp = self.dgamma = self.dbeta = self.dbias_og = self.dbias_o = self.partial = None
        else:
            self.dwg = torch.empty_like(wg, dtype=torch.float32 if master else wg.dtype)
            self.dwp = torch.empty_like(wp, dtype=torch.float32 if master else wp.dtype)
            self.dgamma = torch.empty_like(gamma)
            self.dbeta = torch.empty_like(beta)
            self.dbias_og = None if bias is None else torch.empty_like(bias[0])
            self.dbias_o = None if bias is None else torch.empty_like(bias[1])
            self.partial = torch.empty((count, PARTIAL if bias is None else PARTIAL_BIAS), device=x.device, dtype=torch.float32)
        U = T._launch_module()

        def tm(t, box, dims, stride):
            return U.tensor_map(t, box, dims=dims, strides_bytes=[stride], swizzle="128B", l2="128B")

        row = lambda t: tm(t, [64, 64], [128, m], 256)
        # unpadded cotangent: a 3-D map over [L, L, 128] (box 64 tokens of one row), the tile's (key, row) = (token % Lp, token / Lp)
        dymap = row(dy) if plane is None else U.tensor_map(dy, [64, 64, 1], dims=[128, dy.shape[2], dy.shape[1]], strides_bytes=[256, dy.shape[2] * 256], swizzle="128B", l2="128B")
        maps = [
            row(xn),
            tm(tri, [64, 128], [m, 128], m * 2),
            dymap,
            tm(wp, [64, 64], [128, 128], 256),
            tm(wg, [64, 64], [128, 128], 256),
            row(self.dg),
            tm(self.dt, [64, 16], [m, 128], m * 2),
            # the dropout scale rows, which single_b1_split reads (Params.dsm): kernel.cu's every member carries the field
            *([tm(ds, [64, 64], [128, ds.numel() // 128], 256)] if self.kernel_cu else []),
        ]
        self.params = U.Struct(
            [
                *maps,
                x,
                ds,
                gamma,
                beta,
                self.y,
                self.dwg,
                self.dwp,
                self.dgamma,
                self.dbeta,
                self.partial,
                m,
                n,
                # Params.bias_og / bias_o / dbias_og / dbias_o (AlphaFold 2; null pointers on the bias-free call)
                None if bias is None else bias[0],
                None if bias is None else bias[1],
                self.dbias_og,
                self.dbias_o,
            ]
        )
        self.inputs = (x, xn, tri, wp, wg, gamma, beta, ds, dy)

    def _n(self, name):
        if self.bias is None:
            return name
        # ``residual=False`` (AlphaFold 2): only the forward output kernel differs -- it writes the UPDATE, with no residual read
        # and no residual add.  B1 and the reduction are the same members either way.
        return name + ("_c1u" if name == "output" and not self.residual else "_c1")

    def forward(self):
        smem = SMEM if self.bias is None else SMEM_BIAS
        self.ks[self._n("output")].launch((self.count, 1, 1), (256, 1, 1), [self.params], smem)
        return self.y

    def backward(self):
        part = PARTIAL if self.bias is None else PARTIAL_BIAS
        smem = SMEM if self.bias is None else SMEM_BIAS
        if self.split:
            self.ks["b1_split"].launch((self.count, 1, 1), (512, 1, 1), [self.params], SMEM_SPLIT)
        else:
            self.ks[self._n("b1")].launch((self.count, 1, 1), (256, 1, 1), [self.params], smem)
        if self.frozen:
            return self.dg, None, self.dt, None, None, None, *(() if self.bias is None else (None, None))
        self.ks[self._n("reduce")].launch(((part + 255) // 256, 1, 1), (256, 1, 1), [self.params, self.count], 0)
        if self.bias is None:
            return self.dg, self.dwg, self.dt, self.dgamma, self.dbeta, self.dwp
        return self.dg, self.dwg, self.dt, self.dgamma, self.dbeta, self.dwp, self.dbias_og, self.dbias_o


@T.device_cache
def k3_build(cfg=(2, 64, 4, 1), bias=False, residual=True):
    bi, bj, slots, acc = cfg
    defs = dict(
        MW_HIDDEN=128,
        MW_SAVE_PG=0,
        MW_PG_METHOD=0,
        XHAT_FP32=-1,
        MW_SAVE_IN=0,
        MW_SAVE_OUT=0,
        MW_STORE_METHOD=0,
        MW_SAVE_STATS_IN=0,
        MW_SAVE_STATS_OUT=0,
        MW_BI=bi,
        MW_BJ=bj,
        MW_SLOT=slots,
        MW_ACC=acc,
        TMN_K3_REGS_24_240=1,
        MW_SERIAL=1,
        MW_FUSED=1,
    )
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        "-Xptxas=-v",
        "-I" + str(T._upstream() / "csrc"),
        "-I" + str(T.ANTHROPIC_V5),
    ] + ["-D%s=%s" % v for v in defs.items()]
    path = T.compile(T.SOURCES / "output/save_k3.cu", flags)
    # residual=False (AlphaFold 2): the UPD member writes the UPDATE, so it is rounded once to its own magnitude
    k = T.load_unit(str(path), "single_k3").kernel(("save_k3_c1u" if not residual else "save_k3_c1") if bias else "save_k3")
    smem = bi * bj * 128 * 4 + slots * 128 * 64 + 16384 + 8 * 256 + ((6 + 2 * slots) * 8 + 127) // 128 * 128
    k.set_max_dynamic_smem(smem)
    return k, smem


class Output:
    def __init__(self, x, tri, wp, wg, gi, bi, go, bo, ds, cfg=(2, 64, 4, 1), bias=None, residual=True, plane=None):
        """``plane`` (R, Lp): x is the UNPADDED pair [1, L, L, 128] and y is made unpadded too: the pair and output maps carry the real extents (TMA zero-fills
        the pair's padded tokens and rows, and drops their output stores); the planes and the token tiling are the row-padded [R, Lp] ones.

        ``bias`` (AlphaFold 2): ``(gating linear, output projection)`` fp32 [128] constants on the fp32 accumulators."""
        U = T._launch_module()
        n = x.shape[2]  # the key axis (a row-padded plane [1, R, Lp, 128]: R rows of Lp keys)
        rows = x.shape[0] * x.shape[1]  # batched samples: the B samples stacked along the slow token axis (B = 1: rows = n; row-padded: R)
        xn_len, xrows = n, rows
        if plane is not None:
            rows, n = plane
        m = rows * n
        self.k, self.smem = k3_build(cfg, bias is not None, residual)
        self.y = T.take_output(x)
        tm = lambda t, box, dims, strides: U.tensor_map(t, box, dims=dims, strides_bytes=strides, swizzle="128B", l2="128B")
        bi0, bj, _, _ = cfg
        maps = [
            tm(x, [64, bj, bi0], [128, xn_len, xrows], [256, xn_len * 256]),
            tm(tri, [64, 1, 64], [n, rows, 128], [n * 2, m * 2]),
            tm(wg, [64, 32], [128, 128], [256]),
            tm(wp, [64, 32], [128, 128], [256]),
            tm(self.y, [64, 16, 1], [128, xn_len, xrows], [256, xn_len * 256]),
        ]
        tj = (n + bj - 1) // bj
        tiles = ((rows + bi0 - 1) // bi0) * tj
        base = U.Struct(
            [
                *maps,
                gi,
                bi,
                go,
                bo,
                x,
                self.y,
                None,
                n,
                n,
                tj,
                tiles,
                1,
                0,
                1e-5,
                0,
                # K3Params.bias_og / bias_o (AlphaFold 2): in the struct's padding, null on the bias-free call
                None if bias is None else bias[0],
                None if bias is None else bias[1],
            ]
        )
        self.params = U.Struct(
            [
                base,
                ds,
                maps[-1],
                maps[-1],
                None,
                None,
                None,
                None,
                None,
                None,
                maps[-1],
                maps[-1],
                None,
                None,
                0 if rows == n else rows,  # RecomputeParams.rows (batched samples; 0 = one sample)
            ]
        )
        self.grid = min(tiles, num_sms(x.device))
        self.inputs = (x, tri, wp, wg, gi, bi, go, bo, ds)

    def __call__(self):
        self.k.launch((self.grid, 1, 1), (384, 1, 1), [self.params], self.smem)
        return self.y
