# SPDX-License-Identifier: Apache-2.0
# Builds b200style/k3d384_tmasave.cu (Apache-2.0; built on tmn_kernels.cuh, Anthropic, uplifting-biomolecular-modeling); modified
# 2026-12-14: at the inference-only widths (448 / 320) the build text gets h100_b200style_static.narrow_last_block; modified 2026-12-15:
# ``bal`` (the wave-balanced schedule, h100_b200style_balance.patch_k3). See licenses/THIRD_PARTY_NOTICES.md.
from . import _h100_runtime as T
from . import h100_b200style as K
from . import h100_wide_inference as BI


@T.device_cache
def output_kernel(d, h, cfg, bal=False):
    """bal: the wave-balanced tile schedule (``h100_b200style_balance.patch_k3``): a build of its own, the plain build keeps its key."""
    bn, stages = cfg
    flags = [
        "-std=c++17",
        "-O3",
        "-arch=sm_90a",
        "--cubin",
        "-lineinfo",
        f"-I{K._headers()}",
        f"-I{T.SOURCES / 'wide_forward'}",
        f"-DWIDTH={d}",
        f"-DHIDDEN={h}",
        f"-DBLOCKN={bn}",
        f"-DSTAGES={stages}",
        "-DGFOLD=1",
        "-DTMN_SIGMOID_TANH=1",
        "-DMW_MINB=1",
        "-DMW_K1_STREAM=1",
    ]
    name = "mw_b200style_k3_d384_tmasave" + ("_bal" if bal else "")
    if d % bn or bal:   # the inference-only widths' training forward: the last column block narrower; or the balanced schedule
        text = (K.R / "k3d384_tmasave.cu").read_text()
        if d % bn:
            from .h100_b200style_static import narrow_last_block

            text = narrow_last_block(text, d, bn)
        if bal:
            from .h100_b200style_balance import patch_k3

            text = patch_k3(text).replace("mw_b200style_k3_d384_tmasave", name)
        unit = T.load_unit(str(T.compile_text(text, flags)), "b200style_k3_d384_tmasave" + ("_bal" if bal else ""))
    else:
        unit = T.load_unit(str(T.compile(K.R / "k3d384_tmasave.cu", flags)), "b200style_k3_d384_tmasave")
    kernel = unit.kernel(name)
    smem = BI._k3_smem(d, bn, stages)
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem
