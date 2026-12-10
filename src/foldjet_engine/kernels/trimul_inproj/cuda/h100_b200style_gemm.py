"""Layout-specific cuBLASLt selection for the B200-style backward candidate."""

import ctypes

import torch

from . import h100_wide_training as W

WORKSPACE = W.WORKSPACE


#: Measured cuBLASLt heuristic indices (``W._lt_problem``'s list for the role's exact layout), keyed by (pair, hidden, L, role, tokens M):
#: only where one beat torch.mm in-process. (384, 256, L256, B4) dxn: index 4, 421 vs 457 us standalone (bitwise equal products, no
#: workspace); dt / dwp / dw: every candidate slower than torch.mm (2026-11-10).
SELECTION = {(384, 256, 256, "dxn", 262144): 4}


def _selection(d, h, n, role, m=None):
    return SELECTION.get((d, h, n, role, m))


def mm(a, b, workspace, d, h, n, role, fp32=False, m=None):
    choice = _selection(d, h, n, role, m)
    if choice is None:
        return torch.mm(a, b, out_dtype=torch.float32) if fp32 else torch.mm(a, b)
    out = torch.empty(
        (a.shape[0], b.shape[1]),
        device=a.device,
        dtype=torch.float32 if fp32 else a.dtype,
    )
    aa, bb, oo = (v.unsqueeze(0) for v in (a, b, out))
    problem = W._lt_problem(*(W._layout_key(v) for v in (aa, bb, oo)))
    if choice not in problem.indices:
        raise ValueError(f"unsupported cuBLASLt heuristic {choice} for {role}")
    algorithm = problem.heuristics[choice].algo
    one, zero = ctypes.c_float(1), ctypes.c_float(0)
    ad, bd, dd = problem.layouts
    W._lt_check(
        W._lt_library().cublasLtMatmul(
            W._lt_handle(),
            problem.desc,
            ctypes.byref(one),
            a.data_ptr(),
            ad,
            b.data_ptr(),
            bd,
            ctypes.byref(zero),
            out.data_ptr(),
            dd,
            out.data_ptr(),
            dd,
            ctypes.byref(algorithm),
            workspace.data_ptr(),
            workspace.numel(),
            torch.cuda.current_stream().cuda_stream,
        ),
        "B200-style " + role,
    )
    return out
