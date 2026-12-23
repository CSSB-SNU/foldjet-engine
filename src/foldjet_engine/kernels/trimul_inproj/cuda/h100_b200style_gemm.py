"""Layout-specific cuBLASLt selection for the B200-style backward candidate."""

import ctypes

import torch

from . import h100_wide_training as W

WORKSPACE = W.WORKSPACE


#: Measured cuBLASLt heuristic indices (``W._lt_problem``'s list for the role's exact layout), keyed by (pair, hidden, L, role, tokens M):
#: only where one beat torch.mm in-process. (384, 256, L256, B4) dxn: index 4, 421 vs 457 us standalone (bitwise equal products, no
#: workspace); dt / dwp / dw: every candidate slower than torch.mm (2026-11-10).
SELECTION = {
    (384, 256, 256, "dxn", 262144): 4,
    # pair = hidden 448 (Mol-1), one sample: dxn [L^2, 4 h + d] x [4 h + d, d], where torch.mm's heuristic takes a 64 x 512 tile (N = 448);
    # bitwise equal products, standalone (do_bench, H100, 2026-12-14): L256 0.414 -> 0.208 ms, L512 1.655 -> 0.847, L640 2.547 -> 1.322
    # (L128 / 384 / 768 and every 320 cell: torch.mm already fastest)
    (448, 448, 256, "dxn", 65536): 1,
    (448, 448, 512, "dxn", 262144): 2,
    (448, 448, 640, "dxn", 409600): 1,
}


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
