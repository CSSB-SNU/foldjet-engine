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


#: The odd multiples of 64 (len64: 192 / 320 / 448 / 576 / 704): the same measurement (cuBLASLt heuristic index of ``W._lt_problem``'s list vs torch.mm,
#: standalone, the layouts of one step of the module, H100, 2026-12-15), only where an index whose product is BITWISE equal to torch.mm's was
#: >= 6 % and >= 8 us faster. torch.mm's heuristic takes a 64 x 512 tile at N = 448 (Mol-1 D448: dxn 2.1x, dt 1.9x slower than the index
#: below at every odd length); the 128-multiples keep their entries above (not listed: torch.mm). Key: (pair, hidden, L, role, tokens M).
SELECTION_ODD = {
    (256, 256, 448, "dw", None): 0,  # 248 -> 224 us
    (256, 256, 448, "dxn", 200704): 3,  # 243 -> 223
    (256, 256, 576, "dxn", 331776): 2,  # 387 -> 361
    (256, 256, 704, "dxn", 495616): 2,  # 582 -> 543
    (384, 384, 320, "dxn", 102400): 2,  # 266 -> 224
    (384, 384, 448, "dxn", 200704): 1,  # 486 -> 439
    (384, 384, 576, "dxn", 331776): 4,  # 806 -> 752
    (384, 384, 704, "dxn", 495616): 4,  # 1254 -> 1098
    (384, 768, 320, "dt", None): 4,  # 114 -> 102 (bidirectional: hidden 2 D)
    (384, 768, 576, "dt", None): 6,  # 339 -> 317
    (384, 768, 704, "dt", None): 6,  # 506 -> 473
    (448, 448, 192, "dt", None): 1,  # 55 -> 33
    (448, 448, 192, "dw", None): 4,  # 175 -> 128
    (448, 448, 192, "dxn", 36864): 1,  # 235 -> 121
    (448, 448, 320, "dt", None): 3,  # 154 -> 82
    (448, 448, 320, "dwp", None): 5,  # 90 -> 81
    (448, 448, 320, "dxn", 102400): 2,  # 667 -> 338
    (448, 448, 448, "dt", None): 3,  # 296 -> 155
    (448, 448, 448, "dxn", 200704): 1,  # 1258 -> 603
    (448, 448, 576, "dt", None): 4,  # 484 -> 252
    (448, 448, 576, "dxn", 331776): 2,  # 2092 -> 1054
    (448, 448, 704, "dt", None): 3,  # 730 -> 369
    (448, 448, 704, "dxn", 495616): 1,  # 3123 -> 1480
    (512, 512, 448, "dw", None): 0,  # 798 -> 741
    (512, 512, 576, "dxn", 331776): 3,  # 1387 -> 1249
    (512, 512, 704, "dw", None): 0,  # 2012 -> 1820
    (512, 512, 704, "dxn", 495616): 0,  # 2070 -> 1912
    (512, 1024, 192, "dxn", 36864): 5,  # 261 -> 238 (bidirectional)
    (512, 1024, 320, "dt", None): 5,  # 177 -> 160
    (512, 1024, 576, "dt", None): 4,  # 557 -> 480
    (512, 1024, 704, "dt", None): 4,  # 831 -> 713
    (512, 1024, 704, "dwp", None): 1,  # 937 -> 838
}

#: Second round (2026-12-15, same sweep, >= 2 % and >= 4 us, bit-equal): the cells whose cliff stayed above 1.05.
SELECTION_ODD2 = {
    (256, 512, 320, "dt", None): 1,  # 68 -> 64
    (256, 512, 576, "dt", None): 5,  # 204 -> 197
    (256, 512, 704, "dt", None): 4,  # 304 -> 294
    (384, 384, 192, "dxn", 36864): 2,  # 90 -> 86
    (384, 384, 576, "dt", None): 3,  # 206 -> 198
    (384, 768, 320, "dxn", 102400): 2,  # 411 -> 397
    (384, 768, 448, "dt", None): 6,  # 207 -> 197
    (384, 768, 576, "dxn", 331776): 1,  # 1423 -> 1364
    (384, 768, 704, "dw", None): 1,  # 2002 -> 1935
    (384, 768, 704, "dxn", 495616): 1,  # 2005 -> 1965
    (512, 512, 192, "dxn", 36864): 5,  # 144 -> 137
    (512, 512, 320, "dt", None): 1,  # 98 -> 90
    (512, 512, 576, "dt", None): 5,  # 300 -> 284
    (512, 512, 704, "dt", None): 4,  # 444 -> 420
    (512, 1024, 192, "dt", None): 3,  # 66 -> 60
    (512, 1024, 320, "dwp", None): 5,  # 177 -> 171
    (512, 1024, 448, "dt", None): 6,  # 332 -> 313
    (512, 1024, 576, "dwp", None): 0,  # 518 -> 503
}
#: ``False``: only ``SELECTION`` (A/B measurement switch)
ODD_SELECTION = True


def _selection(d, h, n, role, m=None):
    key = (d, h, n, role, m)
    choice = SELECTION.get(key)
    if choice is None and ODD_SELECTION:
        choice = SELECTION_ODD.get(key)
        if choice is None and ODD2_SELECTION:
            choice = SELECTION_ODD2.get(key)
    return choice


def needs_workspace(d, h, n, m):
    """Whether one backward step of this cell runs a cuBLASLt selection (the roles other than dxn are keyed without the token count)."""
    return any(_selection(d, h, n, role, m if role == "dxn" else None) is not None for role in ("dt", "dwp", "dw", "dxn"))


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


#: The TriMul plane contraction of the training step (strided-batch [P, L, L] x [P, L, L], every layout of the forward and backward) at the odd
#: multiples of 64 through a cuBLASLt heuristic index instead of torch.bmm's pick: key (L, planes per launch, a transposed, b transposed) -> index of
#: ``W._lt_problem``'s list. Measured standalone (H100, 2026-12-15, ``bmmsweep``): only where the index's product is BITWISE equal to torch.bmm's and
#: it was >= 2 % faster (torch.bmm: 224 x 64 tiles at L448, 128 x 256 at L704, one 4-byte workspace). Anything else: the caller's own route.
SELECTION_BMM = {
    (320, 384, False, False): 3,  # 87.2 -> 84.7 us
    (320, 512, False, False): 3,  # 114.7 -> 110.9
    (448, 256, False, False): 2,  # 129.6 -> 123.1
    (448, 256, False, True): 3,  # 118.7 -> 115.2
    (448, 256, True, False): 2,  # 127.6 -> 124.3
    (448, 384, False, False): 2,  # 176.8 -> 165.8
    (448, 384, True, False): 6,  # 177.0 -> 168.4
    (448, 512, False, False): 2,  # 232.6 -> 217.7
    (448, 512, False, True): 3,  # 225.1 -> 218.3
    (448, 512, True, False): 6,  # 232.9 -> 219.0
    (576, 256, False, False): 1,  # 210.2 -> 205.6
    (576, 256, False, True): 3,  # 199.4 -> 194.2
    (576, 384, False, True): 0,  # 321.1 -> 309.2
    (576, 512, False, False): 1,  # 413.2 -> 403.3
    (704, 256, False, False): 2,  # 359.6 -> 334.6
    (704, 256, True, False): 1,  # 354.9 -> 336.4
    (704, 384, False, False): 1,  # 504.6 -> 477.0
    (704, 384, True, False): 5,  # 533.5 -> 491.1
    (704, 512, False, False): 1,  # 670.3 -> 625.6
    (704, 512, True, False): 5,  # 682.7 -> 630.3
}
#: ``False``: without ``SELECTION_ODD2`` (A/B measurement switch)
ODD2_SELECTION = True
#: ``False``: torch.bmm (A/B measurement switch)
BMM_SELECTION = True


def bmm(a, b, out):
    """``out = a @ b`` for the training contraction through ``SELECTION_BMM``; False (nothing written) where the table has no entry."""
    if not BMM_SELECTION or a.ndim != 3:
        return False
    n = a.shape[-1]
    choice = SELECTION_BMM.get((n, a.shape[0], a.stride(1) == 1, b.stride(1) == 1))
    if choice is None or a.shape[1] != n or b.shape[1:] != a.shape[1:] or not out.is_contiguous():
        return False
    problem = W._lt_problem(*(W._layout_key(v) for v in (a, b, out)))
    if choice not in problem.indices:
        return False
    heuristic = problem.heuristics[choice]
    workspace = out.new_empty(max(int(heuristic.workspaceSize), 256), dtype=torch.uint8)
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
            ctypes.byref(heuristic.algo),
            workspace.data_ptr(),
            workspace.numel(),
            torch.cuda.current_stream().cuda_stream,
        ),
        "B200-style contraction",
    )
    return True
