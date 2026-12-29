"""Hand-CUDA sm_90a AlphaFold 2 pair transition (``modules.TransitionAF2``, ``Transition(model="af2")``):

    y = x + (relu(LN(x) W1^T + b1) W2^T + b2)

-- one expand projection with a bias and a plain ReLU, not the engine ``Transition``'s two bias-free projections and SiLU gate, so the
``kernels/transition/cuda`` SwiGLU builds cannot serve it.  bf16 activations; parameters bf16 or fp32 masters (cast inside, their
gradients fp32).  Widths: ``D`` a multiple of 64 up to 1024 and a hidden width a multiple of 64 -- the AlphaFold-Multimer v3 pair rows
are (D 128, n 4) in the evoformer and the extra-MSA stack and (D 64, n 2) in the template pair stack; any row count (the tail of the
last 128-row tile is zero-filled by TMA on the way in and clipped on the way out).

``residual=False`` returns the update ``af2_transition(x)`` instead of ``x + af2_transition(x)``: the squeeze drops the residual add
(``squeeze_bias``, the ``A_BIAS`` epilogue) and the LayerNorm backward drops its ``+ dy`` term (``ln_bwd_update``).  The pair stream of
an AlphaFold 2 trunk is a residual stream, so writing ``x + update`` back as bf16 resolves the update only to ``ulp(|x|)``; a caller
that holds the stream in fp32 wants the update, rounded once to its own magnitude.  ``residual=True`` runs exactly the kernels it ran
before the flag existed -- a different instantiation and a different ``__global__`` serve the new path.

Forward: ``ln_fwd`` (shared with the generic Transition: xn and, when training, the statistics) -> ``expand_relu`` (wgmma GEMM, bias and
ReLU in the epilogue, h [M, HID]) -> ``squeeze_res`` (wgmma GEMM, bias and residual in the epilogue).  Backward: ``gate_relu``
(dh = dy W2 with the ReLU mask read off the saved h, one pass -> dpre [M, HID], and db1's per-CTA column partials in the same
epilogue) -> ``dxn_gemm`` -> ``ln_bwd`` (+ residual, per-CTA dgamma / dbeta partials); dW1 / dW2 are cuBLAS GEMMs with fp32 output,
db1 the ``bias_grad_reduce`` of the gate's partials and db2 the ``bias_grad`` column sum of dy.  Sources in
``af2_sm90a/`` (``af2_90.cuh`` the kernels, ``bind.cu`` the bindings); the GEMM skeleton is the generic Transition's
(``generic_sm90a/tr90.cuh``), which this build includes for the LayerNorm row kernels too.

``supported()`` is the whole gate.  Every launch has a fake, so the module traces under ``torch.compile``.
"""
# history: docs/version_history/kernels.transition.cuda.af2_sm90a.md

import functools
from pathlib import Path

import torch

from ..._compile import opaque
from ..._nvcc import build_failed, ensure_cuda_home, gencodes, host_flags, load_extension

_dir = Path(__file__).parent / "af2_sm90a"
_REVISION = "v1"
MAX_D = 1024


@functools.lru_cache(maxsize=1)
def _ext():
    ensure_cuda_home()
    return load_extension(
        name=f"transition_af2_sm90a_{_REVISION}",
        sources=[str(_dir / "bind.cu")],
        extra_cuda_cflags=[
            *host_flags(),
            "-std=c++17",
            "-O3",
            *gencodes("90a"),
            f"-I{_dir.parent / 'anthropic_v5'}",
            f"-I{_dir.parent / 'generic_sm90a'}",
            f"-I{_dir}",
            "--expt-relaxed-constexpr",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
        ],
        extra_cflags=["-std=c++17"],
        verbose=False,
    )


@functools.lru_cache(maxsize=8)
def _is_hopper(index: int) -> bool:
    return torch.cuda.get_device_capability(index) == (9, 0)


def _is_fake(*tensors) -> bool:
    from torch._subclasses.fake_tensor import FakeTensor

    return any(isinstance(t, FakeTensor) for t in tensors)


def supported(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> bool:
    """sm_90, bf16 activations, D a multiple of 64 up to 1024, hidden width a multiple of 64, weights bf16 or fp32 (cast to bf16
    inside; the weight gradients come back in the parameters' own dtype).  Any row count."""
    if not x.is_cuda or x.dtype is not torch.bfloat16 or x.numel() == 0:
        return False
    if any(w.dtype not in (torch.bfloat16, torch.float32) for w in (w1, w2)):
        return False
    if not _is_hopper(x.device.index if x.device.index is not None else torch.cuda.current_device()):
        return False
    d = x.shape[-1]
    if d % 64 != 0 or d > MAX_D:
        return False
    hid = w1.shape[0]
    return hid % 64 == 0 and tuple(w1.shape) == (hid, d) and tuple(w2.shape) == (d, hid)


def available(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> bool:
    """``supported()`` plus a successful build (cached).  A build / load failure raises ``_nvcc.KernelBuildError`` (never a
    fallback)."""
    if not supported(x, w1, w2):
        return False
    if torch.compiler.is_compiling() or _is_fake(x, w1, w2):
        return True
    try:
        _ext()
    except Exception as exc:  # a build / load failure is an error, never a fallback
        build_failed("af2 sm90a Transition", exc)
        return False  # reached only while planning (build_failed returns there)
    return True


def _kernel_weights(x: torch.Tensor, *ws: torch.Tensor) -> list[torch.Tensor]:
    """The matrices as the kernels read them (bf16, contiguous): an fp32 master is cast here."""
    return [(w.to(x.dtype) if w.dtype != x.dtype else w).contiguous() for w in ws]


_SIDE_STREAMS: dict = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    key = (device.type, device.index if device.index is not None else torch.cuda.current_device())
    st = _SIDE_STREAMS.get(key)
    if st is None:
        st = _SIDE_STREAMS[key] = torch.cuda.Stream(device=device)
    return st


def _bias(b: torch.Tensor) -> torch.Tensor:
    """The kernels read a bias in fp32, as they read the LayerNorm affine (the reference casts it to the activation dtype; fp32 is the
    same value, unrounded)."""
    return b.float().contiguous()


def _fwd_launch_fake(x, gamma, beta, w1, b1, w2, b2, eps, save, residual=True):
    rows = x.shape[0] if save else 1
    f32 = dict(dtype=torch.float32, device=x.device)
    return (
        torch.empty_like(x),
        torch.empty_like(x),
        torch.empty((rows,), **f32),
        torch.empty((rows,), **f32),
        torch.empty((x.shape[0], w1.shape[0]), dtype=x.dtype, device=x.device) if save else x.new_empty((1, 1)),
    )


@opaque(fake=_fwd_launch_fake, name="transition_af2_fwd_sm90a")
def _fwd_launch(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float,
    save: bool,
    residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [M, D]; returns (out, xn, rstd, c1, h).  ``out`` is ``x + transition(x)``, or the update ``transition(x)`` alone when
    ``residual`` is False -- the squeeze's own epilogue either way, so the bias lands on the fp32 accumulator and the result is
    rounded once.  rstd / c1 are 1-element placeholders and h is not kept unless ``save`` (training: h carries the ReLU mask and is
    the dW2 operand)."""
    if _is_fake(x, w1):
        return _fwd_launch_fake(x, gamma, beta, w1, b1, w2, b2, eps, save, residual)
    ext = _ext()
    xn, rstd, c1 = ext.ln_fwd(x, gamma, beta, float(eps), bool(save))
    h = ext.expand_relu(xn, w1, b1)
    out = ext.squeeze_res(h, w2, b2, x) if residual else ext.squeeze_bias(h, w2, b2)
    return out, xn, rstd, c1, (h if save else x.new_empty((1, 1)))


def _bwd_launch_fake(dy, x, xn, rstd, c1, h, gamma, w1, w2, dw_fp32=False, residual=True, wgrad=True):
    wdt = torch.float32 if dw_fp32 else w1.dtype
    f32 = dict(dtype=torch.float32, device=x.device)
    if not wgrad:
        return (torch.empty_like(x), *(x.new_empty(0) for _ in range(6)))
    return (
        torch.empty_like(x),
        torch.empty_like(gamma),
        torch.empty_like(gamma),
        torch.empty(w1.shape, dtype=wdt, device=w1.device),
        torch.empty((w1.shape[0],), **f32),
        torch.empty(w2.shape, dtype=wdt, device=w2.device),
        torch.empty((w2.shape[0],), **f32),
    )


@opaque(fake=_bwd_launch_fake, name="transition_af2_bwd_sm90a")
def _bwd_launch(
    dy: torch.Tensor,
    x: torch.Tensor,
    xn: torch.Tensor,
    rstd: torch.Tensor,
    c1: torch.Tensor,
    h: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    dw_fp32: bool = False,
    residual: bool = True,
    wgrad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (dx, dgamma, dbeta, dW1, db1, dW2, db2).  ``dx`` carries the residual branch when ``residual``; without it the forward
    returned the update alone, so ``dx`` is the LayerNorm backward's own term and the caller adds the cotangent on its side.  The
    matrix gradients come out of cuBLAS (fp32 accumulation, one rounding to the parameter dtype), the bias gradients out of the
    fixed-order column sums.  ``wgrad=False``: no parameter gradient is asked (a design run descends the input only): the second-stream
    branch is not issued and every parameter gradient comes back empty."""
    if _is_fake(dy, x):
        return _bwd_launch_fake(dy, x, xn, rstd, c1, h, gamma, w1, w2, dw_fp32, residual, wgrad)
    ext = _ext()
    if not wgrad:
        dpre, _ = ext.gate_relu(dy, w2, h)
        dxn = ext.dxn_gemm(dpre, w1)
        del dpre
        dx, _g, _b = ext.ln_bwd(dxn, x, dy, rstd, c1, gamma) if residual else ext.ln_bwd_update(dxn, x, rstd, c1, gamma)
        return (dx, *(x.new_empty(0) for _ in range(6)))
    # (dy W2) * (h > 0) with the ReLU mask off the saved h, and db1's per-CTA column partials in the same epilogue: dpre is written
    # once and read once (by the dW1 GEMM), not three times.
    dpre, db1_part = ext.gate_relu(dy, w2, h)
    # The parameter gradients run on a second stream next to the dxn -> ln_bwd chain that dx needs: two K-heavy cuBLAS GEMMs over the
    # rows, one column sum and the partial reduce, all of which leave the SMs half idle on their own.  Inside a CUDA graph this is a
    # parallel branch; the kernels and their inputs are the same, so the values are bit-identical either way.
    side = _side_stream(dy.device)
    side.wait_stream(torch.cuda.current_stream())
    for t in (dy, h, dpre, xn, db1_part):
        t.record_stream(side)  # the allocator must not hand these out again while the branch reads them
    with torch.cuda.stream(side):
        dw2 = torch.mm(dy.t(), h, out_dtype=torch.float32) if dw_fp32 else torch.mm(dy.t(), h)  # [D, HID]
        db2 = ext.bias_grad(dy)
        dw1 = torch.mm(dpre.t(), xn, out_dtype=torch.float32) if dw_fp32 else torch.mm(dpre.t(), xn)  # [HID, D]
        db1 = ext.bias_grad_reduce(db1_part)
    dxn = ext.dxn_gemm(dpre, w1)
    del dpre
    dx, dgam, dbeta = ext.ln_bwd(dxn, x, dy, rstd, c1, gamma) if residual else ext.ln_bwd_update(dxn, x, rstd, c1, gamma)
    torch.cuda.current_stream().wait_stream(side)  # join: the parameter gradients are ready
    return dx, dgam, dbeta, dw1, db1, dw2, db2


class _AF2TransitionSM90A(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, w1, b1, w2, b2, eps, residual=True):
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).contiguous()
        gf, bf = gamma.float().contiguous(), beta.float().contiguous()
        ctx.param_dtypes = (gamma.dtype, beta.dtype, w1.dtype, b1.dtype, w2.dtype, b2.dtype)
        masters = (w1, b1, w2, b2)  # saved too: an in-place update of a parameter before backward must raise, as for any autograd op
        kw1, kw2 = _kernel_weights(flat, w1, w2)
        kb1, kb2 = _bias(b1), _bias(b2)
        out, xn, rstd, c1, h = _fwd_launch(flat, gf, bf, kw1, kb1, kw2, kb2, float(eps), True, bool(residual))
        ctx.save_for_backward(flat, xn, rstd, c1, h, gf, kw1, kw2, *masters)
        ctx.shape = shape
        ctx.residual = bool(residual)
        return out.reshape(shape)

    @staticmethod
    def backward(ctx, dy):
        flat, xn, rstd, c1, h, gf, kw1, kw2, *_masters = ctx.saved_tensors
        gdt, bdt, w1dt, b1dt, w2dt, b2dt = ctx.param_dtypes
        dx, dgam, dbeta, dw1, db1, dw2, db2 = _bwd_launch(
            dy.reshape(-1, dy.shape[-1]).contiguous(),
            flat,
            xn,
            rstd,
            c1,
            h,
            gf,
            kw1,
            kw2,
            w1dt is torch.float32 and flat.dtype is torch.bfloat16,
            ctx.residual,
            any(ctx.needs_input_grad[1:7]),
        )
        if not any(ctx.needs_input_grad[1:7]):
            return (dx.reshape(ctx.shape), None, None, None, None, None, None, None, None)
        return (
            dx.reshape(ctx.shape),
            dgam.to(gdt),
            dbeta.to(bdt),
            dw1.to(w1dt),
            db1.to(b1dt),
            dw2.to(w2dt),
            db2.to(b2dt),
            None,
            None,
        )


def transition_af2_sm90a(x, gamma, beta, w1, b1, w2, b2, eps, residual=True):
    """Module-facing entry: ``x + af2_transition(x)``, or ``af2_transition(x)`` alone with ``residual=False``.  Call ``supported()`` /
    ``available()`` first.  Inference (grad off, or nothing requiring grad) runs the forward without the saves."""
    params = (gamma, beta, w1, b1, w2, b2)
    if not (torch.is_grad_enabled() and any(t.requires_grad for t in (x, *params))):
        shape = x.shape
        from foldjet_engine.kernels import _capture

        # fp32 masters under bf16 activations: cast once per parameter version, not per call
        if all(w.dtype == x.dtype for w in (w1, w2)):
            kw = _kernel_weights(x, w1, w2)
        else:
            kw = _capture.param_forms(
                ("transition_af2_kernel_weights", x.dtype),
                (w1, w2),
                lambda: _kernel_weights(x, w1, w2),
                capture_reads_eager=True,
            )
        out, *_ = _fwd_launch(
            x.reshape(-1, shape[-1]).contiguous(),
            gamma.float().contiguous(),
            beta.float().contiguous(),
            kw[0],
            _bias(b1),
            kw[1],
            _bias(b2),
            float(eps),
            False,
            bool(residual),
        )
        return out.reshape(shape)
    return _AF2TransitionSM90A.apply(x, gamma, beta, w1, b1, w2, b2, eps, bool(residual))
