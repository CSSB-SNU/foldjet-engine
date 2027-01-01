"""The pair-track glue of the RFD4-Proteina native sampler's step on the GPU (``step_glue.cu``): see the file header.

``pair_init`` / ``recycle_norm`` / ``recycle_add`` replace, over the [B, N, N, D] pair tensor, the chains PyTorch runs under bf16 autocast
as five and three elementwise / norm launches (``reference_*`` below are those statements: the fallback and the test's baseline)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch
import torch.nn.functional as F

_dir = Path(__file__).parent


_ARCH = {"sm90": "90a", "sm86": "86"}


def _default_arch() -> str:
    from foldjet_engine.kernels._sm120 import building_sm86

    return "sm86" if building_sm86() else "sm90"


@functools.lru_cache(maxsize=None)
def _ext_for(arch: str):
    from foldjet_engine.kernels._nvcc import ensure_cuda_home, expand_flags, gencodes, host_flags, load_extension

    ensure_cuda_home()
    return load_extension(name=f"rfd4_step_glue_{arch}", sources=[str(_dir / "step_glue.cu")], verbose=False,
                          extra_cuda_cflags=expand_flags([*host_flags(), "-std=c++17", "-O3", *gencodes(_ARCH[arch]), "-fmad=false",
                                                          "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                                                          "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-lineinfo"]),
                          extra_cflags=["-std=c++17", "-O3"])


def ext(arch: str | None = None):
    return _ext_for(_default_arch() if arch is None else arch)


def serves(x: torch.Tensor, w: torch.Tensor) -> bool:
    """x bf16 [..., D] contiguous on H100 / sm_86 (D a multiple of 8, at most 4096), w bf16 [D]."""
    return (x.is_cuda and torch.cuda.get_device_capability(x.device) in ((9, 0), (8, 6)) and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
            and x.is_contiguous() and w.is_contiguous() and x.shape[-1] % 8 == 0 and x.shape[-1] <= 4096 and w.numel() == x.shape[-1])


def pair_init(x: torch.Tensor, w: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, out: torch.Tensor, *, state: bool, eps: float = 1e-5
              ) -> torch.Tensor | None:
    """``rms_norm(x, w) * gamma[:, :, None] + beta[:, :, None]`` (x [B, N, N, D] bf16, gamma / beta [B, N, D] bf16) written once into the bf16
    ``out`` (the trunk graph's pair input, contiguous [B, N, N, D]); with ``state`` also returned as an fp32 tensor (what the recycles add
    to). One rounding of the fp32 result to each output."""
    x2 = x.view(-1, x.shape[-1])
    o32 = torch.empty(x2.shape, device=x.device, dtype=torch.float32) if state else x2.new_empty((0,), dtype=torch.float32)
    ext().rms_mod(x2, w, gamma.contiguous(), beta.contiguous(), out.view(-1, x.shape[-1]), o32, x.shape[2], float(eps))
    return o32.view(x.shape) if state else None


def recycle_norm(x: torch.Tensor, w: torch.Tensor, *, eps: float = 1e-5) -> torch.Tensor:
    """``rms_norm(x, w)`` of a bf16 [..., D] tensor as bf16 (the input of the recycle projection's GEMM), one rounding."""
    x2 = x.view(-1, x.shape[-1])
    out = torch.empty_like(x2)
    ext().rms_mod(x2, w, x2.new_empty((0,)), x2.new_empty((0,)), out, x2.new_empty((0,), dtype=torch.float32), 1, float(eps))
    return out.view(x.shape)


def recycle_add(state: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """``out = bf16(state + y)`` (state fp32, y bf16, out the trunk graph's bf16 pair input), one rounding."""
    ext().add_cast(state, y, out)


# the statements PyTorch runs (bf16 autocast): the fallback and the baseline of the tests
def reference_pair_init(x, w, gamma, beta, *, eps: float = 1e-5):
    z = F.rms_norm(x, (x.shape[-1],), w, eps)
    return z * gamma[:, :, None, :] + beta[:, :, None, :]


def reference_recycle_norm(x, w, *, eps: float = 1e-5):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


# ---------------------------------------------------------------------------------------------------------------------------------
# the statements of the step outside the trunk graph (one launch before it, one after it)
def serves_step(x_ca: torch.Tensor, x_ll: torch.Tensor, seq: torch.Tensor, cond: torch.Tensor, pair: torch.Tensor) -> bool:
    """H100 / sm_86; x_ca fp32 [1, L, 3], x_ll fp32 [1, L, 32] (contiguous); the bf16 feature buffers' widths: seq >= 35, cond >= 512, pair >= 30."""
    return (x_ca.is_cuda and torch.cuda.get_device_capability(x_ca.device) in ((9, 0), (8, 6)) and x_ca.dtype == x_ll.dtype == torch.float32
            and x_ca.is_contiguous() and x_ll.is_contiguous() and x_ca.shape[0] == 1 and seq.dtype == cond.dtype == pair.dtype == torch.bfloat16
            and seq.shape[-1] >= 35 and cond.shape[-1] >= 512 and pair.shape[-1] >= 30
            and seq.is_contiguous() and cond.is_contiguous() and pair.is_contiguous())


def step_pre(ts: torch.Tensor, step: int, x_ca: torch.Tensor, x_ll: torch.Tensor, seq: torch.Tensor, cond: torch.Tensor, pair: torch.Tensor
             ) -> torch.Tensor:
    """Writes the sampler step's input features in place and returns ``t512`` = ``cat([t_emb, t_emb])`` bf16 [1, L, 512]: the time embedding
    of ``ts[step]`` into ``cond[..., :512]`` (twice 256), ``x_ca`` / ``x_ll`` into ``seq[..., :35]``, the 30 pair-distance features into
    ``pair[..., :30]``.  The other columns are left alone (the buffers are zeroed once by the caller): each value is rounded once to bf16."""
    t512 = torch.empty((1, x_ca.shape[1], 512), device=x_ca.device, dtype=torch.bfloat16)
    ext().step_pre(ts, int(step), x_ca, x_ll, seq, cond, t512, pair)
    return t512


def step_post(ts: torch.Tensor, step: int, x_ca: torch.Tensor, x_ll: torch.Tensor, v_ca: torch.Tensor, v_ll: torch.Tensor, emit: torch.Tensor,
              binder_len: int) -> None:
    """The Euler update in place: ``x += emit (v dt)`` (dt = ts[step + 1] - ts[step]), then the designed tokens are centred on their mean."""
    ext().step_post(ts, int(step), x_ca, x_ll, v_ca.contiguous(), v_ll.contiguous(), emit, int(binder_len))


def reference_step_pre(ts, step, x_ca, x_ll, dim: int = 256):
    """The sampler's PyTorch statements: (t_emb bf16 [1, L, 256], seq head [1, L, 35] bf16, rbf [1, L, L, 30] bf16)."""
    import math

    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=ts.device, dtype=torch.float32) / max(half - 1, 1))
    args = ts[step].expand(1, x_ca.shape[1]).float().unsqueeze(-1) * freqs
    t_emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1).to(torch.bfloat16)
    diff = x_ca[:, :, None, :] - x_ca[:, None, :, :]
    dist = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
    centers = torch.linspace(0.1, 3.0, 30, device=x_ca.device, dtype=x_ca.dtype)
    rbf = torch.exp(-0.5 * ((dist - centers) / ((3.0 - 0.1) / 29)) ** 2).to(torch.bfloat16)
    return t_emb, torch.cat([x_ca.to(torch.bfloat16), x_ll.to(torch.bfloat16)], dim=-1), rbf


def reference_step_post(ts, step, x_ca, x_ll, v_ca, v_ll, emit, binder_len):
    dt = ts[step + 1] - ts[step]
    x_ca = x_ca + emit * (v_ca.float() * dt)
    b_mean = (x_ca * emit).sum(dim=1, keepdim=True) / max(binder_len, 1)
    return torch.where(emit > 0.5, x_ca - b_mean, x_ca), x_ll + emit * (v_ll.float() * dt)
