"""The geometry features of Genie 3's pair input: Frenet frames of the noisy Calpha trace, their unit quaternions, the pairwise quaternion and the distance bins, in two kernels.

For positions ``xl`` ``[B, N, 3]``, the neighbours' indices of every token and its mask ``m``::

    T = normalize(c - left),  B = normalize((c - left) x (c - right)),  N = normalize(T x B)      R = [T B N] * m,   t = xl * m
    q = quaternion(R)  (Shepperd's branch on the largest of the four candidates, w >= 0)
    quat[i, j] = conj(q_j) q_i  (w >= 0),   bins[i, j] = the distance bin centre (lo + k size) nearest to sqrt(1e-10 + |t_i - t_j|^2)

:func:`pair_geometry` returns ``(R, t, bins, quat)``; ``bins`` is int64 ``[B, N, N]`` and ``quat`` fp32 ``[B, N, N, 4]`` (:class:`TemplatePairInput`'s inputs). The statements it replaces are
about 110 launches. Inference only (no backward). fp32 in the order of the statements; ``bins`` is a discrete function of a distance and can differ from the reference's only where a
distance sits within an ulp of a bin midpoint.
"""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn.functional as F

from foldjet_engine.modules.primitives import BackendModule, random_input


def _rot_to_quat(r: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = r[..., 0, 0], r[..., 0, 1], r[..., 0, 2]
    m10, m11, m12 = r[..., 1, 0], r[..., 1, 1], r[..., 1, 2]
    m20, m21, m22 = r[..., 2, 0], r[..., 2, 1], r[..., 2, 2]
    qw, qx, qy, qz = 1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22
    cand = torch.stack(
        [
            torch.stack([qw, m21 - m12, m02 - m20, m10 - m01], -1),
            torch.stack([m21 - m12, qx, m01 + m10, m02 + m20], -1),
            torch.stack([m02 - m20, m01 + m10, qy, m12 + m21], -1),
            torch.stack([m10 - m01, m02 + m20, m12 + m21, qz], -1),
        ],
        dim=-2,
    )
    pick = torch.stack([qw, qx, qy, qz], -1).argmax(-1)
    q = F.normalize(cand.gather(-2, pick[..., None, None].expand(*pick.shape, 1, 4)).squeeze(-2), dim=-1)
    return torch.where(q[..., :1] < 0, -q, q)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw],
        dim=-1,
    )


def _reference(xl, frame_c, frame_l, frame_r, tmask, lo: float, hi: float, n_bins: int):
    gather = lambda idx: torch.gather(xl, 1, idx[..., None].expand(-1, -1, 3))
    c, left, right = gather(frame_c), gather(frame_l), gather(frame_r)
    cl, cr = c - left, c - right
    t = F.normalize(cl, dim=-1)
    b = F.normalize(torch.linalg.cross(cl, cr), dim=-1)
    n = F.normalize(torch.linalg.cross(t, b), dim=-1)
    m = tmask.to(xl.dtype)
    rots = torch.stack([t, b, n], dim=-1) * m[..., None, None]
    trans = xl * m[..., None]
    q = _rot_to_quat(rots)
    qi, qj = q[:, :, None], q[:, None, :]
    conj = torch.cat([qj[..., :1], -qj[..., 1:]], -1)
    p = _quat_mul(conj, qi)
    quat = torch.where(p[..., :1] < 0, -p, p)
    diff = trans[:, :, None, :] - trans[:, None, :, :]
    d = (1e-10 + diff.square().sum(-1)) ** 0.5
    size = (hi - lo) / (n_bins - 1)
    centres = lo + torch.arange(n_bins, device=d.device) * size
    below = ((d - lo) / size).floor().clamp(0, n_bins - 2).long()
    bins = below + ((d - centres[below + 1]).abs() < (d - centres[below]).abs()).long()
    return rots, trans, bins, quat


def _reason(xl, frame_c, frame_l, frame_r, tmask) -> str | None:
    if not xl.is_cuda:
        return "CUDA tensors only"
    if xl.dtype != torch.float32 or tmask.dtype != torch.float32 or any(t.dtype != torch.int64 for t in (frame_c, frame_l, frame_r)):
        return "fp32 positions / mask and int64 frame indices expected"
    if torch.is_grad_enabled() and xl.requires_grad:
        return "inference only (no backward)"
    if xl.dim() != 3 or xl.shape[-1] != 3 or frame_c.shape != xl.shape[:2] or tmask.shape != xl.shape[:2]:
        return f"xl {tuple(xl.shape)}: [B, N, 3] with [B, N] indices and mask expected"
    return None


class PairGeometry(BackendModule):
    """:func:`pair_geometry` as a module (no parameters): ``forward(xl, frame_c, frame_l, frame_r, tmask)`` -> ``(rots, trans, bins, quat)``."""

    # history: docs/version_history/modules.pair_geometry.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backends = ("pytorch", "cuda")
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 1, "cuda:a5000_sm86": 1, "cuda:a6000_sm86": 1}

    def __init__(self, lo: float = 0.0, hi: float = 32.0, n_bins: int = 65, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.lo, self.hi, self.n_bins = lo, hi, n_bins
        self.set_backend(backend)

    def _forward_pytorch(self, xl, frame_c, frame_l, frame_r, tmask):
        return _reference(xl, frame_c, frame_l, frame_r, tmask, self.lo, self.hi, self.n_bins)

    def _supports_cuda(self, xl, frame_c, frame_l, frame_r, tmask) -> str | None:
        return _reason(xl, frame_c, frame_l, frame_r, tmask)

    def _forward_cuda(self, xl, frame_c, frame_l, frame_r, tmask):
        from foldjet_engine.kernels.pair_geometry import cuda as K

        c = lambda t: t.contiguous()
        rots, trans, bins, quat = K.forward(c(xl), c(frame_c), c(frame_l), c(frame_r), c(tmask), self.lo, (self.hi - self.lo) / (self.n_bins - 1), self.n_bins)
        return rots, trans, bins, quat

    def extra_repr(self) -> str:
        return f"lo={self.lo}, hi={self.hi}, n_bins={self.n_bins}, {super().extra_repr()}"

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        i = torch.arange(length, device=device)
        left, right = (i - 1).clamp(min=0), (i + 1).clamp(max=length - 1)
        idx = lambda t: t[None].expand(samples, -1).contiguous()
        xl = torch.cumsum(random_input((samples, length, 3), dtype=torch.float32, device=device, generator=generator), dim=1) * 1.5  # a random walk of ~3.8 A steps
        mask = torch.ones(samples, length, device=device)
        mask[:, -max(1, length // 8) :] = 0.0
        return {"xl": xl, "frame_c": idx(i), "frame_l": idx(left), "frame_r": idx(right), "tmask": mask}


def pair_geometry(xl, frame_c, frame_l, frame_r, tmask, lo: float = 0.0, hi: float = 32.0, n_bins: int = 65, backend: str = "pytorch"):
    """``(rots, trans, bins, quat)``; ``backend`` ``"pytorch"`` (the reference) or ``"cuda"``."""
    return PairGeometry(lo, hi, n_bins, backend=backend)(xl, frame_c, frame_l, frame_r, tmask)


__all__ = ["PairGeometry", "pair_geometry"]
