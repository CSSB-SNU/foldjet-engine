"""BoltzGen's token-distance encoder (``DistanceTokenEncoder``): per backbone atom, a pair feature from the atom-to-atom distance.

::

    d[a, i, j] = |r[a, i] - r[a, j]|                                  a = 0..3 (the four backbone atoms of a token)
    x[a, i, j] = [gauss_k(d) (k < n_gauss) | d | rpe[i, j]]            n_gauss + 1 + d_rpe channels
    u[a, i, j] = W_3 (silu(W_1 LN(x)) * (W_2 LN(x)))                   no biases, LN affine
    out[i, j, c * 4 + a] = u[a, i, j, c]                               [B, N, N, 4 * d_out]

``rpe`` (the relative-position encoding) is the same for the four atoms. ``"pytorch"`` is upstream's statements (the concatenation, the
LayerNorm, two GEMMs on the 161-channel rows of every atom). ``"cuda"`` (H100) never builds them: the LayerNorm is folded into the first
projection (``W LN(x) = (W' x - mu W' 1) / sigma + W beta`` with ``W' = W diag(gamma)``), so the rpe part of ``W_1 | W_2`` (the 128 of 161
channels) is ONE GEMM per pair shared by the four atoms, the Gaussians and the distance (33 channels) one small GEMM per atom, and the
row statistics are the sums of the rpe part (shared) and of the 33 distance channels. fp32 statistics and fp32 GEMMs (TF32 where torch
allows it): the module's reference is fp32 as well. The backward is autograd's over those ops.
"""

from typing import ClassVar

import torch
import torch.nn.functional as F

from foldjet_engine.kernels import _capture
from foldjet_engine.modules.norm import LayerNorm
from foldjet_engine.modules.primitives import BackendModule, Linear, random_input

#: Gaussian smearing range of upstream's encoder (``GaussianSmearing(start=0, stop=2)``).
GAUSS_START, GAUSS_STOP = 0.0, 2.0


class TokenDistanceEncoder(BackendModule):
    """See the module docstring. ``forward(coords [B, 4, N, 3], rpe [B, N, N, d_rpe])`` -> ``[B, N, N, 4 * d_out]``."""

    # history: docs/version_history/modules.token_distance.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backend_versions: ClassVar[dict[str, int]] = {"cuda:h100_sm90": 1}

    backends = ("pytorch", "cuda")

    def __init__(self, d_rpe: int = 128, n_gauss: int = 32, d_hidden: int = 128, d_out: int = 128, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.d_rpe, self.n_gauss, self.d_hidden, self.d_out = d_rpe, n_gauss, d_hidden, d_out
        d_in = n_gauss + 1 + d_rpe
        self.ln_in = LayerNorm(d_in, eps=1e-5)
        self.expand_a = Linear(d_in, d_hidden, bias=False, init="default")
        self.expand_b = Linear(d_in, d_hidden, bias=False, init="default")
        self.squeeze = Linear(d_hidden, d_out, bias=False, init="default")
        offset = torch.linspace(GAUSS_START, GAUSS_STOP, n_gauss)
        self.coeff = -0.5 / (float(offset[1] - offset[0])) ** 2
        self.register_buffer("offset", offset, persistent=False)
        self.set_backend(backend)

    @staticmethod
    def _distances(coords: torch.Tensor) -> torch.Tensor:
        """``[B, 4, N, N]`` atom-to-atom distances (upstream: ``(r_i - r_j).norm``)."""
        return (coords.unsqueeze(-2) - coords.unsqueeze(-3)).norm(dim=-1)

    def _gauss(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.coeff * (d.unsqueeze(-1) - self.offset.to(d.dtype)).pow(2))

    def _forward_pytorch(self, coords: torch.Tensor, rpe: torch.Tensor) -> torch.Tensor:
        """Upstream's statements, in at least fp32."""
        coords, rpe = coords.float(), rpe.float()
        B, N = rpe.shape[:2]
        d = self._distances(coords).unsqueeze(-1)  # [B, 4, N, N, 1]
        x = torch.cat([self._gauss(d.squeeze(-1)), d, rpe.unsqueeze(1).expand(-1, 4, -1, -1, -1)], dim=-1)
        x = self.ln_in(x)
        h = F.silu(F.linear(x, self.expand_a.weight)) * F.linear(x, self.expand_b.weight)
        u = F.linear(h, self.squeeze.weight)  # [B, 4, N, N, d_out]
        return u.permute(0, 2, 3, 4, 1).reshape(B, N, N, -1)

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        return {
            "coords": random_input((samples, 4, length, 3), dtype=dtype, device=device, generator=generator) * 8,
            "rpe": random_input((samples, length, length, self.d_rpe), dtype=dtype, device=device, generator=generator),
        }

    # ------------------------------------------------------------------------------------------------------------------ cuda
    def _supports_cuda(self, coords: torch.Tensor, rpe: torch.Tensor) -> str | None:
        if not rpe.is_cuda:
            return "the cuda backend runs on CUDA tensors"
        if torch.cuda.get_device_capability(rpe.device) not in ((9, 0), (8, 6)):
            return "the cuda backend supports H100 (sm_90a) and RTX A5000 / A6000 (sm_86)"
        if coords.dim() != 4 or coords.shape[1] != 4 or coords.shape[-1] != 3:
            return f"coords must be [B, 4, N, 3], got {tuple(coords.shape)}"
        if rpe.dim() != 4 or rpe.shape[-1] != self.d_rpe:
            return f"rpe must be [B, N, N, {self.d_rpe}], got {tuple(rpe.shape)}"
        return None

    def _folded_weights(self):
        K = self.n_gauss + 1

        def build():
            gamma, beta = self.ln_in.weight.float(), self.ln_in.bias.float()
            w12 = torch.cat([self.expand_a.weight, self.expand_b.weight], 0).float()  # [2H, d_in]
            wp = w12 * gamma  # W' = W diag(gamma)
            return (
                wp[:, K:].contiguous(),
                wp[:, :K].contiguous(),
                wp.sum(-1).contiguous(),
                (w12 @ beta).contiguous(),
                self.squeeze.weight.float().contiguous(),
            )

        return _capture.param_forms(
            "token_distance_folded_weights",
            [self.ln_in.weight, self.ln_in.bias, self.expand_a.weight, self.expand_b.weight, self.squeeze.weight],
            build,
            capture_reads_eager=True,
        )

    def _forward_cuda(self, coords: torch.Tensor, rpe: torch.Tensor) -> torch.Tensor:
        coords, rpe = coords.float(), rpe.float()
        B, N = rpe.shape[:2]
        K, R, H = self.n_gauss + 1, self.d_rpe, self.d_hidden
        d_in = K + R
        if not torch.is_grad_enabled() and self.n_gauss <= 128 and H <= 512:
            from foldjet_engine.kernels.token_distance_triton import (
                affine_swiglu_triton,
                dist_gauss_stats_triton,
                rpe_stats_triton,
            )

            wp_r, wp_g, col, const, w_sq = self._folded_weights()
            a_r = F.linear(rpe, wp_r)  # [B, N, N, 2H]
            rpe_s1, rpe_s2 = rpe_stats_triton(rpe)
            g, mu, rstd = dist_gauss_stats_triton(coords, self.offset.float(), rpe_s1, rpe_s2, self.coeff, d_in, self.ln_in.eps)
            a_g = F.linear(g, wp_g)  # [B, 4, N, N, 2H]
            h = affine_swiglu_triton(a_g, a_r, mu, rstd, col, const)  # [B, 4, N, N, H]
            u = F.linear(h, w_sq)  # [B, 4, N, N, d_out]
            return u.permute(0, 2, 3, 4, 1).reshape(B, N, N, -1)
        gamma, beta = self.ln_in.weight.float(), self.ln_in.bias.float()
        w12 = torch.cat([self.expand_a.weight, self.expand_b.weight], 0).float()  # [2H, d_in]
        wp = w12 * gamma  # W' = W diag(gamma)
        col = wp.sum(-1)  # W' 1
        const = w12 @ beta  # W beta
        # the rpe channels, once per pair
        a_r = F.linear(rpe, wp[:, K:])  # [B, N, N, 2H]
        # the 33 distance channels, per atom
        d = self._distances(coords)  # [B, 4, N, N]
        g = torch.cat([self._gauss(d), d.unsqueeze(-1)], dim=-1)  # [B, 4, N, N, K]
        a_g = F.linear(g, wp[:, :K])  # [B, 4, N, N, 2H]
        # row statistics of the virtual concatenation
        s1 = g.sum(-1) + rpe.sum(-1).unsqueeze(1)
        mu = s1 / d_in
        s2 = g.pow(2).sum(-1) + rpe.pow(2).sum(-1).unsqueeze(1)
        var = (s2 / d_in - mu * mu).clamp_min(0)
        rstd = torch.rsqrt(var + self.ln_in.eps)
        pre = (a_g + a_r.unsqueeze(1) - mu.unsqueeze(-1) * col) * rstd.unsqueeze(-1) + const
        h = F.silu(pre[..., :H]) * pre[..., H:]
        u = F.linear(h, self.squeeze.weight.float())
        return u.permute(0, 2, 3, 4, 1).reshape(B, N, N, -1)
