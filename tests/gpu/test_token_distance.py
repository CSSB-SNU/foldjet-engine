"""bgtrain2: ``TokenDistanceEncoder`` (BoltzGen's backbone-distance pair feature): both backends against an fp64 evaluation of upstream's
statements, output and gradients (relative-position input and every parameter)."""

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.modules.token_distance import TokenDistanceEncoder

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device")]


def _ref64(mod: TokenDistanceEncoder, coords: torch.Tensor, rpe: torch.Tensor) -> torch.Tensor:
    r = coords.double()
    d = (r.unsqueeze(-2) - r.unsqueeze(-3)).norm(dim=-1).unsqueeze(-1)
    gauss = torch.exp(mod.coeff * (d - mod.offset.double()).pow(2))
    x = torch.cat([gauss, d, rpe.double().unsqueeze(1).expand(-1, 4, -1, -1, -1)], dim=-1)
    x = F.layer_norm(x, (x.shape[-1],), mod.ln_in.weight.double(), mod.ln_in.bias.double(), 1e-5)
    h = F.silu(x @ mod.expand_a.weight.double().T) * (x @ mod.expand_b.weight.double().T)
    u = h @ mod.squeeze.weight.double().T
    return u.permute(0, 2, 3, 4, 1).reshape(rpe.shape[0], rpe.shape[1], rpe.shape[2], -1)


@pytest.mark.parametrize("backend", ["pytorch", "cuda"])
def test_against_fp64(backend: str) -> None:
    g = torch.Generator(device="cuda").manual_seed(0)
    mod = TokenDistanceEncoder(backend=backend).cuda().train()
    if mod.backend != backend:
        pytest.skip("no such backend on this card")
    with torch.no_grad():
        for p in mod.parameters():
            p.copy_(torch.randn(p.shape, device="cuda", generator=g) * (p.shape[-1] ** -0.5) if p.dim() > 1 else 1 + 0.1 * torch.randn(p.shape, device="cuda", generator=g))
    coords = torch.randn(1, 4, 96, 3, device="cuda", generator=g) * 10
    rpe0 = torch.randn(1, 96, 96, 128, device="cuda", generator=g)
    w = torch.randn(1, 96, 96, 512, device="cuda", generator=g)

    def run(fn):
        rpe = rpe0.clone().requires_grad_()
        for p in mod.parameters():
            p.grad = None
        y = fn(rpe)
        (y.double() * w.double()).sum().backward()
        return y.detach().double(), [rpe.grad.double(), *[p.grad.double() for p in mod.parameters()]]

    want_y, want_g = run(lambda r: _ref64(mod, coords, r))
    assert mod.unsupported(coords, rpe0) is None
    got_y, got_g = run(lambda r: mod(coords, r))
    rel = lambda a, b: ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()  # noqa: E731
    assert rel(got_y, want_y) < 5e-6
    for a, b in zip(got_g, want_g, strict=True):
        assert rel(a, b) < 5e-5
