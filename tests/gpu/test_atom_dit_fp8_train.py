"""H100 (sm_90a): opt-in FP8 E4M3/E5M2 training transport (`FJE_ATOM_DIT_FP8=1`, default OFF) vs FP64 oracle."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double(), b.double()
    den = b64.norm().item()
    return (a64 - b64).norm().item() / den if den > 1e-12 else (a64 - b64).norm().item()


@pytest.mark.parametrize(
    ("a", "n", "key_window", "shared", "up", "mask_tail", "seed"),
    [
        (48, 256, "pad", True, False, 0, 0),
        (8, 270, "slide", True, False, 20, 1),
        (4, 3100, "slide", True, False, 40, 2),
        (4, 256, "pad", False, False, 0, 3),
        (1, 270, "slide", False, False, 15, 4),
        (8, 256, "pad", True, True, 0, 5),
    ],
)
def test_atom_dit_fp8_train_fp64_oracle(
    a: int, n: int, key_window: str, shared: bool, up: bool, mask_tail: int, seed: int, monkeypatch
) -> None:
    _needs_h100()
    from foldjet_engine.modules.atom_dit import AtomDiTBoltz2, AtomDiTProtenix

    torch.manual_seed(seed)
    cls = AtomDiTBoltz2 if up else AtomDiTProtenix
    m_ref = cls(128, 128, 16, 4, 2, key_window=key_window, backend="pytorch").cuda().double().train()
    with torch.no_grad():
        for p in m_ref.parameters():
            p.copy_(torch.randn_like(p) * (p.shape[-1] ** -0.5) if p.dim() > 1 else 1.0 + 0.1 * torch.randn_like(p))
    m_cu = cls(128, 128, 16, 4, 2, key_window=key_window, backend="cuda").cuda().float().train()
    with torch.no_grad():
        for p_cu, p_ref in zip(m_cu.parameters(), m_ref.parameters(), strict=True):
            p_cu.copy_(p_ref.float())

    nwin = (n + 31) // 32
    s_bf = torch.randn(a, 1, n, 128, device="cuda", dtype=torch.bfloat16)
    c0_bf = torch.randn(1 if shared else a, 1, n, 128, device="cuda", dtype=torch.bfloat16)
    z_bf = torch.randn(1, nwin, 32, 128, 16, device="cuda", dtype=torch.bfloat16)
    dy_bf = torch.randn(a, 1, n, 128, device="cuda", dtype=torch.bfloat16)
    mask = None
    if mask_tail > 0:
        mask = torch.ones(1, n, dtype=torch.bool, device="cuda")
        mask[0, n - mask_tail :] = False

    s64 = s_bf.double().requires_grad_(True)
    c0_64 = c0_bf.double().requires_grad_(True)
    z64 = z_bf.double().requires_grad_(True)
    y64 = m_ref(s64, c0_64.expand(a, 1, n, 128) if shared else c0_64, z64, mask=mask)
    y64.backward(dy_bf.double())

    monkeypatch.setenv("FJE_ATOM_DIT_FP8", "1")
    s_cu = s_bf.clone().requires_grad_(True)
    c0_cu = c0_bf.clone().requires_grad_(True)
    z_cu = z_bf.clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_cu = m_cu(s_cu, c0_cu.expand(a, 1, n, 128) if shared else c0_cu, z_cu, mask=mask)
    y_cu.backward(dy_bf)

    assert torch.isfinite(y_cu.float()).all()
    assert torch.isfinite(s_cu.grad.float()).all()
    assert torch.isfinite(c0_cu.grad.float()).all()
    assert torch.isfinite(z_cu.grad.float()).all()
    assert _rel_rms(y_cu, y64) <= 0.04
    assert _rel_rms(s_cu.grad, s64.grad) <= 0.04
    for nm, p_cu, p_ref in (
        (n_, pc, pr) for (n_, pc), (_, pr) in zip(m_cu.named_parameters(), m_ref.named_parameters(), strict=True)
    ):
        if p_ref.grad is None:
            continue
        assert torch.isfinite(p_cu.grad.float()).all(), nm
        assert _rel_rms(p_cu.grad, p_ref.grad) <= 0.10, nm
