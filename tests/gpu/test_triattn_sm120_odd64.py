"""RTX 5090 (sm_120a) TriangleAttention bf16 inference at the odd multiples of 64 (``sm80/odd64_sm120.cu``: 64-query tiles, whole pair, no
padding): every geometry runs that core and its error against fp64 is the one the same module has at the neighbouring multiple of 128."""

from typing import Any

import pytest
import torch

from foldjet_engine import modules as M
from foldjet_engine.kernels.triangle_attention.cuda import sm80_wide

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="needs an RTX 5090 (sm_120)"),
]

CASES: list[tuple[str, dict[str, int]]] = [
    ("TriangleAttention", {"d_pair": 128, "n_head": 4}),
    ("TriangleAttention", {"d_pair": 256, "n_head": 8}),
    ("TriangleAttention", {"d_pair": 64, "n_head": 2}),
    ("TriangleAttention", {"d_pair": 64, "n_head": 4}),
    ("TriangleAttention", {"d_pair": 64, "n_head": 4, "d_hidden": 128}),
    ("TriangleAttentionAF3", {"d_pair": 512, "n_head": 8}),
    ("TriangleAttentionAF3", {"d_pair": 64, "n_head": 4}),
    ("TriangleAttentionRF3", {"d_pair": 64, "n_head": 4, "d_hidden": 256}),
    ("TriangleAttentionRF3", {"d_pair": 128, "n_head": 4}),
    ("TriangleAttentionChai1", {"d_pair": 256, "n_head": 4}),
    ("TriangleAttentionChai1Confidence", {"d_pair": 256, "n_head": 4}),
]


def _rel_rms(module: Any, d_pair: int, length: int, masked: bool) -> float:
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(1, length, length, d_pair, device="cuda", generator=g).bfloat16()
    mask = None
    if masked:
        mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
        mask[:, length - 37 :] = False
    with torch.no_grad():
        with torch.autocast("cuda", torch.bfloat16):
            out = module.set_backend("cuda")(x, mask=mask)
        ref = module.set_backend("pytorch").double()(x.double(), mask=mask) - x.double()
        module.float()
    err = out.double() - x.double() - ref
    return (err.square().mean().sqrt() / ref.square().mean().sqrt()).item()


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize(("name", "kw"), CASES, ids=[f"{n}-{'-'.join(map(str, k.values()))}" for n, k in CASES])
def test_odd64_accuracy_class(name: str, kw: dict[str, int], starting: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    core = sm80_wide._odd64_core

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return core(*args, **kwargs)

    monkeypatch.setattr(sm80_wide, "_odd64_core", counted)
    torch.manual_seed(1)
    module = getattr(M, name)(starting=starting, **kw).cuda().eval()
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0, 0.05) if p.ndim > 1 else p.normal_(1, 0.1)
    for masked in (False, True):
        calls.clear()
        odd = _rel_rms(module, kw["d_pair"], 192, masked)
        assert calls, "the odd-64 core did not run"
        even = _rel_rms(module, kw["d_pair"], 256, masked)
        assert odd < 1.3 * even + 1e-3, (odd, even)


@pytest.mark.parametrize("starting", [True, False])
def test_bias_only_odd64_accuracy_class(starting: bool) -> None:
    """The bias-only form (``use_self_attention=False``): its "nn" planes GEMM at the odd lengths."""
    torch.manual_seed(1)
    module = M.TriangleAttention(d_pair=128, n_head=4, starting=starting, use_self_attention=False).cuda().eval()
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0, 0.05) if p.ndim > 1 else p.normal_(1, 0.1)
    for masked in (False, True):
        odd, even = _rel_rms(module, 128, 192, masked), _rel_rms(module, 128, 256, masked)
        assert odd < 1.3 * even + 1e-3, (odd, even)
