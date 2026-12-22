"""RTX A5000 / A6000 (sm_86): ``dual_sm86.dual_swiglu_ln_late`` returns the bits of the wide extension's ``dual_swiglu_ln`` (the LayerNorm folded into
the dual GEMM's epilogue), for every tile config it serves and for row counts that are not a multiple of the tile."""

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6), reason="needs an sm_86 card"),
]


@pytest.mark.parametrize("cfg", [0, 2, 13, 14])
@pytest.mark.parametrize("m", [1000, 4096 + 37])
@pytest.mark.parametrize("d,h", [(256, 512), (384, 1536)])
def test_late_fold_bit_identical(cfg: int, m: int, d: int, h: int) -> None:
    from foldjet_engine.kernels.transition.cuda import dual_sm86, fused_wide_sm80

    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(m, d, device="cuda", generator=g).bfloat16()
    wa, wb = (torch.randn(h, d, device="cuda", generator=g).bfloat16() for _ in range(2))
    ext = fused_wide_sm80._ext()
    stats = ext.ln_stats(x, 1e-5)
    cs = torch.randn(2, h, device="cuda", generator=g).contiguous()
    bias = torch.randn(2, h, device="cuda", generator=g).contiguous()
    ref = ext.dual_swiglu_ln(x, stats, cs, bias, wa, wb, cfg)
    out = dual_sm86._ext().dual_swiglu_ln_late(x, stats, cs, bias, wa, wb, cfg)
    assert torch.equal(ref.view(torch.int16), out.view(torch.int16))
