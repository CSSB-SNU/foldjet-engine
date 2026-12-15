"""bgtrain2: a ``PairformerBlock`` on ``"cuda"`` takes an fp32 single track beside a bf16 pair (BoltzGen's trunk keeps its single in
fp32): the single attention reads the pair in the single's dtype, and the answer is the fp32 reference's to the bf16 pair's precision."""

import pytest
import torch

from foldjet_engine.modules.pairformer import PairformerBlock, PairformerConfig

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device")]


def test_fp32_single_beside_a_bf16_pair() -> None:
    torch.manual_seed(0)
    cfg = PairformerConfig(d_pair=128, d_single=384, n_head_single=16, model="af3", p_drop=0.0)
    ref = PairformerBlock(cfg, master_weights=True).cuda().eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0.0, 0.05)
    block = PairformerBlock(cfg, master_weights=True, backend="cuda").cuda().eval()
    block.load_state_dict(ref.state_dict())
    if block.backend != "cuda":
        pytest.skip("no cuda backend on this card")
    g = torch.Generator(device="cuda").manual_seed(1)
    length = 128
    pair = torch.randn(1, length, length, 128, device="cuda", generator=g)
    single = torch.randn(1, length, 384, device="cuda", generator=g)
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    with torch.no_grad():
        want_pair, want_single = ref(pair, mask, single)
        reason = block.unsupported(pair.bfloat16(), mask, single)
        assert reason is None, reason
        got_pair, got_single = block(pair.bfloat16(), mask, single)
    assert got_single.dtype == torch.float32
    rel = lambda a, b: ((a.float() - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()  # noqa: E731
    assert rel(got_single, want_single) < 2e-2
    assert rel(got_pair, want_pair) < 3e-2
