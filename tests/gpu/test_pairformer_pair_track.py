"""``PairformerBlock.pair_track``: the pair a block with a single track returns, without the single attention and single transition (a
distogram readout: the pair track never reads the single track). Same bits as ``forward``'s pair."""

import pytest
import torch

from foldjet_engine.modules.pairformer import PairformerBlock, PairformerConfig

pytestmark = [pytest.mark.gpu]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device")
@pytest.mark.parametrize("backend", ["pytorch", "cuda"])
@pytest.mark.parametrize("parallel", [False, True])
def test_pair_track_is_the_blocks_pair(backend: str, parallel: bool) -> None:
    torch.manual_seed(0)
    cfg = PairformerConfig(d_pair=128, d_single=384, n_head_single=16, model="af3", p_drop=0.0, parallel=parallel)
    block = PairformerBlock(cfg, backend=backend).cuda().eval()
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0.0, 0.05)
    g = torch.Generator(device="cuda").manual_seed(1)
    dtype = torch.bfloat16
    pair = torch.randn(1, 128, 128, 128, device="cuda", generator=g).to(dtype)
    single = torch.randn(1, 128, 384, device="cuda", generator=g).to(dtype)
    mask = torch.ones(1, 128, dtype=torch.bool, device="cuda")
    with torch.no_grad():
        full_pair, _ = block(pair, mask, single)
        track = block.pair_track(pair, mask)
    assert track.shape == full_pair.shape and track.dtype == full_pair.dtype
    assert torch.equal(track, full_pair)
