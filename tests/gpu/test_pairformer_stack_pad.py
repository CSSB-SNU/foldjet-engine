"""``PairformerBlock.stack_pad_length``: a stack of D64 pair-only blocks (the template stack) at a length off the 128 grid pads the pair ONCE (zero pair,
False mask) and cuts after the last block, instead of one pad / cut copy per update; the real region (forward and the pair's gradient) is bit-identical
to the per-update padded calls."""

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.modules.pairformer import PairformerBlock, PairformerConfig

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _block():
    cfg = PairformerConfig(d_pair=64, d_hidden_tri_multi=64, d_hidden_tri_attention=16, n_head_tri_attention=4, p_drop=0.0, model="af3")
    block = PairformerBlock(cfg, backend="cuda").cuda()
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0.0, 0.05)
    return block


def _needs_h100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


@pytest.mark.parametrize("length,lp", [(240, 256), (200, 256), (256, None), (270, None), (128, None)])
def test_stack_pad_length(length, lp):
    _needs_h100()
    block = _block()
    pair = torch.randn(4, length, length, 64, device="cuda", dtype=torch.bfloat16)
    assert block.stack_pad_length(pair) == lp


@pytest.mark.parametrize("length", [240, 200])
def test_padding_once_equals_the_per_update_padded_calls(length):
    _needs_h100()
    torch.manual_seed(0)
    blocks = [_block(), _block()]
    keep = torch.ones(4, length, dtype=torch.bool, device="cuda")
    keep[:, length - 5 :] = False
    pair = (torch.randn(4, length, length, 64, device="cuda") * 0.5).to(torch.bfloat16)
    cot = torch.randn_like(pair) * 0.1
    lp = blocks[0].stack_pad_length(pair)
    assert lp == 256

    x0 = pair.clone().requires_grad_(True)
    y0 = x0
    for b in blocks:
        y0 = b(y0, keep)
    y0.backward(cot)

    x1 = pair.clone().requires_grad_(True)
    pad = lp - length
    y1 = F.pad(x1, (0, 0, 0, pad, 0, pad))
    k1 = F.pad(keep, (0, pad))
    for b in blocks:
        y1 = b(y1, k1)
    y1 = y1[:, :length, :length]
    y1.backward(cot)
    assert torch.equal(y0, y1)
    assert torch.equal(x0.grad, x1.grad)
