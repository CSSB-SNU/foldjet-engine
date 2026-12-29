"""eng-bgpair: a ``PairformerBlock`` on ``"cuda"`` takes an fp32 PAIR (the residual stream): the triangle multiplications and attentions
run their update-only H100 kernels on a bf16 copy of the pair and the updates are added in fp32, the pair Transition is the fp32-in /
fp32-out kernel. A pair of rms ~20 (BoltzGen's trunk) is then not rounded to bf16 between the updates; against an fp64 reference the
block is as accurate as upstream's autocast (fp32 residual, bf16 matrices) and an order of magnitude better than the bf16 pair."""

import pytest
import torch

from foldjet_engine.modules.pairformer import PairformerBlock, PairformerConfig

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device")]


def _rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    return (a.double() - ref).pow(2).mean().sqrt().item()


@pytest.mark.parametrize("length", [128, 272])
def test_fp32_pair_stream_is_as_accurate_as_an_fp32_residual(length: int) -> None:
    torch.manual_seed(0)
    cfg = PairformerConfig(d_pair=128, d_single=384, n_head_single=16, model="boltz2", p_drop=0.0)
    ref = PairformerBlock(cfg, master_weights=True).cuda().eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0.0, 0.05)
    block = PairformerBlock(cfg, master_weights=True, backend="cuda").cuda().eval()
    block.load_state_dict(ref.state_dict())
    if block.backend != "cuda":
        pytest.skip("no cuda backend on this card")
    g = torch.Generator(device="cuda").manual_seed(1)
    pair = 20.0 * torch.randn(1, length, length, 128, device="cuda", generator=g)  # BoltzGen's trunk pair has rms ~20
    single = torch.randn(1, length, 384, device="cuda", generator=g)
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, -5:] = False
    ref64 = PairformerBlock(cfg).cuda().eval().double()
    ref64.load_state_dict({k: v.double() for k, v in ref.state_dict().items()}, strict=False)
    with torch.no_grad():
        want_pair, want_single = ref64(pair.double(), mask, single.double())
        reason = block.unsupported(pair, mask, single)
        if torch.cuda.get_device_capability() != (9, 0):
            assert reason is not None  # the stream is the H100's
            pytest.skip("fp32 residual stream is the H100 kernels'")
        assert reason is None, reason
        got_pair, got_single = block(pair, mask, single)
        old_pair, _ = block(pair.bfloat16(), mask, single)
    assert got_pair.dtype == torch.float32 and got_single.dtype == torch.float32
    w = (mask[:, :, None] & mask[:, None, :])[..., None]
    err = lambda t: _rms(torch.where(w, t, 0.0), torch.where(w, want_pair, 0.0))  # noqa: E731
    new, old = err(got_pair), err(old_pair)
    assert new < 0.25 * old, (new, old)  # the bf16 pair rounds a rms-20 stream five times a block
    assert new / want_pair.pow(2).mean().sqrt().item() < 2e-3


def test_fp32_pair_stream_is_refused_when_it_would_be_wrong() -> None:
    cfg = PairformerConfig(d_pair=128, model="boltz2", p_drop=0.1)
    block = PairformerBlock(cfg, master_weights=True, backend="cuda").cuda()
    if block.backend != "cuda":
        pytest.skip("no cuda backend on this card")
    pair = torch.randn(1, 128, 128, 128, device="cuda")
    mask = torch.ones(1, 128, dtype=torch.bool, device="cuda")
    block.train()  # live dropout: the stream is inference only
    assert block.unsupported(pair, mask) is not None
    block.eval()
    with torch.enable_grad():  # grad enabled: the update-only kernels carry no backward
        assert block.unsupported(pair, mask) is not None
