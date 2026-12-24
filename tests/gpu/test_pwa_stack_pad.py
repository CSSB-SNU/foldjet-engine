"""MSAPairWeightedAveraging on an MSA a caller padded to whole tiles ONCE (``stack_tile_shape``), with the real [L, L] pair: the module pads only the
pair; the real region of the output, the pair gradient and the parameter gradients are bit-identical to the per-call padded route (the MSA padded inside every call)."""

from __future__ import annotations

import typing

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.measure import config as C
from foldjet_engine.modules.msa import MSAPairWeightedAveraging

pytestmark = [pytest.mark.gpu]

_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not _H100, reason="H100 (sm_90)")


def _built() -> typing.Any:
    module = MSAPairWeightedAveraging(d_msa=64, d_pair=128, n_head=8, d_hidden=32, p_drop=0.0).cuda().float()
    C.randomize(module, torch.Generator(device="cuda").manual_seed(0))
    built: typing.Any = C.cast(module, "master")
    return built.set_backend("cuda")


@needs_h100
@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("rows,length", [(64, 240), (96, 136), (64, 200)])
def test_stack_padded_msa_equals_the_per_call_padded_route(rows: int, length: int, train: bool) -> None:
    m = _built().train(train)
    gen = torch.Generator(device="cuda").manual_seed(1)
    msa = torch.randn((1, rows, length, 64), device="cuda", dtype=torch.bfloat16, generator=gen)
    pair = torch.randn((1, length, length, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
    mask = torch.rand((1, length), device="cuda", generator=gen) > 0.1
    tile = m.stack_tile_shape(msa)
    assert tile == (rows, -(-length // 128) * 128)
    s, n = tile

    def run(stacked: bool):
        a, p = msa.clone().requires_grad_(train), pair.clone().requires_grad_(train)
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16):
            if stacked:
                ap = F.pad(a, (0, 0, 0, n - length, 0, s - rows))
                assert m.unsupported(ap, p, F.pad(mask, (0, n - length))) is None
                out = m(ap, p, F.pad(mask, (0, n - length)))[:, :rows, :length]
            else:
                out = m(a, p, mask)
        if not train:
            return out, []
        out.float().square().sum().backward()
        grads = [a.grad, p.grad, *[q.grad for q in m.parameters() if q.grad is not None]]
        m.zero_grad(set_to_none=True)
        return out, grads

    ref, ref_grads = run(False)
    got, got_grads = run(True)
    assert torch.equal(ref, got)
    for x, y in zip(ref_grads, got_grads, strict=True):
        assert torch.equal(x, y)
