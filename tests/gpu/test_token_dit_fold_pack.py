"""``token_pack_fold`` (``kernels/conditioned_transition/cuda/token_dit_rows.cu``): the H100 bf16 token DiT weight pack that writes the folded
conditioning's operands in its one launch.

- Its 13 pack tensors, ``[W1; W2]`` and the fp32 b1 / b2 are bitwise those of ``token_pack_vector`` + ``_cond_fold_pack``; its row sums of W1
  are within the rounding of an fp32 sum of the fp64 ones.
- The block's error against an fp64 block is that of the two-step pack, and a graph replay gives the eager output bitwise -- also after the
  weights changed in place (a capture outside ``static_weights()`` packs them again).
"""

from __future__ import annotations

import copy

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90) path"),
]

S, L, DP = 5, 128, 128


def _block(D: int, dc: int):
    from foldjet_engine.modules import TokenDiT

    torch.manual_seed(0)
    b = TokenDiT("protenix", D, dc, DP, 16, 2)
    for p in b.parameters():
        torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else torch.nn.init.normal_(p, mean=0.3, std=0.2)
    b = b.float().cuda().eval().requires_grad_(False)
    b.set_backend("cuda")
    return b


def _inputs(D: int, dc: int, shared: bool):
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(S, 1, L, D, device="cuda", generator=g).bfloat16()
    cond = (torch.randn(1 if shared else S, 1, L, dc, device="cuda", generator=g) * 2 + 0.7).bfloat16().expand(S, 1, L, dc)
    pair = torch.randn(1, L, L, DP, device="cuda", generator=g).bfloat16()
    return x, cond, pair, torch.ones(1, L, device="cuda", dtype=torch.bool)


@pytest.mark.parametrize("dc", [384, 768])
@pytest.mark.parametrize("D", [768, 1024])
def test_operands_match_the_two_step_pack(monkeypatch, D, dc):
    from foldjet_engine.kernels.conditioned_transition import cuda as C

    ext, seen = C._ext(), []

    class Spy:
        def __getattr__(self, name):
            return getattr(ext, name)

        def token_pack_fold(self, weights, heads, qk, qs):
            out = ext.token_pack_fold(weights, heads, qk, qs)
            seen.append((out, ext.token_pack_vector(weights, heads, qk, qs, False)))
            return out

    monkeypatch.setattr(C, "_ext", lambda: Spy())
    with torch.no_grad():
        _block(D, dc)(*_inputs(D, dc, True))
    assert len(seen) == 1
    new, old = seen[0]
    assert len(new) == 17 and len(old) == 13
    for i, (a, b) in enumerate(zip(new, old, strict=False)):
        assert a.dtype == b.dtype and torch.equal(a, b), i
    wc, r1, b1f, b2f = new[13:]
    assert torch.equal(wc, torch.cat([old[0], old[2]]))
    assert torch.equal(b1f, old[1].float()) and torch.equal(b2f, old[3].float())
    w = old[0].double()
    # at most 5 + 2 + 5 additions on a path from an element to its row's sum
    assert ((r1.double() - w.sum(1)).abs() <= 16 * 2.0**-24 * w.abs().sum(1)).all()


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize(("D", "dc"), [(768, 384), (768, 768), (1024, 384)])
def test_block_error_and_replay(monkeypatch, D, dc, shared):
    from foldjet_engine.kernels.conditioned_transition import cuda as C

    block = _block(D, dc)
    x, cond, pair, mask = _inputs(D, dc, shared)
    ref_block = copy.deepcopy(block).double()
    ref_block.set_backend("pytorch")
    err = {}
    with torch.no_grad():
        ref = ref_block(x.double(), cond.double(), pair.double(), mask)
        assert ref.dtype is torch.float64
        for on in (False, True):
            monkeypatch.setattr(C, "_FOLD_PACK", on)
            out = block(x, cond, pair, mask)
            err[on] = float((out.double() - ref).norm() / ref.norm())
        assert err[True] <= err[False] * 1.001 and err[True] < 5e-3, err

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                block(x, cond, pair, mask)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gout = block(x, cond, pair, mask)
        for scale in (1.0, 0.5):
            for p in block.parameters():
                p.mul_(scale)
            graph.replay()
            eager = block(x, cond, pair, mask)
            torch.cuda.synchronize()
            assert torch.isfinite(gout).all() and torch.equal(gout, eager), scale
