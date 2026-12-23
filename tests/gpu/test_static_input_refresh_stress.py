"""Refresh stress: many seeds' worth of ``refresh_static_inputs`` + replay without a host synchronisation in between, as PXDesign's graph reuse does.

A token DiT stack (bias-only DiT, protenix keys) on static inputs, L = 208 tokens (12 masked), S = 16 samples sharing one conditioning. Per cycle:
the fold's inputs are written in place, one eager pass over them (what FoldJet runs to remake its own hoists), ``refresh_static_inputs``,
one replay; the outputs are only read after the whole loop. Every output must be finite and bitwise the eager step's on the same inputs.
Two input modes: ``same`` (the fold's inputs are rewritten with equal values, as seeds of one target are) and ``new`` (fresh values).
``--switch STRESS_CYCLES=N`` is not available; the loop length is ``CYCLES``.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]

S, L, VALID, CYCLES = 16, 208, 196, 120


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


class Fold(torch.nn.Module):
    def __init__(self, blocks: int, dtype: torch.dtype):
        super().__init__()
        from foldjet_engine.modules import TokenDiTStack

        torch.manual_seed(0)
        self.token = TokenDiTStack("protenix", blocks, 768, 384, 128, 16, 2, backend="cuda")
        with torch.no_grad():
            for p in self.token.parameters():
                torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else torch.nn.init.normal_(p, mean=0.3, std=0.2)
        self.token = self.token.float().cuda().eval().requires_grad_(False)
        self.dtype = dtype
        g = torch.Generator(device="cuda").manual_seed(5)
        self.x = torch.randn(S, 1, L, 768, device="cuda", generator=g).to(dtype)
        self.c = torch.empty(1, 1, L, 384, device="cuda", dtype=dtype)
        self.z = torch.empty(1, L, L, 128, device="cuda", dtype=dtype)
        self.m = torch.ones(1, L, device="cuda", dtype=torch.bool)
        self.m[0, VALID:] = False

    def write(self, seed: int) -> None:
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.c.copy_((torch.randn(self.c.shape, device="cuda", generator=g) * 2 + 0.7).to(self.dtype))
        self.z.copy_(torch.randn(self.z.shape, device="cuda", generator=g).to(self.dtype))

    def forward(self) -> torch.Tensor:
        return self.token(self.x, self.c.expand(S, 1, L, 384), self.z, self.m)


def _capture(step: Fold):
    from foldjet_engine.capture import static_inputs, static_weights

    graph, side = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), static_weights(), static_inputs() as tables:
        with torch.cuda.stream(side):
            step()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=side):
            out = step()
    return graph, out, tables


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90) path")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["same", "new"])
def test_refresh_replay_loop_is_finite_and_eager(dtype, mode):
    from foldjet_engine.capture import clear_weight_caches

    # torch fills every torch.empty with NaN in deterministic mode: a table the refresh did not finish writing (or read too early) is NaN
    was = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    step = Fold(4, dtype)
    try:
        step.write(1)
        graph, out, tables = _capture(step)
        assert len(tables) > 0
        outs, refs = [], []
        for k in range(CYCLES):
            step.write(1 if mode == "same" else 2 + k % 7)
            with torch.no_grad():
                refs.append((len(outs), step().clone()))  # FoldJet's refill pass over the static inputs, and the reference
            tables.refresh()
            graph.replay()
            outs.append(out.clone())
        torch.cuda.synchronize()
        bad = [k for k, o in enumerate(outs) if not bool(torch.isfinite(o).all())]
        assert not bad, f"non-finite replay outputs at cycles {bad[:10]} ({len(bad)} of {CYCLES})"
        wrong = [(k, float((outs[k] - r).abs().max())) for k, r in refs if not torch.equal(outs[k], r)]
        assert not wrong, f"replay != eager at {len(wrong)} of {CYCLES} cycles: {wrong[:6]}"
        if mode == "same":
            assert all(torch.equal(outs[0], o) for o in outs), "equal inputs gave different replays"
    finally:
        torch.use_deterministic_algorithms(was[0], warn_only=was[1])
        clear_weight_caches(step)
