"""ESM-IF1 decoder step: the fused add + LayerNorm + cast launch and the fused cache-write + one-query attention launch against the unfused step.

Error against the same step in float64 (the accuracy standard, not bit identity); the fused step must also be bitwise reproducible run to run.
"""

from __future__ import annotations

import copy

import pytest
import torch

pytestmark = pytest.mark.gpu


def _model(layers: int = 3):
    from foldjet_engine.modules.esm_if1 import ESMIF1, ESMIF1Config

    torch.manual_seed(0)
    c = ESMIF1Config(embed_dim=128, layers=layers, heads=2, ffn_dim=256, top_k_neighbors=4, node_scalar=32, node_vector=8, edge_scalar=8, edge_vector=1, gvp_layers=1)
    model = ESMIF1(c).eval().requires_grad_(False).cuda()
    for m in model.modules():
        if isinstance(m, torch.nn.LayerNorm):
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.normal_(0, 0.2)
    return model


def _steps(decoder, dtype, enc, toks, limit, autocast):
    batch, rows, steps = toks.shape
    mask = torch.ones(batch, 1, 1, enc.shape[1], dtype=torch.bool, device=enc.device)
    sk, sv = decoder.new_self_cache(batch * rows, 80, dtype=dtype, device=enc.device)
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast, cache_enabled=False):
        ck, cv = decoder.cross_cache(enc)
        out.extend(decoder.step(toks[:, :, t], torch.tensor(t, device=enc.device), sk, sv, ck, cv, mask, limit).double() for t in range(steps))
    return torch.stack(out)


@pytest.mark.parametrize("autocast", [False, True])
def test_fused_step_matches_the_unfused_step_against_float64(autocast):
    model = _model()
    enc = torch.randn(1, 24, 128, device="cuda")
    toks = torch.randint(4, 24, (1, 3, 40), device="cuda")
    ref_model = copy.deepcopy(model).double()
    ref_model.decoder.step_op.set_backend("pytorch")
    ref = _steps(ref_model.decoder, torch.float64, enc.double(), toks, None, False)
    m = copy.deepcopy(model)
    if autocast:
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.to(torch.bfloat16)
    errs = {}
    outs = {}
    for fused in (False, True):  # False = the pytorch backend of the step, True = cuda
        m.decoder.step_op.set_backend("cuda" if fused else "pytorch")
        dtype = torch.bfloat16 if autocast else torch.float32
        outs[fused] = _steps(m.decoder, dtype, enc, toks, 64, autocast)
        errs[fused] = float((outs[fused] - ref).pow(2).mean().sqrt())
    assert errs[True] <= 1.1 * errs[False] + 1e-6
    again = _steps(m.decoder, torch.bfloat16 if autocast else torch.float32, enc, toks, 64, autocast)
    assert torch.equal(again, outs[True])
