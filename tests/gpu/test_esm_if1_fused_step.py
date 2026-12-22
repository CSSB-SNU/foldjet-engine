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


def _cross_reference(q, k, v, key_mask, rows):
    """float64 cross-attention of ``q [B * R, H * 64]`` over ``k, v [B, H, T, 64]`` (True in ``key_mask [B, T]`` = a real key)."""
    batch, heads, _keys, hd = k.shape
    qq = q.double().view(batch, rows, heads, hd).transpose(1, 2) * hd**-0.5
    scores = qq @ k.double().transpose(-1, -2)
    scores = scores.masked_fill(~key_mask[:, None, None, :], float("-inf"))
    out = scores.softmax(-1) @ v.double()
    return out.transpose(1, 2).reshape(batch * rows, heads * hd)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("batch", "rows", "keys"), [(1, 4, 64), (2, 13, 200), (1, 256, 320)])
def test_cross_attention_kernel_matches_float64_and_sdpa(dtype, batch, rows, keys):
    from foldjet_engine.kernels import esm_if1_step as ops
    from foldjet_engine.modules.esm_if1.model import sdpa

    torch.manual_seed(1)
    heads = 8
    q = torch.randn(batch * rows, heads * 64, device="cuda").to(dtype)
    k = torch.randn(batch, heads, keys, 64, device="cuda").to(dtype)
    v = torch.randn(batch, heads, keys, 64, device="cuda").to(dtype)
    mask = torch.rand(batch, keys, device="cuda") > 0.2
    mask[:, 0] = True
    ref = _cross_reference(q, k, v, mask, rows)
    assert ops.cross_attention_usable(q, k)
    out = ops.cross_attention(q, k, v, mask, rows)
    old = sdpa(q.view(batch, rows, heads, 64).transpose(1, 2) * 0.125, k, v, mask[:, None, None, :]).transpose(1, 2).reshape(batch * rows, -1)
    err_new = float((out.double() - ref).pow(2).mean().sqrt())
    err_old = float((old.double() - ref).pow(2).mean().sqrt())
    assert err_new <= 1.1 * err_old + 1e-6, (err_new, err_old)
    assert torch.equal(out, ops.cross_attention(q, k, v, mask, rows))


@pytest.mark.parametrize(("batch", "nodes", "k", "width"), [(1, 40, 6, 64), (2, 97, 30, 1792)])
def test_segment_mean_matches_the_incidence_gemm_and_float64(batch, nodes, k, width):
    from foldjet_engine.kernels import esm_if1_step as ops

    torch.manual_seed(2)
    edges = nodes * k
    merged = torch.randn(batch, edges, width, device="cuda")
    dest = torch.randint(0, nodes, (batch, edges), device="cuda")
    weight = (torch.rand(batch, edges, device="cuda") > 0.2).float()
    merged = merged * weight[..., None]
    total = torch.zeros(batch, nodes, width, dtype=torch.float64, device="cuda")
    count = torch.zeros(batch, nodes, dtype=torch.float64, device="cuda")
    for b in range(batch):
        total[b].index_add_(0, dest[b], merged[b].double())
        count[b].index_add_(0, dest[b], weight[b].double())
    ref = total / count.clamp(min=1)[..., None]
    incidence = torch.zeros(batch, nodes, edges, device="cuda")
    incidence.scatter_(1, dest.unsqueeze(1), 1.0)
    old = torch.bmm(incidence, merged) / torch.bmm(incidence, weight.unsqueeze(-1)).clamp(min=1)
    assert ops.segment_mean_usable(merged)
    out = ops.segment_mean(merged, dest, weight, nodes)
    err_new = float((out.double() - ref).pow(2).mean().sqrt())
    err_old = float((old.double() - ref).pow(2).mean().sqrt())
    assert err_new <= 1.1 * err_old + 1e-7, (err_new, err_old)
    assert torch.equal(out, ops.segment_mean(merged, dest, weight, nodes))


def test_gvp_vector_projection_as_one_gemm_is_not_less_accurate_than_the_broadcast_batched_one():
    from foldjet_engine.modules.esm_if1 import gvp

    torch.manual_seed(3)
    layer = gvp.GVP((40, 513), (24, 16)).cuda().eval()
    s = torch.randn(1, 20, 6, 40, device="cuda")
    v = torch.randn(1, 20, 6, 513, 3, device="cuda")
    ref_layer = copy.deepcopy(layer).double()
    with torch.no_grad():
        ref = ref_layer((s.double(), v.double()))
        errs = {}
        for fold in (False, True):
            gvp.FOLD_VECTOR_ROWS = fold
            try:
                out = layer((s, v))
            finally:
                gvp.FOLD_VECTOR_ROWS = True
            errs[fold] = max(float((a.double() - b).pow(2).mean().sqrt()) for a, b in zip(out, ref, strict=True))
    assert errs[True] <= 1.1 * errs[False] + 1e-7, errs
