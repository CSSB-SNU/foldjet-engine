"""The H100 ``cuda`` and the portable ``triton`` backends of the AlphaFold 2 MSA attentions, against the fp64 reference.

Forward AND gradients (the activations and every parameter), rms / max against the module's own ``pytorch`` backend in float64 -- the
engine's accuracy standard, never bit-identity. Also: a refusal is a reason (never an exception), B > 1 equals the per-sample calls, and
the backend each call took is the one asked for.
"""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.modules.msa import MSAColumnAttention, MSARowAttentionWithPairBias

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

#: A kernel backend is judged against the bf16 INPUT-ROUNDING FLOOR -- the module's own ``pytorch`` statements on the same bf16
#: operands -- not against a fixed relative bound: this many times that floor's rms. Measured on an H100 (8 heads x 32, L 128 / 256):
#: `cuda` 1.3-1.4x the floor (its core rounds q after the scale, the bias and P / dS to bf16 for the tensor cores), `triton` 1.00x.
FLOOR_FACTOR = 2.5
#: Parameter gradients get a wider band. ``to_bias.weight``'s gradient is the pair bias's, the ONE gradient with no reduction over the
#: MSA rows to average out the bf16 cancellation in ``dP - delta``: at 2 MSA rows the `triton` core sits about 5x its floor there
#: (rms 1.6e-3 on a reference rms of 4.6e-2, i.e. 3.6 % of a bf16 quantity), `cuda` about 1.4x.
PARAM_FLOOR_FACTOR = 8.0


def _rms(x, ref):
    d = (x.double() - ref.double()).flatten()
    return float(d.pow(2).mean().sqrt()), float(d.abs().max()), float(ref.double().pow(2).mean().sqrt())


def _build(kind, C, Z, H, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = MSARowAttentionWithPairBias(C, Z, H, p_drop=0.0) if kind == "row" else MSAColumnAttention(C, H, p_drop=0.0)
    with torch.no_grad():  # AF2 zero-initialises the out-projection; draw it so the update is not zero
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * p.shape[-1] ** -0.5)
    return m


def _run(kind, module, msa, pair, mask, backend, dtype):
    m = type(module)(*( (msa.shape[-1], pair.shape[-1], module.n_head) if kind == "row" else (msa.shape[-1], module.n_head)), p_drop=0.0)  # fmt: skip
    m.load_state_dict(module.state_dict())
    m = m.cuda().to(dtype).eval()
    m.set_backend(backend)
    x = msa.cuda().to(dtype).requires_grad_(True)
    p = pair.cuda().to(dtype).requires_grad_(True) if kind == "row" else None
    y = m(x, p, mask.cuda()) if kind == "row" else m(x, mask.cuda())
    y.float().square().sum().backward()
    grads = {n: q.grad for n, q in m.named_parameters()}
    return y.detach(), x.grad, (p.grad if p is not None else None), grads, m.backend


@pytest.mark.parametrize("backend", ["cuda", "triton"])
@pytest.mark.parametrize(("kind", "M", "L", "C", "Z", "H"), [("row", 4, 128, 256, 128, 8), ("row", 2, 256, 256, 128, 8)])
def test_row_attention_backends_match_fp64(backend, kind, M, L, C, Z, H):
    torch.manual_seed(0)
    module = _build(kind, C, Z, H)
    msa = torch.randn(1, M, L, C)
    pair = torch.randn(1, L, L, Z)
    mask = torch.ones(1, M, L, dtype=torch.bool)
    mask[..., -5:] = False

    gold = _run(kind, module, msa, pair, mask, "pytorch", torch.float64)
    floor = _run(kind, module, msa, pair, mask, "pytorch", torch.bfloat16)
    got = _run(kind, module, msa, pair, mask, backend, torch.bfloat16)
    assert got[4] == backend

    # ln_pair's offset is numerically inert (it adds one constant per head to every key's logit, which the softmax cancels), so its
    # fp64 gradient is zero and a relative test on it would compare noise with noise: it is held to a bound on the module's scale.
    big = max(float(g.double().pow(2).mean().sqrt()) for g in gold[3].values())

    def check(name, i, key=None, factor=FLOOR_FACTOR):
        g, f, gref = (got[i], floor[i], gold[i]) if key is None else (got[i][key], floor[i][key], gold[i][key])
        rms, mx, ref = _rms(g, gref)
        frms = _rms(f, gref)[0]
        if ref < 1e-9 * big:
            assert rms < 1e-3 * big, f"{name} (reference gradient is zero: {ref:.3e}): rms {rms:.3e} is not noise on a scale of {big:.3e}"
            return
        assert rms <= factor * frms + 1e-12, (
            f"{name}: rms {rms:.3e} max {mx:.3e} against the fp64 reference (rms {ref:.3e}); the bf16 floor is {frms:.3e}"
        )

    check("forward", 0)
    check("d msa", 1)
    check("d pair", 2)
    for n in got[3]:
        check(f"d {n}", 3, n, PARAM_FLOOR_FACTOR)


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_column_attention_backend_matches_fp64(backend):
    torch.manual_seed(0)
    M, L, C, H = 128, 64, 256, 8
    module = _build("column", C, None, H)
    msa = torch.randn(1, M, L, C)
    mask = torch.ones(1, M, L, dtype=torch.bool)
    mask[:, -3:, :] = False  # padded MSA ROWS: the keys of a column attention, so every column keeps real keys

    gold = _run("column", module, msa, None, mask, "pytorch", torch.float64)
    floor = _run("column", module, msa, None, mask, "pytorch", torch.bfloat16)
    got = _run("column", module, msa, None, mask, backend, torch.bfloat16)
    assert got[4] == backend
    for name, i in (("forward", 0), ("d msa", 1)):
        rms, mx, ref = _rms(got[i], gold[i])
        frms = _rms(floor[i], gold[i])[0]
        assert rms <= FLOOR_FACTOR * frms + 1e-12, (
            f"{name}: rms {rms:.3e} max {mx:.3e} against the fp64 reference (rms {ref:.3e}); the bf16 floor is {frms:.3e}"
        )


def test_cuda_refuses_with_a_reason_not_an_exception():
    from foldjet_engine.modules.primitives import BackendUnsupported

    m = MSARowAttentionWithPairBias(256, 128, 8, p_drop=0.0).cuda().float().eval()
    m.set_backend("cuda")
    msa = torch.randn(1, 2, 64, 256, device="cuda")
    pair = torch.randn(1, 64, 64, 128, device="cuda")
    # a shallow MSA (<= SHALLOW_ROWS rows, one stack) is served in fp32 too: the fused pair-bias pass reads either dtype and the module's
    # own statements do the rest (an fp32 design stream)
    assert m._supports_cuda(msa, pair) is None
    deep = torch.randn(1, 2 * m.SHALLOW_ROWS, 64, 256, device="cuda")
    assert "float32" in (m._supports_cuda(deep, pair) or "")  # fp32 past the shallow route is refused, with its reason
    with pytest.raises(BackendUnsupported):
        m(deep, pair)

    shallow = MSAColumnAttention(256, 8, p_drop=0.0).cuda().to(torch.bfloat16).eval()
    shallow.set_backend("cuda")
    why = shallow._supports_cuda(torch.randn(1, 8, 128, 256, device="cuda", dtype=torch.bfloat16))
    assert why and "MSA depth" in why


def test_batch_equals_per_sample_calls():
    torch.manual_seed(0)
    M, L, C, Z, H = 8, 128, 256, 128, 8  # past SHALLOW_ROWS: one route (the H100 core) for the batch and for each sample
    module = _build("row", C, Z, H).cuda().to(torch.bfloat16).eval()
    module.set_backend("cuda")
    msa = torch.randn(3, M, L, C, device="cuda", dtype=torch.bfloat16)
    pair = torch.randn(3, L, L, Z, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(3, M, L, dtype=torch.bool, device="cuda")
    with torch.no_grad():
        both = module(msa, pair, mask)
        one = torch.cat([module(msa[b : b + 1], pair[b : b + 1], mask[b : b + 1]) for b in range(3)])
    assert torch.equal(both, one)

    # a shallow MSA takes the module's own statements + the fused pair bias for one stack at a time, a batch the core: the two routes
    # agree to the bf16 floor, not bit for bit
    shallow = msa[:, :4].contiguous()
    with torch.no_grad():
        both = module(shallow, pair, mask[:, :4])
        one = torch.cat([module(shallow[b : b + 1], pair[b : b + 1], mask[b : b + 1, :4]) for b in range(3)])
    assert float((both.float() - one.float()).pow(2).mean().sqrt()) <= 2e-2 * float(one.float().pow(2).mean().sqrt())


def test_column_kernel_takes_its_layouts_at_the_entry_point():
    """The column attention's own kernel reads raw pointers and checks nothing itself, so its ENTRY POINT does.

    The mask the module hands it is a transposed view of the MSA mask, and an elementwise op over one may hand back a permuted output:
    read as a row-major plane, that is the mask's own transpose, silently. ``column.attention`` makes it contiguous; the extension
    refuses one that is not, with a reason.
    """
    from foldjet_engine.kernels.msa_attention.cuda import column

    A, L, H, D = 8, 128, 8, 32
    q, k, v = (torch.randn(A, L, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    pen = torch.zeros(L, A, device="cuda").t()  # a transposed view, as the module's frame produces
    assert not pen.is_contiguous()
    with torch.no_grad():
        got = column.attention(q, k, v, pen)  # the entry point makes it contiguous
        want = column.attention(q, k, v, pen.contiguous())
    assert torch.equal(got, want)

    o = torch.empty_like(q)
    lse = torch.empty(A, H, L, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="contiguous"):
        column._ext(D).col_fwd(q, k, v, pen, o, lse)
    wide = torch.randn(A, L, H, 2 * D, device="cuda", dtype=torch.bfloat16)[..., :D]  # the right shape, not the right strides
    with pytest.raises(RuntimeError, match="contiguous"):
        column._ext(D).col_fwd(wide, k, v, None, o, lse)
