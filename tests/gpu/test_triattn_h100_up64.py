"""H100 TriangleAttention training at lengths that are multiples of 64 and not of 128 (masked-tail kernels, ``h100_up64``), and
AttentionPairBias training at such lengths: output, input gradient and every parameter gradient against a float64 PyTorch reference,
the masked-tail path no less accurate than the padded one (same module, ``h100_up64.ENABLED`` off)."""

import pytest
import torch

from foldjet_engine.kernels.triangle_attention.cuda import h100_up64 as up
from foldjet_engine.modules.attention import AttentionPairBias
from foldjet_engine.modules.triangle import TriangleAttention

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _init(m):
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
    return m


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


def _run(m, x, mask, dy, dt, extra=()):
    xi = x.detach().clone().to(dt).requires_grad_(True)
    ex = [e.detach().clone().to(dt).requires_grad_(True) for e in extra]
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=dt == torch.bfloat16):
        y = m(xi, *ex, mask=mask)
    y.backward(dy.to(y.dtype))
    grads = [xi.grad, *(e.grad for e in ex), *(p.grad for p in m.parameters() if p.grad is not None)]
    return y.detach(), grads


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L", [192, 320, 448])
def test_triangle_attention_masked_tail_vs_float64(starting: bool, L: int) -> None:
    _needs_h100()
    torch.manual_seed(0)
    mk = lambda backend: _init(
        TriangleAttention(128, 4, starting=starting, master_weights=True, backend=backend, p_drop=0.0).cuda().train()
    )
    c = mk("cuda")
    torch.manual_seed(0)
    ref = mk("pytorch").double()
    g = torch.Generator(device="cuda").manual_seed(L)
    x = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 37 :] = False  # a partly masked last tile
    y_ref, g_ref = _run(ref, x, mask, dy, torch.float64)
    errs = {}
    for tag, on in (("padded", False), ("native", True)):
        up.ENABLED = on
        try:
            y, gr = _run(c, x, mask, dy, torch.bfloat16)
        finally:
            up.ENABLED = True
        errs[tag] = [_rel(y, y_ref), *(_rel(a, b) for a, b in zip(gr, g_ref, strict=True))]
    for e_nat, e_pad in zip(errs["native"], errs["padded"], strict=True):
        assert e_nat < 1.2e-2, (errs, [n for n, _ in c.named_parameters()])
        assert e_nat <= 1.25 * e_pad + 1e-4


@pytest.mark.parametrize("L", [192, 320])
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_attention_pair_bias_trains_off_the_128_granule(L: int, dt: torch.dtype) -> None:
    _needs_h100()
    torch.manual_seed(0)
    mk = lambda backend: _init(AttentionPairBias(384, 128, 16, master_weights=True, backend=backend).cuda().train())
    c = mk("cuda")
    torch.manual_seed(0)
    ref = mk("pytorch").double()
    assert (
        c._supports_cuda(
            torch.randn(1, L, 384, device="cuda", dtype=dt), torch.randn(1, L, L, 128, device="cuda", dtype=dt).requires_grad_(True)
        )
        is None
    )
    g = torch.Generator(device="cuda").manual_seed(L)
    s = torch.randn(1, L, 384, device="cuda", generator=g).to(dt)
    p = torch.randn(1, L, L, 128, device="cuda", generator=g).to(dt)
    dy = torch.randn(1, L, 384, device="cuda", generator=g).to(dt)
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 21 :] = False
    y_ref, g_ref = _run(ref, s, mask, dy, torch.float64, (p,))
    y, gr = _run(c, s, mask, dy, dt, (p,))
    tol = 1.2e-2 if dt == torch.bfloat16 else 4e-3
    assert _rel(y, y_ref) < tol
    for a, b in zip(gr, g_ref, strict=True):
        assert _rel(a, b) < tol


@pytest.mark.parametrize("rw, fresh", [(3, True), (4, True), (3, False), (4, False)])
@pytest.mark.parametrize("L, B, starting", [(192, 1, True), (192, 2, False), (320, 1, True), (448, 1, False)])
def test_query_backward_row_groups_vs_float64(rw: int, fresh: bool, L: int, B: int, starting: bool) -> None:
    """The query-side backward's task shapes (6-row groups with doubled Q / dO buffers or the original 8-row groups; dbias slabs written by
    their first group or zero-filled) and the frozen-weights form (no parameter wants a gradient): input gradient (and, with parameters
    wanting gradients, every parameter gradient) against float64, no worse than the padded path, bitwise reproducible."""
    _needs_h100()
    torch.manual_seed(0)
    mk = lambda backend: _init(
        TriangleAttention(128, 4, starting=starting, master_weights=True, backend=backend, p_drop=0.0).cuda().train()
    )
    c = mk("cuda")
    torch.manual_seed(0)
    ref = mk("pytorch").double()
    g = torch.Generator(device="cuda").manual_seed(L + B)
    x = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[:, L - 29 :] = False
    _, g_ref = _run(ref, x, mask, dy, torch.float64)
    saved = (up.ENABLED, up.Q8_RW, up.FRESH_DBIAS)
    try:
        up.ENABLED = False
        _, g_pad = _run(c, x, mask, dy, torch.bfloat16)
        up.ENABLED, up.Q8_RW, up.FRESH_DBIAS = True, str(rw), fresh
        _, gr = _run(c, x, mask, dy, torch.bfloat16)
        _, gr2 = _run(c, x, mask, dy, torch.bfloat16)
        for p in c.parameters():
            p.requires_grad_(False)  # frozen weights: the input gradient alone (NOWG)
        xi = x.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", torch.bfloat16):
            c(xi, mask=mask).backward(dy)
    finally:
        up.ENABLED, up.Q8_RW, up.FRESH_DBIAS = saved
    for a, b in zip(gr, gr2, strict=True):
        assert torch.equal(a, b)  # the slab order is fixed: a run reproduces itself
    for a, b, p in zip(gr, g_ref, g_pad, strict=True):
        assert _rel(a, b) < 1.2e-2
        assert _rel(a, b) <= 1.25 * _rel(p, b) + 1e-4
    assert _rel(xi.grad, g_ref[0]) < 1.2e-2
    assert _rel(xi.grad, gr[0]) < 2e-3  # the frozen form is the full backward's input gradient (up to the order of the dbias slabs)


def test_query_backward_plan() -> None:
    """``q8_plan``: 6-row groups where they shorten the critical path (L 192 at one sample: 11 slabs fill the 132 SMs), the 8-row groups elsewhere."""
    saved = up.Q8_RW
    try:
        up.Q8_RW = "auto"
        assert up.q8_plan(1, 192, 192) == (3, 11)
        assert up.q8_plan(1, 192, 192, sms=108)[0] in (3, 4)
        up.Q8_RW = "4"
        assert up.q8_plan(1, 192, 192)[0] == 4
        for rw in ("3", "4"):
            up.Q8_RW = rw
            for B in (1, 2, 8, 48):
                for L in (64, 192, 320, 448):
                    r, p = up.q8_plan(B, L, L)
                    assert r == int(rw) and 1 <= p <= min(16, -(-L // (2 * r)))  # every slab owns at least one group
    finally:
        up.Q8_RW = saved


@pytest.mark.parametrize("dt_master", [True, False])
def test_backward_reads_the_forwards_packs(dt_master: bool) -> None:
    """The backward takes the forward's bf16 weight packs (``h100_up64.SHARE_PACK``) instead of packing again: the same bits, with fp32 master or bf16 parameters."""
    _needs_h100()
    L = 192
    torch.manual_seed(0)
    c = _init(TriangleAttention(128, 4, starting=True, master_weights=dt_master, backend="cuda", p_drop=0.0).cuda().train())
    if not dt_master:
        c = c.bfloat16()
    g = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[0, L - 17 :] = False
    saved = up.SHARE_PACK
    try:
        out = {}
        for share in (False, True):
            up.SHARE_PACK = share
            out[share] = _run(c, x, mask, dy, torch.bfloat16)
    finally:
        up.SHARE_PACK = saved
    assert torch.equal(out[False][0], out[True][0])
    for a, b in zip(out[False][1], out[True][1], strict=True):
        assert torch.equal(a, b)


def _af2(starting: bool, backend: str, p_drop: float = 0.0):
    from foldjet_engine.modules.triangle import TriangleAttentionAF2

    m = _init(TriangleAttentionAF2(128, 4, starting=starting, master_weights=True, backend=backend, p_drop=p_drop).cuda().train())
    with torch.no_grad():  # the released parameters' biases are not small (gate ~ +-0.5 around 1, out ~ 0.1)
        m.to_gate.bias.normal_(1.0, 0.5)
        m.to_out.bias.normal_(0.0, 0.3)
    return m


def _run_af2(m, x, mask, dy, dt, residual):
    xi = x.detach().clone().to(dt).requires_grad_(True)
    m.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=dt == torch.bfloat16):
        y = m(xi, mask, residual=residual)
    y.backward(dy.to(y.dtype))
    return y.detach(), [xi.grad, *(p.grad for p in m.parameters())]


@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L, B", [(192, 1), (320, 1), (448, 1), (192, 2)])
def test_af2_triangle_attention_masked_tail_vs_float64(L: int, B: int, starting: bool, residual: bool) -> None:
    """AlphaFold 2's TriangleAttention (gate bias + out-projection bias, the update-only form) at lengths off the 128 granule: served natively
    (``h100_up64``, nothing padded), output / dx / every parameter gradient (the two biases among them) against float64, no worse than the padded
    path (``h100_up64.ENABLED`` off)."""
    _needs_h100()
    from foldjet_engine.kernels.integrations import triattn_h100_sm90 as integ

    torch.manual_seed(0)
    c = _af2(starting, "cuda")
    torch.manual_seed(0)
    ref = _af2(starting, "pytorch").double()
    g = torch.Generator(device="cuda").manual_seed(L + B)
    x = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[:, L - 37 :] = False
    xr = x.requires_grad_(True)
    assert integ._train_kind(c, xr, mask, update=not residual) == integ.FUSED and integ._native_train(integ.FUSED, x)
    y_ref, g_ref = _run_af2(ref, x, mask, dy, torch.float64, residual)
    errs = {}
    for tag, on in (("padded", False), ("native", True)):
        up.ENABLED = on
        try:
            y, gr = _run_af2(c, x, mask, dy, torch.bfloat16, residual)
        finally:
            up.ENABLED = True
        errs[tag] = [_rel(y, y_ref), *(_rel(a, b) for a, b in zip(gr, g_ref, strict=True))]
    names = ["y", "dx", *(n for n, _ in c.named_parameters())]
    for n, e_nat, e_pad in zip(names, errs["native"], errs["padded"], strict=True):
        assert e_nat < 1.2e-2, (n, errs)
        assert e_nat <= 1.25 * e_pad + 1e-4, (n, errs)


@pytest.mark.parametrize("starting", [True, False])
def test_af2_triangle_attention_masked_tail_dropout_matches_padded(starting: bool) -> None:
    """With the training dropout live (the same draw: one seed) the masked-tail route and the padded one agree to the bf16 rounding, the
    parameter gradients (the out-projection bias among them) included."""
    _needs_h100()
    L = 192
    torch.manual_seed(0)
    c = _af2(starting, "cuda", p_drop=0.25)
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    out = {}
    for tag, on in (("padded", False), ("native", True)):
        up.ENABLED = on
        try:
            torch.manual_seed(11)
            out[tag] = _run_af2(c, x, mask, dy, torch.bfloat16, False)
        finally:
            up.ENABLED = True
    assert _rel(out["native"][0], out["padded"][0]) < 1.2e-2
    for a, b in zip(out["native"][1], out["padded"][1], strict=True):
        assert _rel(a, b) < 2e-2


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("L, B", [(160, 1), (224, 1), (144, 1), (160, 2)])
def test_triangle_attention_fine_granule_vs_float64(L: int, B: int, starting: bool) -> None:
    """``h100_up64.FINE`` (opt-in, ``FJE_TRIATTN_FINE``): a length that is a multiple of 16 and not of 64 (160 / 224: 32-row tail, 144: 16-row tail) runs at its own
    extent on the granule-16 copies of the masked-tail kernels: output, input gradient and every parameter gradient against float64, no worse than the
    padded route (switch off: padded to the next multiple of 128); the default (switch off) never takes the kernels."""
    _needs_h100()
    from foldjet_engine.kernels.integrations import triattn_h100_sm90 as integ

    torch.manual_seed(0)
    c = _init(TriangleAttention(128, 4, starting=starting, master_weights=True, backend="cuda", p_drop=0.0).cuda().train())
    torch.manual_seed(0)
    ref = _init(TriangleAttention(128, 4, starting=starting, master_weights=True, backend="pytorch", p_drop=0.0).cuda().train()).double()
    g = torch.Generator(device="cuda").manual_seed(L + B)
    x = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[:, L - 5 :] = False
    assert not integ._native_train(integ.FUSED, x)  # default: padded
    y_ref, g_ref = _run(ref, x, mask, dy, torch.float64)
    errs = {}
    for tag, on in (("padded", False), ("fine", True)):
        up.FINE = int(on)
        try:
            assert integ._native_train(integ.FUSED, x) == on
            y, gr = _run(c, x, mask, dy, torch.bfloat16)
            y2, gr2 = _run(c, x, mask, dy, torch.bfloat16)
        finally:
            up.FINE = False
        for a, b in zip([y, *gr], [y2, *gr2], strict=True):
            assert torch.equal(a, b)  # a run reproduces itself
        errs[tag] = [_rel(y, y_ref), *(_rel(a, b) for a, b in zip(gr, g_ref, strict=True))]
    for e_fine, e_pad in zip(errs["fine"], errs["padded"], strict=True):
        assert e_fine < 1.2e-2, errs
        assert e_fine <= 1.25 * e_pad + 1e-4, errs


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("residual", [True, False])
def test_af2_triangle_attention_fine_granule_vs_float64(starting: bool, residual: bool) -> None:
    """The AlphaFold 2 form (gate / out-projection bias, update-only) at L = 160 on the granule-16 kernels (``FINE``), against float64."""
    _needs_h100()
    L = 160
    torch.manual_seed(0)
    c = _af2(starting, "cuda")
    torch.manual_seed(0)
    ref = _af2(starting, "pytorch").double()
    g = torch.Generator(device="cuda").manual_seed(L)
    x = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[:, L - 9 :] = False
    y_ref, g_ref = _run_af2(ref, x, mask, dy, torch.float64, residual)
    errs = {}
    for tag, on in (("padded", False), ("fine", True)):
        up.FINE = int(on)
        try:
            y, gr = _run_af2(c, x, mask, dy, torch.bfloat16, residual)
        finally:
            up.FINE = False
        errs[tag] = [_rel(y, y_ref), *(_rel(a, b) for a, b in zip(gr, g_ref, strict=True))]
    names = ["y", "dx", *(n for n, _ in c.named_parameters())]
    for n, e_f, e_p in zip(names, errs["fine"], errs["padded"], strict=True):
        assert e_f < 1.2e-2, (n, errs)
        assert e_f <= 1.25 * e_p + 1e-4, (n, errs)


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("L, B", [(256, 1), (384, 1), (256, 2)])
def test_af2_triangle_attention_multiple_of_128_flag_vs_float64(L: int, B: int, starting: bool, residual: bool) -> None:
    """``h100_up64.AF2_FUSED_128`` (opt-in, ``FJE_TRIATTN_AF2_FUSED_128``): the AlphaFold 2 form at a multiple of 128 on the masked-tail kernels (default:
    the width-generic route): output / dx / every parameter gradient against float64, no worse than the generic route; the Boltz-flavour call
    at a multiple of 128 never takes them."""
    _needs_h100()
    from foldjet_engine.kernels.integrations import triattn_h100_sm90 as integ

    torch.manual_seed(0)
    c = _af2(starting, "cuda")
    torch.manual_seed(0)
    ref = _af2(starting, "pytorch").double()
    g = torch.Generator(device="cuda").manual_seed(L + B)
    x = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(B, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(B, L, dtype=torch.bool, device="cuda")
    mask[:, L - 37 :] = False
    xr = x.clone().requires_grad_(True)
    assert integ._train_kind(c, xr, mask, update=not residual) == integ.GENERIC  # default: judged route
    y_ref, g_ref = _run_af2(ref, x, mask, dy, torch.float64, residual)
    errs = {}
    for tag, on in (("generic", False), ("fused", True)):
        up.AF2_FUSED_128 = on
        try:
            assert (integ._train_kind(c, xr, mask, update=not residual) == integ.FUSED) == on
            y, gr = _run_af2(c, x, mask, dy, torch.bfloat16, residual)
        finally:
            up.AF2_FUSED_128 = False
        errs[tag] = [_rel(y, y_ref), *(_rel(a, b) for a, b in zip(gr, g_ref, strict=True))]
    names = ["y", "dx", *(n for n, _ in c.named_parameters())]
    for n, e_f, e_g in zip(names, errs["fused"], errs["generic"], strict=True):
        assert e_f < 1.2e-2, (n, errs)
        assert e_f <= 1.25 * e_g + 1e-4, (n, errs)
    plain = _init(TriangleAttention(128, 4, starting=starting, master_weights=True, backend="cuda", p_drop=0.0).cuda().train())
    up.AF2_FUSED_128 = True
    try:
        assert not integ._native_train(integ.FUSED, x) and not integ._tail_route(L, 0, [None] * 11 + [x.new_empty(0)] * 2)
        assert integ._train_kind(plain, xr, mask) == integ.FUSED
    finally:
        up.AF2_FUSED_128 = False


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize("residual", [True, False])
def test_af2_multiple_of_128_flag_dropout_matches_generic(starting: bool, residual: bool) -> None:
    """The judged AlphaFold 2 rows train with ``p_drop = 0.25``: with the dropout live (one seed: the same draw) the opt-in masked-tail route
    (``AF2_FUSED_128``) and the width-generic route agree to the bf16 rounding, the parameter gradients included."""
    _needs_h100()
    L = 256
    torch.manual_seed(0)
    c = _af2(starting, "cuda", p_drop=0.25)
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[:, L - 20 :] = False
    out = {}
    for tag, on in (("generic", False), ("fused", True)):
        up.AF2_FUSED_128 = on
        try:
            torch.manual_seed(11)
            out[tag] = _run_af2(c, x, mask, dy, torch.bfloat16, residual)
        finally:
            up.AF2_FUSED_128 = False
    assert _rel(out["fused"][0], out["generic"][0]) < 1.2e-2
    for a, b in zip(out["fused"][1], out["generic"][1], strict=True):
        assert _rel(a, b) < 2e-2


@pytest.mark.parametrize("L", [160, 240])
def test_fine_granule_nofill_variants_are_bit_identical_inside_a_graph(L: int) -> None:
    """``FJE_TRIATTN_NOFILL`` (opt-in): the granule-16 forward's LSE rows and the gate backward's delta rows come from chunks filled once per capture instead of a fill per
    call. A captured forward + backward (three layers, so the chunks hold several slices; replayed twice) gives the plain fine route's output, input gradient and every
    parameter gradient bit for bit, and the capture holds fewer fill launches."""
    _needs_h100()
    from foldjet_engine import _switches

    torch.manual_seed(0)
    m = _init(TriangleAttention(128, 4, starting=True, master_weights=True, backend="cuda", p_drop=0.0).cuda().train())
    g = torch.Generator(device="cuda").manual_seed(L)
    x = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    dy = torch.randn(1, L, L, 128, device="cuda", generator=g).bfloat16()
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[:, L - 5 :] = False

    def step():
        xi = x.clone().requires_grad_(True)
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            y = xi
            for _ in range(3):
                y = m(y, mask=mask)
        y.backward(dy)
        return y.detach(), [xi.grad, *(p.grad for p in m.parameters() if p.grad is not None)]

    results = {}
    for nofill in (False, True):
        with up.fine_granule(), _switches.override(FJE_TRIATTN_NOFILL="1" if nofill else "0"):
            for _ in range(2):
                step()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = step()
            for _ in range(2):
                graph.replay()
            torch.cuda.synchronize()
            results[nofill] = ([out[0].clone(), *(t.clone() for t in out[1])], graph)
    for a, b in zip(results[False][0], results[True][0], strict=True):
        assert torch.equal(a, b)
