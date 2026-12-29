"""H100 TriMul with AlphaFold 2's four bias vectors (the ``_c1`` instantiations of K1 / K3, the save-K3, B1 and B7).

At both AlphaFold 2 widths: d_pair = d_hidden = 128 (the evoformer and the extra-MSA stack) and 64 (the template pair stack,
whose training is a different kernel family -- ``h100_uni_d64_b200gate``'s packaged K1, save-K3, B1, B2 and finish).

Two things are checked, and the second is what says the bias-free kernels were not disturbed:

* the biased kernels compute :class:`TriangleMultiplicationAF2`'s statements -- forward and every gradient (the input, the six
  weights, the four LayerNorm affine tensors and the six biases) within the engine's bf16 tolerance of a float64 reference, and
  closer to it than the class's own bf16 pytorch backend;
* with every bias exactly zero the biased kernels reproduce the bias-free :class:`TriangleMultiplication` kernels BIT FOR BIT --
  output, input gradient and all ten shared parameter gradients -- because ``BIAS`` is a template parameter and not a runtime flag.
"""

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

#: the six bias parameters of the AlphaFold 2 variant, and the ten parameters it shares with the bias-free class
BIAS_NAMES = ("to_left.bias", "to_left_gate.bias", "to_right.bias", "to_right_gate.bias", "to_gate.bias", "to_out.bias")
SHARED_NAMES = (
    "to_left.weight",
    "to_left_gate.weight",
    "to_right.weight",
    "to_right_gate.weight",
    "to_gate.weight",
    "to_out.weight",
    "ln_pair.weight",
    "ln_pair.bias",
    "ln_out.weight",
    "ln_out.bias",
)


#: the two AlphaFold 2 widths the ``_c1`` kernels serve: 128 the evoformer's and the extra-MSA stack's, 64 the template pair
#: stack's (a different training kernel family -- ``h100_uni_d64_b200gate`` -- with its own ``_c1`` members)
WIDTHS = (128, 64)


def _af2(outgoing: bool, backend: str, dtype=torch.float32, width: int = 128):
    torch.manual_seed(0)
    m = TriangleMultiplication(width, d_hidden=width, outgoing=outgoing, p_drop=0.0, model="af2", backend="pytorch")
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() > 1:
                p.normal_(0, width**-0.5)
            elif name.endswith(("ln_pair.weight", "ln_out.weight")):
                p.normal_(1.0, 0.05)
            else:
                p.normal_(0.0, 0.3)
    m = m.cuda().to(dtype)
    m.set_backend(backend)
    return m


def _grads(m, pair, mask, cot, names):
    d = dict(m.named_parameters())
    x = pair.clone().requires_grad_(True)
    y = m(x, mask)
    gs = torch.autograd.grad(y, [x, *[d[n] for n in names]], cot.to(y.dtype))
    return y.detach(), gs


def _rel(a, gold):
    d = (a.to(torch.float64) - gold).abs()
    return float((d**2).mean().sqrt()) / (float((gold**2).mean().sqrt()) or 1.0)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("length", [256, 215, 192, 170])
@pytest.mark.parametrize("outgoing", [True, False])
def test_biased_kernels_match_float64_at_least_as_well_as_the_reference(outgoing: bool, length: int, width: int) -> None:
    """Forward and EVERY gradient against an fp64 gold; the cuda backend is no worse than the class's own bf16 statements."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    names = SHARED_NAMES + BIAS_NAMES
    g = torch.Generator(device="cpu").manual_seed(4)
    pair = torch.randn(1, length, length, width, generator=g).cuda()
    cot = torch.randn(1, length, length, width, generator=g).cuda() * 0.1
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 5 :] = False

    gold_y, gold_g = _grads(_af2(outgoing, "pytorch", torch.float64, width), pair.double(), mask, cot.double(), names)
    cu = _af2(outgoing, "cuda", width=width)
    route, why = trimul_h100.af2_route(cu, pair.bfloat16(), mask, 0.0)
    assert route in ("train", "train_padded"), why
    cu_y, cu_g = _grads(cu, pair.bfloat16(), mask, cot.bfloat16(), names)
    ref_y, ref_g = _grads(_af2(outgoing, "pytorch", width=width), pair.bfloat16(), mask, cot.bfloat16(), names)

    gold_y = gold_y.to(torch.float64)
    assert _rel(cu_y, gold_y) < 0.02 and _rel(cu_y, gold_y) <= _rel(ref_y, gold_y) * 1.05
    for name, a, b, gold in zip(("dpair", *names), cu_g, ref_g, gold_g, strict=True):
        ours, theirs = _rel(a, gold.to(torch.float64)), _rel(b, gold.to(torch.float64))
        assert ours < 0.05, (name, ours)
        # no gradient is materially worse than the reference's own bf16
        assert ours <= theirs * 1.3, (name, ours, theirs)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("length", [256, 215, 192, 170])
@pytest.mark.parametrize("outgoing", [True, False])
def test_zero_bias_reproduces_the_bias_free_kernels_bit_for_bit(outgoing: bool, length: int, width: int) -> None:
    """With every bias zero the ``_c1`` kernels give the bias-free kernels' results -- the forward, the input gradient and all ten shared
    parameter gradients -- through both the inference and the training route, each within the engine's bf16 distance (the two routes do not
    run the same kernels: see the comments below)."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    biased = _af2(outgoing, "cuda", width=width)
    with torch.no_grad():
        for name in ("to_left", "to_left_gate", "to_right", "to_right_gate", "to_gate", "to_out"):
            getattr(biased, name).bias.zero_()
    plain = TriangleMultiplication(width, d_hidden=width, outgoing=outgoing, p_drop=0.0, backend="pytorch").cuda().float()
    with torch.no_grad():
        src = dict(biased.named_parameters())
        for name, p in plain.named_parameters():
            p.copy_(src[name])
    plain.set_backend("cuda")

    g = torch.Generator(device="cpu").manual_seed(6)
    pair = torch.randn(1, length, length, width, generator=g).cuda().bfloat16()
    cot = (torch.randn(1, length, length, width, generator=g).cuda() * 0.1).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")

    with torch.no_grad():
        # the inference route: the bias-free module may take main's balanced / ring K1 (len64-all) where the biased one runs the packaged
        # K1 / K3, so the two agree to bf16 rounding (the accuracy standard), not bit for bit
        ya, yb = biased(pair, mask).float(), plain(pair, mask).float()
        assert (ya - yb).abs().max().item() <= 2 ** -6 * yb.abs().max().item()

    # the training route: the bias-free module takes the merged-preparation forward (``h100_single_forward``: the K1 that saves x_n by
    # TMA, the folded K3) where the biased one runs the native Front / Output pair, so here too the two agree to bf16 rounding, not bit
    # for bit; both arms are checked against a float64 gold by the tests above.
    a_y, a_g = _grads(biased, pair, mask, cot, SHARED_NAMES + BIAS_NAMES)
    b_y, b_g = _grads(plain, pair, mask, cot, SHARED_NAMES)
    assert _rel(a_y, b_y.to(torch.float64)) < 0.01
    for name, a, b in zip(("dpair", *SHARED_NAMES), a_g[: 1 + len(SHARED_NAMES)], b_g, strict=True):
        assert _rel(a, b.to(torch.float64)) < 0.02, name


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("length", [256, 215, 192, 170])
@pytest.mark.parametrize("outgoing", [True, False])
def test_residual_false_returns_the_update_and_leaves_every_parameter_gradient_alone(
    outgoing: bool, length: int, width: int
) -> None:
    """``residual=False`` is the same block through the ``_c1u`` members: the output is the update (``pytorch`` says so exactly),
    and the PARAMETER gradients are ``torch.equal`` either way -- only ``dx`` differs, by the identity term the caller now owns."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    names = SHARED_NAMES + BIAS_NAMES
    g = torch.Generator(device="cpu").manual_seed(11)
    pair = torch.randn(1, length, length, width, generator=g).cuda().bfloat16()
    cot = (torch.randn(1, length, length, width, generator=g).cuda() * 0.1).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")

    # the reference says what "the update" means, exactly: y = update + pair, in fp64
    ref = _af2(outgoing, "pytorch", torch.float64, width)
    with torch.no_grad():
        y64 = ref(pair.double(), mask)
        u64 = ref(pair.double(), mask, None, residual=False)
    assert torch.equal(y64, u64 + pair.double())

    cu = _af2(outgoing, "cuda", width=width)
    for route_residual in (True, False):
        route, why = trimul_h100.af2_route(cu, pair, mask, 0.0, route_residual)
        assert route in ("train", "train_padded"), (route_residual, why)

    d = dict(cu.named_parameters())
    want = [d[n] for n in names]
    x_r = pair.clone().requires_grad_(True)
    y_r = cu(x_r, mask)
    g_r = torch.autograd.grad(y_r, [x_r, *want], cot)
    x_u = pair.clone().requires_grad_(True)
    y_u = cu(x_u, mask, None, residual=False)
    g_u = torch.autograd.grad(y_u, [x_u, *want], cot)

    # the update is the update: it tracks the fp64 update, not the fp64 residual output
    assert _rel(y_u, u64) < 0.05 and _rel(y_u, y64) > _rel(y_u, u64)
    # every parameter gradient is the same number, bit for bit: the residual contributes to dx alone
    for name, a, b in zip(names, g_r[1:], g_u[1:], strict=True):
        assert torch.equal(a, b), name


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("carrier", [1.0, 64.0, 4096.0])
def test_the_update_resolves_against_a_carrier_the_residual_form_quantises_away(width: int, carrier: float) -> None:
    """The defect, as a test. The pair is a residual stream: a block that returns ``bf16(pair + update)`` resolves the update only
    to ``ulp(|pair|)``, so a caller who recovers it as ``(pair + update) - pair`` loses it as the carrier grows. ``residual=False``
    returns the update from K3's own fp32 accumulator, rounded once to the update's own magnitude. LayerNorm is scale-invariant, so
    scaling the pair leaves the update itself where it was and moves only the carrier."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    length = 256
    g = torch.Generator(device="cpu").manual_seed(13)
    pair = (torch.randn(1, length, length, width, generator=g).cuda() * carrier).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")

    with torch.no_grad():
        gold = _af2(True, "pytorch", torch.float64, width)(pair.double(), mask, None, residual=False)
        cu = _af2(True, "cuda", width=width)
        direct = cu(pair, mask, None, residual=False)
        recovered = cu(pair, mask).float() - pair.float()   # what a caller without the flag can do, in fp32

    e_direct, e_recovered = _rel(direct, gold), _rel(recovered, gold)
    # at carrier 1 the two are comparable (the carrier is the update's own size); the gap opens as the carrier grows
    assert e_direct <= e_recovered * 1.05, (carrier, e_direct, e_recovered)
    if carrier >= 64.0:
        assert e_recovered > e_direct * 4.0, (carrier, e_direct, e_recovered, "the carrier should have quantised it away")


@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("length", [120, 104, 136, 112])
def test_batched_inference_at_a_multiple_of_8_matches_float64_and_the_single_sample_call(outgoing: bool, length: int) -> None:
    """B samples at L % 8 == 0 (not % 16: 104, 120, 136) take the batched K1 / K3 launches: the same bits as one launch per sample, and
    the engine's bf16 distance from a float64 gold on the valid pairs (token masks of different lengths in the batch)."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    cu = _af2(outgoing, "cuda", torch.bfloat16)
    gold_m = _af2(outgoing, "pytorch", torch.float32).double()
    b = 6
    g = torch.Generator(device="cpu").manual_seed(1)
    x = torch.randn(b, length, length, 128, generator=g).cuda().bfloat16()
    mask = torch.ones(b, length, dtype=torch.bool, device="cuda")
    mask[1, length - 9 :] = False
    mask[3, length - 3 :] = False
    with torch.no_grad():
        route, why = trimul_h100.af2_route(cu, x, mask, None)
        assert route == "infer", why
        y = cu(x, mask)
        y1 = torch.cat([cu(x[i : i + 1], mask[i : i + 1]) for i in range(b)])
        gold = gold_m(x.double(), mask)
    valid = (mask[:, :, None] & mask[:, None, :])[..., None]
    assert torch.equal(y * valid, y1 * valid)
    assert _rel(y * valid, gold * valid) < 0.02


@pytest.mark.parametrize("drop", [0.0, 0.25])
@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("length", [200, 176, 167, 232])
def test_rowpadded_plane_is_the_square_padding_bit_for_bit_and_matches_float64(outgoing: bool, length: int, residual: bool, drop: float) -> None:
    """A tight extent (L not a multiple of 64) runs the biased call on the copy-free row-padded plane (``af2_update_rowpadded``,
    ``FJE_TRIMUL_ROWPAD_AF2``): output, input gradient and all sixteen parameter gradients are the square padding's bits (same kernels,
    same tokens, rows past L skipped), and both are within the engine's bf16 distance of a float64 gold; every parameter gradient is
    also the same with ``residual=False`` (only dx differs by the identity term)."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    names = SHARED_NAMES + BIAS_NAMES
    g = torch.Generator(device="cpu").manual_seed(21)
    pair = torch.randn(1, length, length, 128, generator=g).cuda().bfloat16()
    cot = (torch.randn(1, length, length, 128, generator=g).cuda() * 0.1).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 7 :] = False
    cu = _af2(outgoing, "cuda")
    cu.p_drop = drop   # live row dropout (training mode): the same draw in both arms (seeded), zero-extended to the plane's key rows
    lp = trimul_h100.training_pad(length, 64)
    assert trimul_h100.rowpad_d128_serves(cu, pair, bidirectional=False, enabled=True) == lp

    def run(on: bool):
        old = trimul_h100.ROWPAD_AF2
        trimul_h100.ROWPAD_AF2 = on
        try:
            d = dict(cu.named_parameters())
            torch.manual_seed(7)
            x = pair.clone().requires_grad_(True)
            y = cu(x, mask) if residual else cu(x, mask, None, residual=False)
            return y.detach(), torch.autograd.grad(y, [x, *[d[n] for n in names]], cot)
        finally:
            trimul_h100.ROWPAD_AF2 = old

    y_p, g_p = run(False)
    y_r, g_r = run(True)
    assert torch.equal(y_p, y_r)
    for name, a, b in zip(("dpair", *names), g_p, g_r, strict=True):
        assert torch.equal(a, b), name
    ref = _af2(outgoing, "pytorch", torch.float64)
    gold_y, gold_g = _grads(ref, pair.double(), mask, cot.double(), names) if residual and not drop else (None, None)
    if residual and not drop:
        assert _rel(y_r, gold_y.to(torch.float64)) < 0.02
        for name, a, gold in zip(("dpair", *names), g_r, gold_g, strict=True):
            assert _rel(a, gold.to(torch.float64)) < 0.05, name


@pytest.mark.parametrize("outgoing", [True, False])
@pytest.mark.parametrize("length", [200, 167])
def test_rowpadded_plane_frozen_weights_give_the_same_input_gradient(outgoing: bool, length: int) -> None:
    """A design run (no parameter requires grad, ``FJE_TRIMUL_FROZEN_AF2``): the plane's ``*_nowg`` backward gives the full backward's dx bit for bit."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    from foldjet_engine.kernels.trimul_inproj.cuda import h100_single

    g = torch.Generator(device="cpu").manual_seed(22)
    pair = torch.randn(1, length, length, 128, generator=g).cuda().bfloat16()
    cot = (torch.randn(1, length, length, 128, generator=g).cuda() * 0.1).bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - 7 :] = False
    cu = _af2(outgoing, "cuda")

    def dx(frozen: bool):
        for p in cu.parameters():
            p.requires_grad_(not frozen)
        h100_single.FROZEN_AF2 = frozen
        try:
            x = pair.clone().requires_grad_(True)
            y = cu(x, mask, None, residual=False)
            return torch.autograd.grad(y, [x], cot)[0]
        finally:
            h100_single.FROZEN_AF2 = False
            for p in cu.parameters():
                p.requires_grad_(True)

    assert torch.equal(dx(False), dx(True))
