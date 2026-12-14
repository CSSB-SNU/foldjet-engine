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
@pytest.mark.parametrize("length", [256, 215])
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
@pytest.mark.parametrize("length", [256, 215])
@pytest.mark.parametrize("outgoing", [True, False])
def test_zero_bias_reproduces_the_bias_free_kernels_bit_for_bit(outgoing: bool, length: int, width: int) -> None:
    """With every bias zero the ``_c1`` kernels give the bias-free kernels' bits: the forward, the input gradient and all ten
    shared parameter gradients, through both the inference and the training route."""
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
        assert torch.equal(biased(pair, mask), plain(pair, mask))   # the inference route (packaged K1 / K3)

    a_y, a_g = _grads(biased, pair, mask, cot, SHARED_NAMES + BIAS_NAMES)
    b_y, b_g = _grads(plain, pair, mask, cot, SHARED_NAMES)
    assert torch.equal(a_y, b_y)
    for name, a, b in zip(("dpair", *SHARED_NAMES), a_g[: 1 + len(SHARED_NAMES)], b_g, strict=True):
        assert torch.equal(a, b), name
