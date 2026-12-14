"""The AlphaFold 2 / AlphaFold-Multimer pair variants: the selectors, the parameters AlphaFold 2 carries and the two places the
engine's layout differs from the release (the fused ``[left | right]`` projection and the incoming direction's exchange).

The numbers here are checked against statements written from AlphaFold 2's own source, not against another engine path; the
released-weight check against AlphaFold's running modules is the GPU / JAX measurement, not a unit test.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.modules.transition import Transition, TransitionAF2
from foldjet_engine.modules.triangle import (
    TriangleAttention,
    TriangleAttentionAF2,
    TriangleMultiplication,
    TriangleMultiplicationAF2,
)


def test_selectors_build_the_af2_classes() -> None:
    assert type(TriangleAttention(128, 4, model="af2")) is TriangleAttentionAF2
    assert type(TriangleMultiplication(128, model="af2")) is TriangleMultiplicationAF2
    assert type(Transition(128, 4, model="af2")) is TransitionAF2
    # the key is not shared: a TriMul "af2" must not fall back to the bias-free class
    assert type(TriangleMultiplication(128, model="protenix")) is TriangleMultiplication


def test_af2_triangle_attention_carries_only_the_release_biases() -> None:
    m = TriangleAttentionAF2(128, 4)
    assert m.to_gate.bias is not None and m.to_out.bias is not None
    assert tuple(m.to_gate.bias.shape) == (128,) and tuple(m.to_out.bias.shape) == (128,)
    assert all(lin.bias is None for lin in (m.to_query, m.to_key, m.to_value, m.to_bias))
    # AlphaFold 2's gating_b starts at 1, output_b at 0 (hk.initializers.Constant)
    assert torch.equal(m.to_gate.bias, torch.ones(128))
    assert torch.equal(m.to_out.bias, torch.zeros(128))
    # the ending node reads and biases the transposed pair: the engine's default orientation, not AlphaFold 3's
    assert m.transposed_bias is True
    assert TriangleAttentionAF2(128, 4, starting=False)._bias_untransposed is False


def test_af2_trimul_carries_the_four_bias_vectors() -> None:
    m = TriangleMultiplicationAF2(128, d_hidden=128)
    for lin in (m.to_left, m.to_right, m.to_left_gate, m.to_right_gate, m.to_out, m.to_gate):
        assert lin.bias is not None
    # projection / output_projection biases start at 0, the two gates at 1 (AlphaFold 2's bias_init=1.)
    assert torch.equal(m.to_left.bias, torch.zeros(128)) and torch.equal(m.to_out.bias, torch.zeros(128))
    assert torch.equal(m.to_left_gate.bias, torch.ones(128)) and torch.equal(m.to_gate.bias, torch.ones(128))
    # the H100 kernels carry them in their _c1 instantiations, at d_pair = d_hidden = 128 and 64 (the template pair stack)
    assert m.backends == ("pytorch", "cuda")


def test_the_bias_free_trimul_is_unchanged() -> None:
    m = TriangleMultiplication(128, d_hidden=128)
    assert all(lin.bias is None for lin in (m.to_left, m.to_right, m.to_left_gate, m.to_right_gate, m.to_out, m.to_gate))


@pytest.mark.parametrize("outgoing", [True, False])
def test_load_af2_fused_splits_and_swaps(outgoing: bool) -> None:
    """``load_af2_fused`` must reproduce AlphaFold 2's fused form exactly, including the incoming exchange
    (``kjc,kic->ijc`` = the engine's ``sum_k left_ki right_kj`` with the halves exchanged)."""
    torch.manual_seed(0)
    C, H, L = 16, 8, 5
    g = torch.Generator().manual_seed(1)
    rnd = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    proj_w, proj_b = rnd(C, 2 * H), rnd(2 * H)
    gate_w, gate_b = rnd(C, 2 * H), rnd(2 * H)
    in_s, in_o = rnd(C), rnd(C)
    out_s, out_o = rnd(H), rnd(H)
    op_w, op_b = rnd(H, C), rnd(C)
    gl_w, gl_b = rnd(C, C), rnd(C)

    m = TriangleMultiplicationAF2(C, d_hidden=H, outgoing=outgoing, p_drop=0.0).double()
    m.load_af2_fused(
        projection_weights=proj_w,
        projection_bias=proj_b,
        gate_weights=gate_w,
        gate_bias=gate_b,
        norm_in=(in_s, in_o),
        norm_out=(out_s, out_o),
        output_projection=(op_w, op_b),
        gating_linear=(gl_w, gl_b),
    )

    pair = rnd(L, L, C)
    mask = torch.ones(L, L, dtype=torch.float64)

    # AlphaFold 2's ``_fused_triangle_multiplication``, statement for statement
    x = F.layer_norm(pair, (C,), in_s, in_o, 1e-5)
    proj = mask[..., None] * (x @ proj_w + proj_b)
    proj = proj * torch.sigmoid(x @ gate_w + gate_b)
    left, right = proj[:, :, :H], proj[:, :, H:]
    eq = "ikc,jkc->ijc" if outgoing else "kjc,kic->ijc"
    t = torch.einsum(eq, left, right)
    t = F.layer_norm(t, (H,), out_s, out_o, 1e-5)
    want = pair + (t @ op_w + op_b) * torch.sigmoid(x @ gl_w + gl_b)

    got = m(pair[None], torch.ones(1, L, dtype=torch.bool))
    assert torch.allclose(got[0], want, atol=1e-10, rtol=1e-10)


def test_af2_transition_is_a_relu_mlp_with_biases() -> None:
    torch.manual_seed(0)
    C, n, L = 16, 4, 7
    g = torch.Generator().manual_seed(2)
    rnd = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    scale, offset = rnd(C), rnd(C)
    w1, b1, w2, b2 = rnd(C, n * C), rnd(n * C), rnd(n * C, C), rnd(C)

    m = Transition(C, n, model="af2").double()
    assert isinstance(m, TransitionAF2)
    with torch.no_grad():
        m.ln_in.weight.copy_(scale)
        m.ln_in.bias.copy_(offset)
        m.expand.weight.copy_(w1.T)
        m.expand.bias.copy_(b1)
        m.squeeze.weight.copy_(w2.T)
        m.squeeze.bias.copy_(b2)

    x = rnd(L, C)
    h = F.layer_norm(x, (C,), scale, offset, 1e-5)
    want = x + (torch.relu(h @ w1 + b1) @ w2 + b2)
    assert torch.allclose(m(x), want, atol=1e-10, rtol=1e-10)
    # and it is NOT the SwiGLU Transition
    assert not hasattr(m, "expand_a")


def test_af2_rows_are_in_the_requirements() -> None:
    from pathlib import Path

    import foldjet_engine.kernels as kernels

    # foldjet_engine is a namespace package (docs/modules.md): locate the file from the kernels package's own path
    text = (Path(kernels.__path__[0]).parent / "requirements" / "requirements_module.csv").read_text()
    for name in ("TriangleAttentionAF2", "TriangleMultiplicationAF2", "TransitionAF2"):
        assert f"\n{name},af2," in text, name
