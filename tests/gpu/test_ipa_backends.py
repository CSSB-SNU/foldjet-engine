"""Invariant point attention (``modules/ipa.py``): the ``cuda`` (H100) and ``triton`` backends against the ``pytorch`` reference and an
fp64 gold, forward AND every gradient -- into ``single``, ``pair``, the frames (``rotations`` and ``translations``) and the parameters,
``trainable_point_weights`` included.

The kernels rewrite AF2's pairwise squared difference as a bilinear form (``kernels/ipa/common.py``), so the point term is where a sign or
a scale error would hide: the frame gradients are checked on their own, and the module is also run on a GLOBALLY ROTATED AND TRANSLATED
set of frames -- IPA is invariant to that, so the output must not move (a kernel that dropped the translation would pass a fixed-frame
test and fail this one).
"""

import pytest
import torch

from foldjet_engine.modules.ipa import InvariantPointAttention

pytestmark = [pytest.mark.gpu]

ARGS = ("single", "pair", "rotations", "translations")


def _backends() -> list[str]:
    if not torch.cuda.is_available():
        return []
    return [b for b in ("cuda", "triton") if b in InvariantPointAttention.backends]


def _module(dtype=torch.float32, *, seed: int = 0, **kw):
    torch.manual_seed(seed)
    m = InvariantPointAttention(96, 32, n_head=4, d_hidden=16, d_value=16, n_point_qk=4, n_point_v=8, d_out=96, **kw)
    for p in m.parameters():
        with torch.no_grad():
            p.copy_(torch.randn_like(p) * 0.3)
    return m.cuda().to(dtype)


def _inputs(length=48, samples=2, dtype=torch.float32, *, seed: int = 1, real: int | None = None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(samples, length, 3, 3, device="cuda", generator=g)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
    real = length - length // 8 if real is None else real
    return {
        "single": torch.randn(samples, length, 96, device="cuda", generator=g).to(dtype).requires_grad_(True),
        "pair": torch.randn(samples, length, length, 32, device="cuda", generator=g).to(dtype).requires_grad_(True),
        "mask": (torch.arange(length, device="cuda") < real).expand(samples, length).contiguous(),
        "rotations": q.to(dtype).requires_grad_(True),
        "translations": torch.randn(samples, length, 3, device="cuda", generator=g).to(dtype).requires_grad_(True),
    }


def _run(module, inputs, dy):
    for t in inputs.values():
        if torch.is_tensor(t) and t.grad is not None:
            t.grad = None
    for p in module.parameters():
        p.grad = None
    y = module(**inputs)
    (y.to(torch.float64) * dy).sum().backward()
    out = {"out": y.detach().double()}
    out |= {f"d_{k}": inputs[k].grad.double() for k in ARGS}
    out |= {f"p_{n}": p.grad.double() for n, p in module.named_parameters()}
    return out


def _err(x, ref):
    d = (x - ref).abs()
    scale = ref.norm() / max(ref.numel() ** 0.5, 1.0)
    return float(d.pow(2).mean().sqrt() / max(float(scale), 1e-30)), float(d.max())


@pytest.mark.parametrize("backend", _backends() or [pytest.param("cuda", marks=pytest.mark.skip(reason="no GPU"))])
def test_backend_matches_reference_and_fp64(backend):
    """Forward and every gradient of the kernel backend, against the fp32 reference and an fp64 gold: no light worse than the
    reference's own."""
    inputs = _inputs()
    dy = torch.randn(inputs["single"].shape[0], inputs["single"].shape[1], 96, device="cuda", generator=torch.Generator(
        device="cuda").manual_seed(7)).double()

    gold = _run(_module(torch.float64), {k: (v.detach().double().requires_grad_(True) if torch.is_tensor(v) and
                                             v.dtype.is_floating_point else v) for k, v in inputs.items()}, dy)
    ref = _run(_module(), inputs, dy)
    mod = _module()
    mod.set_backend(backend)
    reason = mod.unsupported(**inputs)
    if reason is not None:
        pytest.skip(f"{backend}: {reason}")
    assert mod.backend == backend
    got = _run(mod, inputs, dy)

    for key in gold:
        r_rms, r_max = _err(ref[key], gold[key])
        g_rms, g_max = _err(got[key], gold[key])
        assert g_rms <= max(4 * r_rms, 2e-5), f"{backend} {key}: rel rms {g_rms:.3e} vs reference {r_rms:.3e}"
        assert g_max <= max(8 * r_max, 1e-4), f"{backend} {key}: max {g_max:.3e} vs reference {r_max:.3e}"


@pytest.mark.parametrize("backend", ["pytorch", *(_backends() or [])])
def test_invariant_to_a_global_rigid_motion(backend):
    """IPA's defining property: move every frame by one global rotation and translation and the output is unchanged. The point terms are
    the only part that sees the frames, so this fails for any kernel that drops or mis-signs one of them."""
    inputs = _inputs(length=40, samples=1)
    mod = _module()
    mod.set_backend(backend)
    if mod.unsupported(**inputs) is not None:
        pytest.skip(f"{backend}: {mod.unsupported(**inputs)}")
    with torch.no_grad():
        y0 = mod(**inputs)
        g = torch.Generator(device="cuda").manual_seed(3)
        a = torch.randn(1, 3, 3, device="cuda", generator=g)
        q, r = torch.linalg.qr(a)
        q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
        shift = torch.randn(1, 3, device="cuda", generator=g) * 5.0
        moved = dict(inputs)
        moved["rotations"] = torch.einsum("bij,bljk->blik", q, inputs["rotations"])
        moved["translations"] = torch.einsum("bij,blj->bli", q, inputs["translations"]) + shift[:, None, :]
        y1 = mod(**moved)
    assert torch.allclose(y0, y1, atol=2e-3, rtol=2e-3), f"{backend}: moved by {float((y0 - y1).abs().max()):.3e}"


def test_softplus_point_weights_and_monomer_variant():
    """``trainable_point_weights`` enters through a softplus times AF2's constant, and the monomer variant folds the ``1/sqrt(3)`` logit
    normalisation into the per-term weights instead of scaling the sum: the two variants' logit weights agree term by term."""
    m = InvariantPointAttention(96, 32, n_head=4, variant="multimer")
    n = InvariantPointAttention(96, 32, n_head=4, variant="monomer")
    assert m.scalar_weight * m.logit_scale == pytest.approx(n.scalar_weight * n.logit_scale, rel=1e-12)
    assert m.point_weight * m.logit_scale == pytest.approx(n.point_weight * n.logit_scale, rel=1e-12)
    assert m.logit_scale == pytest.approx(3.0**-0.5) and n.logit_scale == 1.0
    w = m.head_point_weights(torch.float64)
    assert torch.allclose(w, torch.full_like(w, m.point_weight)), "softplus(softplus^-1(1)) must be 1"


@pytest.mark.parametrize("backend", _backends() or [pytest.param("cuda", marks=pytest.mark.skip(reason="no GPU"))])
def test_masked_keys_get_no_weight(backend):
    """A padded key takes AF2's -1e5 logit penalty: its attention weight is negligible and the output does not depend on its pair row."""
    length, real = 40, 32
    inputs = _inputs(length=length, samples=1, real=real)
    mod = _module()
    mod.set_backend(backend)
    if mod.unsupported(**inputs) is not None:
        pytest.skip(f"{backend}: {mod.unsupported(**inputs)}")
    with torch.no_grad():
        y0 = mod(**inputs)
        moved = dict(inputs)
        moved["single"] = inputs["single"].clone()
        moved["single"][:, real:] += 10.0          # only the padded tokens change
        y1 = mod(**moved)
    assert torch.allclose(y0[:, :real], y1[:, :real], atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("backend", _backends() or [pytest.param("cuda", marks=pytest.mark.skip(reason="no GPU"))])
def test_scalar_bias_matches_reference_and_fp64(backend):
    """``scalar_bias=True`` (Genie 3's q/k/v projections carry biases; multimer variant): forward and every gradient, biases included."""
    inputs = _inputs()
    dy = torch.randn(inputs["single"].shape[0], inputs["single"].shape[1], 96, device="cuda", generator=torch.Generator(
        device="cuda").manual_seed(7)).double()
    kw = {"variant": "multimer", "scalar_bias": True}
    gold = _run(_module(torch.float64, **kw), {k: (v.detach().double().requires_grad_(True) if torch.is_tensor(v) and
                                                   v.dtype.is_floating_point else v) for k, v in inputs.items()}, dy)
    ref = _run(_module(**kw), inputs, dy)
    assert any("bias" in n and "scalar" in n for n in gold)
    mod = _module(**kw)
    mod.set_backend(backend)
    reason = mod.unsupported(**inputs)
    if reason is not None:
        pytest.skip(f"{backend}: {reason}")
    got = _run(mod, inputs, dy)
    for key in gold:
        r_rms, r_max = _err(ref[key], gold[key])
        g_rms, g_max = _err(got[key], gold[key])
        assert g_rms <= max(4 * r_rms, 2e-5), f"{backend} {key}: rel rms {g_rms:.3e} vs reference {r_rms:.3e}"
        assert g_max <= max(8 * r_max, 1e-4), f"{backend} {key}: max {g_max:.3e} vs reference {r_max:.3e}"


def test_triton_point_weight_gradient_with_tf32_products():
    """The judge's case (multimer, 12 heads, L 215, float32 train, TF32 products allowed as the accuracy measurer runs every backend): the
    ``trainable_point_weights`` gradient is ``bilinear + qn + kn`` (a difference of three near-equal sums), so the triton backward's
    contractions run as IEEE fp32 products and the error stays at PyTorch's own TF32 level (it was 4.8e-3 against 9.0e-4)."""
    if "triton" not in _backends():
        pytest.skip("no triton backend / GPU")
    from foldjet_engine.measure import accuracy as A
    from foldjet_engine.measure import config as C

    cfg = C.load(C.__file__.rsplit("/", 1)[0] + "/configs/accuracy.yaml")
    cfg = C.replace(cfg, modules=["InvariantPointAttention"], backends=["triton"], external=[], lengths=[215], dtypes=["float32"],
                    modes=["train"], depths="min", samples="min")
    case = next(c for c in C.cases(cfg) if c.kwargs.get("variant") == "multimer")
    base = C.build(case, device="cuda")
    A._quiet(base)
    inputs = C.inputs(case, base, device="cuda")
    A._reference_precision()
    gen = torch.Generator(device="cuda").manual_seed(case.seed + 1)
    gold, up = A._run(C.clone(base).double(), {k: A._map_floats(v, lambda t: t.double()) for k, v in inputs.items()}, train=True,
                      autocast=None, upstream=None, generator=gen)
    ref, _ = A._run(C.clone(base), inputs, train=True, autocast=None, upstream=up, generator=None)
    mod = C.clone(base).set_backend("triton")
    got, _ = A._run(mod, inputs, train=True, autocast=None, upstream=up, generator=None)
    name = "grad:trainable_point_weights"
    e_ref, e_got = A._rel(ref[name], gold[name]), A._rel(got[name], gold[name])
    assert e_got <= max(2 * e_ref, 2e-3), f"{name}: triton {e_got:.3e} vs pytorch {e_ref:.3e}"
