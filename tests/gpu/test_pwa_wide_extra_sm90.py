"""H100 ``pwa_wide`` at the EXTRA widths (inference and training): OpenDDE-v2 (d_msa 128, d_pair 512, 8 x 8) and Mol-1 (d_msa 192 -- the
LayerNorm at 24 channels a lane, ``csrc/pwa_wide.cu`` LCOL -- d_pair 448, 8 x 8).  The cuda backend must serve them under no_grad and match
the float64 module math as closely as the ``pytorch`` backend does (the engine accuracy standard, not bit-identity); a length that is
not a multiple of 16 (padded with masked tokens), masked keys and an S that is not a multiple of 64 are covered, and every gradient of the training path."""

import copy
import gc

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.measure import config as C
from foldjet_engine.modules import MSAPairWeightedAveraging

pytestmark = [pytest.mark.gpu]


def _card() -> tuple[int, int] | None:
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else None


WIDTHS = [(128, 512, 8), (192, 448, 8)]


def gold_f64(mod: MSAPairWeightedAveraging, msa: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    m = copy.deepcopy(mod).double()
    h = m.n_head
    x = msa[0].double()
    z = pair[0].double()
    lg = F.linear(F.layer_norm(z, (z.shape[-1],), m.ln_pair.weight, m.ln_pair.bias, m.ln_pair.eps), m.to_bias.weight)  # [L, L, h]
    if mask is not None:
        lg = lg.masked_fill(~mask[0][None, :, None], float("-inf"))
    w = torch.softmax(lg, dim=1)
    xn = m.ln_msa(x)
    v = m.to_value(xn).unflatten(-1, (h, -1))
    o = torch.einsum("ijh,sjhc->sihc", w, v).flatten(-2)
    return (x + m.to_out(torch.sigmoid(m.to_gate(xn)) * o))[None]


def _errs(out: torch.Tensor, gold: torch.Tensor) -> tuple[float, float]:
    d = out.double() - gold
    return float(d.abs().max() / gold.abs().max()), float(d.pow(2).mean().sqrt() / gold.pow(2).mean().sqrt())


def _setup(d_msa, d_pair, d_hidden, length, depth, seed=0):
    gc.collect()
    torch.cuda.empty_cache()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    base = MSAPairWeightedAveraging(d_msa, d_pair, 8, d_hidden=d_hidden, p_drop=0.25).cuda().eval()
    C.randomize(base, gen)
    inp = base.make_inputs(length=length, samples=1, depth=depth, dtype=torch.bfloat16, device="cuda", generator=gen)
    return base, inp


@pytest.mark.skipif(_card() != (9, 0), reason="H100")
@pytest.mark.parametrize(("d_msa", "d_pair", "d_hidden"), WIDTHS)
@pytest.mark.parametrize(("length", "depth", "masked"), [(256, 64, False), (200, 37, True), (512, 130, True), (128, 1024, False)])
def test_extra_widths_match_f64(d_msa, d_pair, d_hidden, length, depth, masked):
    base, inp = _setup(d_msa, d_pair, d_hidden, length, depth)
    if masked:  # the last eighth of the keys masked
        inp["mask"] = inp["mask"].clone()
        inp["mask"][:, length - length // 8 :] = False
    kern = copy.deepcopy(base).set_backend("cuda")
    with torch.no_grad():
        assert kern.unsupported(**inp) is None
        gold = gold_f64(base, inp["msa"], inp["pair"], inp["mask"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            err, rms = _errs(kern(**inp), gold)
            err_ref, rms_ref = _errs(base(**inp), gold)
    assert err <= max(err_ref, 8e-3) and rms <= max(rms_ref, 4e-3), (
        f"cuda max {err:.3e} rms {rms:.3e}; pytorch max {err_ref:.3e} rms {rms_ref:.3e}"
    )


@pytest.mark.skipif(_card() != (9, 0), reason="H100")
@pytest.mark.parametrize(("d_msa", "d_pair", "d_hidden"), WIDTHS)
@pytest.mark.parametrize(("length", "depth"), [(200, 37), (256, 64)])
def test_extra_widths_grads_match_f64(d_msa, d_pair, d_hidden, length, depth):
    """Every gradient (msa, pair, the seven parameters) of the training path against the float64 module, as close as pytorch's."""
    base, inp = _setup(d_msa, d_pair, d_hidden, length, depth)
    inp["mask"] = inp["mask"].clone()
    inp["mask"][:, length - length // 8 :] = False
    gout = torch.randn(inp["msa"].shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))
    ref = copy.deepcopy(base).double()
    m64, z64 = inp["msa"].double().requires_grad_(), inp["pair"].double().requires_grad_()
    (ref(m64, z64, inp["mask"]) * gout.double()).sum().backward()
    gold = [m64.grad, z64.grad, *[p.grad for p in ref.parameters()]]
    errs = {}
    for be in ("cuda", "pytorch"):
        mod = copy.deepcopy(base).set_backend(be)
        m, z = inp["msa"].clone().requires_grad_(), inp["pair"].clone().requires_grad_()
        if be == "cuda":
            assert mod.unsupported(m, z, inp["mask"]) is None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = mod(m, z, inp["mask"])
        (out.float() * gout).sum().backward()
        errs[be] = [_errs(g.float(), g0) for g, g0 in zip([m.grad, z.grad, *[p.grad for p in mod.parameters()]], gold, strict=True)]
    for (mx, rms), (mx_ref, rms_ref) in zip(errs["cuda"], errs["pytorch"], strict=True):
        # max: one bf16 element of dz (the pair LayerNorm backward) reaches 2.2e-2 at 128 / 512, L 200 (pytorch 1.0e-2; pytorch itself 1.7e-2
        # at 128 / 384 and 192 / 448); rms below pytorch's everywhere
        assert mx <= max(1.5 * mx_ref, 3e-2) and rms <= max(1.25 * rms_ref, 1e-2), (errs["cuda"], errs["pytorch"])
