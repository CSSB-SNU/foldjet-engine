"""H100 ``pwa_wide`` at the EXTRA widths (inference only): OpenDDE-v2 (d_msa 128, d_pair 512, 8 x 8) and Mol-1 (d_msa 192 -- the
LayerNorm at 24 channels a lane, ``csrc/pwa_wide.cu`` LCOL -- d_pair 448, 8 x 8).  The cuda backend must serve them under no_grad and match
the float64 module math as closely as the ``pytorch`` backend does (the engine accuracy standard, not bit-identity); a length that is
not a multiple of 16 (padded with masked tokens), masked keys and an S that is not a multiple of 64 are covered.  Grad and the live row
dropout are refused."""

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
def test_extra_widths_inference_only(d_msa, d_pair, d_hidden):
    base, inp = _setup(d_msa, d_pair, d_hidden, 64, 8)
    kern = copy.deepcopy(base).set_backend("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert "inference only" in (kern.unsupported(**inp) or "")  # grad recording
        kern.train()
        with torch.no_grad():
            assert "inference only" in (kern.unsupported(**inp) or "")  # the live row dropout
