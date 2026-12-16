"""AttentionPairBias inference on the RTX 5090 at the odd multiples of 64: bf16 calls of the composed path (d_pair >= 256, ``gate_bias``,
``extra_pair_bias``) run unpadded on the 64-query cores (``augmented_attention/cuda/sm80/attn_fwd_n64_sm120.cu``), with the error of the
call padded to the next multiple of 128."""

from __future__ import annotations

import typing

import pytest
import torch

from foldjet_engine.kernels.augmented_attention.cuda import sm80
from foldjet_engine.measure import config as C
from foldjet_engine.modules.attention import AttentionPairBias

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="RTX 5090 kernel"),
]


def _rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt())


@pytest.mark.parametrize("length", [64, 192, 576])
@pytest.mark.parametrize("d_single,d_pair,heads", [(384, 256, 16), (384, 384, 16), (384, 384, 8), (512, 512, 16), (384, 512, 16)])
@pytest.mark.parametrize("case", ["plain", "masked", "extra"])
def test_unpadded_call_matches_the_padded_one(
    monkeypatch: pytest.MonkeyPatch, length: int, d_single: int, d_pair: int, heads: int, case: str
) -> None:
    base: typing.Any = AttentionPairBias(d_single=d_single, d_pair=d_pair, n_head=heads).cuda().float()
    C.randomize(base, torch.Generator(device="cuda").manual_seed(0))
    stream = "token_single_extra_bias" if case == "extra" else None
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = base.make_inputs(length=length, samples=2, depth=None, dtype=torch.bfloat16, device="cuda", generator=g, stream=stream)
    inp["mask"] = (torch.arange(length, device="cuda") < length - 7).repeat(2, 1) if case == "masked" else None
    with torch.no_grad():
        ref = base.set_backend("pytorch")(**{k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in inp.items()})
    m = C.cast(base, "master").eval().set_backend("cuda")
    calls = []
    real = sm80._n64_ext
    monkeypatch.setattr(sm80, "_n64_ext", lambda: (calls.append(1), real())[1])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert m.unsupported(**inp) is None
        new = m(**inp)
        assert len(calls) == 2, "one unpadded core launch per batch row"
        monkeypatch.setattr(sm80, "native64", lambda *a: False)
        old = m(**inp)
        assert len(calls) == 2
    assert new.shape == ref.shape and bool(torch.isfinite(new.float()).all())
    assert _rms(new, ref) <= 1.1 * _rms(old, ref) + 1e-4
