"""Token DiT inference on the RTX 5090 at the odd multiples of 64: bf16 calls run unpadded (the 64-query cores of
``augmented_attention/cuda/sm80/attn_fwd_n64_sm120.cu``, and of ``bias_only_dit/cuda/sm80/pv_gate_n64_sm120.cu`` for the bias-only block)."""

from __future__ import annotations

import typing

import pytest
import torch

from foldjet_engine.kernels.augmented_attention.cuda import sm80
from foldjet_engine.kernels.bias_only_dit.cuda import sm80 as bo80
from foldjet_engine.measure import config as C
from foldjet_engine.modules import token_dit as T
from foldjet_engine.modules.attention import AttentionPairBias

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="RTX 5090 kernel"),
]


def _rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt())


CLASSES = [T.TokenDiTProtenix, T.TokenDiTBoltz2, T.TokenDiTMiniWorld, T.TokenDiTRoseTTAFold3, T.TokenDiTChai1, T.TokenDiTMiniWorldBiasOnly]


@pytest.mark.parametrize("length,samples", [(64, 2), (192, 5), (576, 1), (576, 5)])
@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_odd_multiple_of_64_runs_unpadded(monkeypatch: pytest.MonkeyPatch, cls: typing.Any, length: int, samples: int) -> None:
    kw = {"d_pair": 256} if cls is T.TokenDiTChai1 else {}
    base: typing.Any = cls(**kw).cuda().float()
    C.randomize(base, torch.Generator(device="cuda").manual_seed(0))
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = base.make_inputs(length=length, samples=samples, depth=None, dtype=torch.bfloat16, device="cuda", generator=g)
    with torch.no_grad():
        ref = base.set_backend("pytorch")(**{k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in inp.items()})
        plain = C.cast(base, "master").eval().set_backend("pytorch")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            torch_bf16 = plain(**inp)
    m = plain.set_backend("cuda")
    bias_only = cls is T.TokenDiTMiniWorldBiasOnly
    owner = bo80 if bias_only else sm80
    calls = []
    real = owner._n64_ext
    monkeypatch.setattr(owner, "_n64_ext", lambda: (calls.append(1), real())[1])
    with torch.no_grad(), torch.autocast("cuda", enabled=not bias_only, dtype=torch.bfloat16):
        assert m.unsupported(**inp) is None
        out = m(**inp)
    assert len(calls) == 1, "one unpadded core launch"
    assert out.shape == ref.shape and bool(torch.isfinite(out.float()).all())
    assert _rms(out, ref) <= 2.0 * _rms(torch_bf16, ref) + 1e-3


@pytest.mark.parametrize("length", [192, 576])
def test_bias_only_masked_keys(length: int) -> None:
    base: typing.Any = T.TokenDiTMiniWorldBiasOnly().cuda().float()
    C.randomize(base, torch.Generator(device="cuda").manual_seed(0))
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = base.make_inputs(length=length, samples=5, depth=None, dtype=torch.bfloat16, device="cuda", generator=g)
    inp["mask"] = (torch.arange(length, device="cuda") < length - 70)[None]
    with torch.no_grad():
        ref = base.set_backend("pytorch")(**{k: v.float() if torch.is_tensor(v) and v.is_floating_point() and k != "mask" else v for k, v in inp.items()})
        m = C.cast(base, "master").eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            torch_bf16 = m.set_backend("pytorch")(**inp)
        assert m.set_backend("cuda").unsupported(**inp) is None
        out = m(**inp)
    assert _rms(out, ref) <= 2.0 * _rms(torch_bf16, ref) + 1e-3


@pytest.mark.parametrize("length", [192, 576])
@pytest.mark.parametrize("cls", [T.TokenDiTProtenix, T.TokenDiTChai1, AttentionPairBias], ids=lambda c: c.__name__)
def test_fp32_runs_unpadded(monkeypatch: pytest.MonkeyPatch, cls: typing.Any, length: int) -> None:
    kw = {"d_pair": 256} if cls is not T.TokenDiTProtenix else {}
    base: typing.Any = cls(**kw).cuda().float()
    C.randomize(base, torch.Generator(device="cuda").manual_seed(0))
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = base.make_inputs(length=length, samples=2, depth=None, dtype=torch.float32, device="cuda", generator=g)
    if cls is AttentionPairBias:
        inp["mask"] = None
    calls = []
    real = sm80._tf32_n64_ext
    monkeypatch.setattr(sm80, "_tf32_n64_ext", lambda rna: (calls.append(1), real(rna))[1])
    with torch.no_grad():
        ref = base.set_backend("pytorch")(**inp)
        m = base.set_backend("cuda").eval()
        assert m.unsupported(**inp) is None
        new = m(**inp)
        n = len(calls)
        assert n >= 1, "the unpadded core"
        monkeypatch.setattr(sm80, "native64", lambda *a: False)
        old = m(**inp)
        assert len(calls) == n
    assert new.shape == ref.shape and bool(torch.isfinite(new).all())
    assert _rms(new, ref) <= 1.2 * _rms(old, ref) + 1e-4
