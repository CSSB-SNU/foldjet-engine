"""The atom DiT's fp32 residual stream beside bf16 operands (H100, ``sm90_atom`` option SF32): a float32 ``single`` with bfloat16
``cond`` / ``pair`` runs the bf16 row kernels with the stream read and written as fp32 and its residual sums unrounded.

The accuracy standard is rms / max against an fp64 evaluation of the same block (not bit identity with another path): the stream route
must be closer to fp64 than the all-bf16 route (whose stream is rounded to bf16 after every block), and the output is fp32."""

import typing

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules import atom_dit as ad

pytestmark = [pytest.mark.gpu]
H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _stats(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = got.double() - ref.double()
    return d.pow(2).mean().sqrt().item(), d.abs().max().item()


def _block(cls: str, seed: int) -> "ad._LocalAtomDiT":
    m = getattr(ad, cls)().cuda().float()
    C.randomize(m, torch.Generator(device="cuda").manual_seed(seed))
    return typing.cast("ad._LocalAtomDiT", m.eval())


@pytest.mark.skipif(not H100, reason="H100 (sm_90a) kernels")
@pytest.mark.parametrize("cls", ["AtomDiTBoltz2", "AtomDiTProtenix"])
@pytest.mark.parametrize(("length", "samples"), [(1100, 5), (2048, 10), (200, 3)])
def test_fp32_stream_beats_bf16_stream_against_fp64(cls: str, length: int, samples: int) -> None:
    m = _block(cls, 0)
    gen = torch.Generator("cuda").manual_seed(1)
    inputs = m.make_inputs(length=length, samples=samples, depth=None, dtype=torch.float32, device=torch.device("cuda"), generator=gen)
    single = 3.0 * inputs["single"]  # a stream well past unit scale: the bf16 round-off of the stream is then visible
    cond, pair, mask = inputs["cond"], inputs["pair"], inputs["mask"]
    c16, p16 = cond.bfloat16(), pair.bfloat16()
    with torch.no_grad():  # the fp64 block on the same bf16 conditioning / pair and the exact fp32 stream
        ref = m.double().set_backend("pytorch")(single.double(), c16.double(), p16.double(), mask)
        m = m.float().set_backend("cuda")
        assert m.unsupported(single=single, cond=c16, pair=p16, mask=mask) is None
        mixed = m(single, c16, p16, mask)
        allbf = m(single.bfloat16(), c16, p16, mask)
    assert mixed.dtype is torch.float32 and mixed.shape == single.shape
    rms_m, max_m = _stats(mixed, ref)
    rms_b, max_b = _stats(allbf, ref)
    scale = ref.double().pow(2).mean().sqrt().item()
    assert rms_m < rms_b, (rms_m, rms_b)
    assert max_m < max_b, (max_m, max_b)
    assert rms_m < 4e-3 * scale, (rms_m, scale)


@pytest.mark.skipif(not H100, reason="H100 (sm_90a) kernels")
def test_fp32_stream_graph_replay_is_bitwise() -> None:
    m = _block("AtomDiTBoltz2", 2).set_backend("cuda")
    gen = torch.Generator("cuda").manual_seed(3)
    inputs = m.make_inputs(length=1024, samples=4, depth=None, dtype=torch.float32, device=torch.device("cuda"), generator=gen)
    args = (inputs["single"], inputs["cond"].bfloat16(), inputs["pair"].bfloat16(), inputs["mask"])
    with torch.no_grad():
        eager = m(*args).clone()
        m(*args)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = m(*args)
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(out, eager)


@pytest.mark.skipif(not H100, reason="H100 (sm_90a) kernels")
def test_fp32_stream_with_gradient_is_refused() -> None:
    m = _block("AtomDiTBoltz2", 4).set_backend("cuda")
    gen = torch.Generator("cuda").manual_seed(5)
    inputs = m.make_inputs(length=512, samples=2, depth=None, dtype=torch.float32, device=torch.device("cuda"), generator=gen)
    single = inputs["single"].requires_grad_(True)
    why = m.unsupported(single=single, cond=inputs["cond"].bfloat16(), pair=inputs["pair"].bfloat16(), mask=inputs["mask"])
    assert why is not None and "inference only" in why
