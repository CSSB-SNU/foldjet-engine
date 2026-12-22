"""H100 bf16 token DiT inference at L a multiple of 64 (a last 128-row tile of 64 real rows).

The gated attention core (``attn_fwd.cu`` ``attn_inf``) and the SwiGLU GEMM (``gemm_swiglu_sm90.cu``) run 128-row tiles. At L % 128 == 64
(or M = samples * L % 128 == 64) the last tile holds 64 real rows: its loads past the data are other samples' rows or zeros, its stores are
masked (the core) or clipped by the TMA (the GEMM). Checked here:

- the core against an fp32 torch reference, every sample (a masked store that wrote past a sample would corrupt the next sample's q);
- the GEMM against an fp32 reference, with a sentinel after the last row (no write past M);
- the whole block through the accuracy measurer (float64 gold, the registry's lights) at L = 192 / 320 / 448, odd sample counts, and the
  L % 128 == 0 controls;
- the gate: bf16 and fp32 serve L % 64.
"""

from __future__ import annotations

import math

import pytest
import torch

from foldjet_engine.kernels.integrations import token_dit
from foldjet_engine.measure import accuracy
from foldjet_engine.measure import config as cfgmod

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

H, DH = 16, 48
D = H * DH

# FP32 RULE (decided 2026-12-22 on evidence, not on the first results). The fp32 block runs on TF32 tensor cores, so against the float64 gold
# it sits at the TF32 floor, and so does PyTorch's own TF32 block (the judge's reference: tol = max(err_pytorch, 1e-5), GREEN <= tol,
# YELLOW <= 5 tol). The first version of this test asked for GREEN and failed three cases (L = 192 / 448: 3.5-4.5e-4 against pytorch's
# 3.1-3.7e-4); the assertion was then relaxed after seeing them. The sweep behind the rule now stated (tools/bench/token_dit_fp32_sweep.py,
# the registry's own measurer, TokenDiTProtenix af3 d_pair 128, token_single, float64 gold, one node): L = 64 / 128 / 192 / 256 / 320 / 384 /
# 448 / 512 / 576 x samples 5 / 16 / 48 x seeds 0 / 1 / 2 = 81 cases:
#   err_backend            3.34e-4 .. 4.93e-4 (mean 4.0e-4), no trend with L; L % 128 == 64: mean 4.06e-4 (n = 45), L % 128 == 0: 3.94e-4 (n = 36)
#   err_pytorch            same range, mean 3.9e-4
#   err_backend / err_pytorch   mean 1.039 +- 0.014 (tail, n = 45) vs 1.016 +- 0.013 (controls, n = 36): the 0.023 +- 0.019 difference is 1.2
#                          standard errors; max 1.267 (tail) / 1.252 (controls); lights 33 GREEN / 48 YELLOW / 0 RED (tail 17 / 28 / 0, controls 16 / 20 / 0).
# So GREEN is not a property the fp32 block has: a coin flip at every length, the controls included (the L % 128 == 0 cases are YELLOW as
# often as the tails), because both runs round TF32 products differently and the ratio fluctuates around 1 with sd 0.09. The rule the
# evidence supports, and that this test now asserts: not RED (the judge's own failing line, 5x), absolute error < 6e-4 (1.2x the sweep's
# maximum), and error <= 1.5x pytorch's (the sweep's maximum is 1.27x, the controls' 1.25x: a tail-tile bug would show as a jump, not a
# 20 % wobble). bf16 stays GREEN: its error is the bf16 rounding floor, well above the TF32 floor's fluctuation.
FP32_ERR_MAX = 6e-4
FP32_RATIO_MAX = 1.5


@pytest.fixture(autouse=True)
def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _rel(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float((x.double() - ref.double()).abs().max() / ref.double().abs().max().clamp_min(1e-30))


@pytest.mark.parametrize(("S", "L"), [(5, 192), (3, 320), (2, 448), (5, 256), (1, 64), (4, 576)])
@pytest.mark.parametrize("masked", [False, True])
def test_gated_core_tail_tile(S: int, L: int, masked: bool) -> None:
    from foldjet_engine.kernels.augmented_attention import cuda as attention

    g = torch.Generator(device="cuda").manual_seed(S * 1000 + L)
    qkvg = (torch.randn(S * L, 4 * D, device="cuda", generator=g) * 0.5).bfloat16()
    bias = (torch.randn(H, L, L, device="cuda", generator=g) * 0.5).bfloat16()
    kmask = None
    if masked:
        kmask = torch.ones(1, L, dtype=torch.bool, device="cuda")
        kmask[0, L - 40 :] = False
        bias = bias.masked_fill(~kmask[0], float("-inf"))
    q, k, v, gate = (qkvg[:, i * D : (i + 1) * D].float().view(S, L, H, DH) for i in range(4))
    # exp2 units: logit = q . k + bias, P = softmax(logit ln 2)
    x = torch.einsum("slhd,smhd->shlm", q, k) + bias.float()[None]
    p = torch.softmax(x * math.log(2.0), dim=-1)
    ref = (torch.einsum("shlm,smhd->slhd", p, v) * torch.sigmoid(gate)).reshape(S * L, D)
    attention.gated_inference(qkvg, bias, 0, S, H, DH, 1, kmask=kmask)
    out = qkvg[:, :D]
    assert torch.isfinite(out.float()).all()
    # every sample, including the one after a tail tile: the masked store never touches the next sample's rows
    for s in range(S):
        assert _rel(out[s * L : (s + 1) * L], ref[s * L : (s + 1) * L]) < 1.5e-2, f"sample {s}"


@pytest.mark.parametrize("M", [960, 1088, 1600, 1280, 320, 64 * 7])
def test_swiglu_gemm_tail_tile(M: int) -> None:
    from foldjet_engine.kernels.conditioned_transition.cuda.gemm_swiglu import GemmSwigluSm90

    K, Hd = 768, 1536
    g = torch.Generator(device="cuda").manual_seed(M)
    x = (torch.randn(M, K, device="cuda", generator=g) * 0.5).bfloat16()
    w = (torch.randn(2 * Hd, K, device="cuda", generator=g) * K**-0.5).bfloat16()
    big = torch.full((M + 192, Hd), 7.0, device="cuda", dtype=torch.bfloat16)  # a sentinel after the last row
    out = big[:M]
    GemmSwigluSm90(torch.cuda.current_device())(x, w, out)
    a, b = (x.float() @ w[:Hd].float().T), (x.float() @ w[Hd:].float().T)
    ref = torch.nn.functional.silu(a) * b
    assert _rel(out, ref) < 1.5e-2
    assert bool((big[M:] == 7.0).all()), "the GEMM wrote past its last row"


@pytest.mark.parametrize(("S", "L"), [(5, 192), (3, 320), (2, 448), (5, 256), (1, 64)])
@pytest.mark.parametrize("masked", [False, True])
def test_tf32_core_tail_tile(S: int, L: int, masked: bool) -> None:
    """The fp32 (TF32 wgmma) core: q | k | g rows fp32 with q in exp2 units, v^T, the bias in ``key_perm`` order; reference in fp64."""
    from foldjet_engine.kernels.augmented_attention import cuda as attention
    from foldjet_engine.kernels.conditioned_transition.cuda import key_perm

    g = torch.Generator(device="cuda").manual_seed(S * 1000 + L + 7)
    qkg = (torch.randn(S * L, 3 * D, device="cuda", generator=g) * 0.5).float().contiguous()
    v = (torch.randn(S * L, D, device="cuda", generator=g) * 0.5).float()
    bias = (torch.randn(H, L, L, device="cuda", generator=g) * 0.5).float()
    kmask = None
    if masked:
        kmask = torch.ones(1, L, dtype=torch.bool, device="cuda")
        kmask[0, L - 40 :] = False
        bias = bias.masked_fill(~kmask[0], float("-inf"))
    q, k, gate = (qkg[:, i * D : (i + 1) * D].double().view(S, L, H, DH) for i in range(3))
    x = torch.einsum("slhd,smhd->shlm", q, k) + bias.double()[None]
    p = torch.softmax(x * math.log(2.0), dim=-1)
    ref = (torch.einsum("shlm,smhd->slhd", p, v.double().view(S, L, H, DH)) * torch.sigmoid(gate)).reshape(S * L, D)
    perm = key_perm(L, bias.device)
    attention.tf32_gated_inference(qkg, v.t().contiguous(), bias[:, :, perm].contiguous(), 0, S, 2 * D, H, DH, kmask=kmask)
    out = qkg[:, :D]
    assert torch.isfinite(out).all()
    for s in range(S):
        assert _rel(out[s * L : (s + 1) * L], ref[s * L : (s + 1) * L]) < 5e-3, f"sample {s}"


def _case(length: int, samples: int, dtype: str, stream: str = "token_single") -> cfgmod.Case:
    return cfgmod.Case(
        row=0,
        module="TokenDiTProtenix",
        model="af3",
        stream=stream,
        kwargs={"d_single": 768, "d_cond": 384, "d_pair": 128, "n_head": 16, "n": 2},
        length=length,
        depth=None,
        samples=samples,
        dtype=dtype,
        mode="eval",
        seed=0,
    )


@pytest.mark.parametrize("stream", ["token_single", "token_single_shared_cond"])
@pytest.mark.parametrize("dtype", ["master", "float32"])
@pytest.mark.parametrize(("L", "S"), [(192, 5), (320, 5), (448, 3), (192, 16), (128, 5), (256, 5)])
def test_block_accuracy_vs_float64(L: int, S: int, dtype: str, stream: str) -> None:
    cfg = cfgmod.from_dict({"modules": ["TokenDiTProtenix"], "backends": ["cuda"], "device": "cuda", "seed": 0})
    rec = {r["backend"]: r for r in accuracy.measure_case(_case(L, S, dtype, stream), cfg, device="cuda")}["cuda"]
    assert rec["status"] == "measured", rec
    print(f"{stream} {dtype} L{L} S{S}: err {rec['err_backend']:.3e} pytorch {rec['err_pytorch']:.3e} tol {rec['tol']:.3e} {rec['light']}")
    if dtype == "master":
        assert rec["light"] == "GREEN", rec
    else:  # fp32 on TF32 tensor cores: the TF32 floor, see FP32_RULE below
        assert rec["light"] != "RED" and rec["err_backend"] < FP32_ERR_MAX and rec["err_backend"] <= FP32_RATIO_MAX * rec["err_pytorch"], (
            rec
        )


def test_gate_serves_64_both_dtypes() -> None:
    from foldjet_engine.modules.token_dit import TokenDiTProtenix

    for L, dt, served in [
        (192, torch.bfloat16, True),
        (320, torch.bfloat16, True),
        (192, torch.float32, True),
        (200, torch.float32, False),
    ]:
        m = TokenDiTProtenix(backend="cuda").cuda().eval().to(dt)
        inp = m.make_inputs(
            length=L, samples=2, depth=None, dtype=dt, device=torch.device("cuda"), generator=torch.Generator(device="cuda")
        )
        with torch.no_grad():
            assert (m.unsupported(**inp) is None) == served, (L, dt)
    assert token_dit.length_tile(torch.bfloat16, torch.device("cuda")) == 64
    assert token_dit.length_tile(torch.float32, torch.device("cuda")) == 64
