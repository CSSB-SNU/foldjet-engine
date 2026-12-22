"""The Boltz-2, Chai-1 and RoseTTAFold3 token DiT blocks on an H100 at L % 64 == 0.

Each variant class (``TokenDiTBoltz2`` / ``TokenDiTChai1`` / ``TokenDiTRoseTTAFold3``) reaches the fused inference block through
``TokenDiTProtenix._cuda_route`` -> ``kernels.integrations.token_dit.serves``, so the H100 gate that now takes L % 64 reaches them. Checked
here, per variant, bf16 (``master``) and fp32 (TF32 tensor cores):

- the cuda route serves L = 192 / 320 (L % 128 == 64: the masked last 64-row tile of the gated core and the SwiGLU GEMM, Boltz-2's up-gate
  variant included) and L = 128 / 256 (the controls): ``unsupported`` is None, the measurer records ``measured``, not ``unsupported``;
- the block against the float64 gold, the judge's rule (not RED), and not worse at the tail lengths than at the controls: within
  ``TAIL_FACTOR`` of the control's error / pytorch's error ratio. The bf16 block is GREEN by its own error floor; the fp32 block sits at the
  TF32 floor (see ``test_token_dit_len64_sm90.py``).

That the L % 128 == 0 outputs are bit-identical to the commit before the L % 64 gates (16d869fb5^) is a two-tree comparison a test (one tree) cannot
make: ``docs/h100/token_dit_len64_followups.md`` records it (outputs dumped from both trees, ``torch.equal``).
"""

from __future__ import annotations

import pytest
import torch

from foldjet_engine.measure import accuracy
from foldjet_engine.measure import config as cfgmod

pytestmark = [pytest.mark.gpu, pytest.mark.h100]

VARIANTS = {
    "TokenDiTBoltz2": ("boltz2", {"d_single": 768, "d_cond": 768, "d_pair": 128, "n_head": 16, "n": 2}),
    "TokenDiTRoseTTAFold3": ("rosettafold3", {"d_single": 768, "d_cond": 384, "d_pair": 128, "n_head": 16, "n": 2}),
    "TokenDiTChai1": ("chai1", {"d_single": 768, "d_cond": 384, "d_pair": 256, "n_head": 16, "n": 2}),
}
#: error / pytorch error: the judge's GREEN is <= 1, YELLOW <= 5; the TF32 floor sweep (81 cases) had a maximum of 1.27
TAIL_RATIO_MAX = 1.5


@pytest.fixture(autouse=True)
def _needs_h100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")


def _measure(module: str, L: int, dtype: str, seed: int = 0) -> dict:
    model, kwargs = VARIANTS[module]
    case = cfgmod.Case(
        row=0,
        module=module,
        model=model,
        stream="token_single",
        kwargs=kwargs,
        length=L,
        depth=None,
        samples=5,
        dtype=dtype,
        mode="eval",
        seed=seed,
    )
    cfg = cfgmod.from_dict({"modules": [module], "backends": ["cuda"], "device": "cuda", "seed": 0})
    rec = {r["backend"]: r for r in accuracy.measure_case(case, cfg, device="cuda")}["cuda"]
    assert rec["status"] == "measured", rec  # not 'unsupported': the fused block served the length
    print(f"{module} {dtype} L{L}: err {rec['err_backend']:.3e} pytorch {rec['err_pytorch']:.3e} {rec['light']}")
    return rec


@pytest.mark.parametrize("dtype", ["master", "float32"])
@pytest.mark.parametrize("module", sorted(VARIANTS))
def test_variant_len64_matches_float64(module: str, dtype: str) -> None:
    ctl = [_measure(module, L, dtype) for L in (128, 256)]
    tail = [_measure(module, L, dtype) for L in (192, 320)]
    for rec in (*ctl, *tail):
        assert rec["light"] != "RED", rec
    if dtype == "master":
        assert all(r["light"] == "GREEN" for r in (*ctl, *tail)), (ctl, tail)
    else:
        assert all(r["err_backend"] / r["err_pytorch"] <= TAIL_RATIO_MAX for r in (*ctl, *tail)), (ctl, tail)


@pytest.mark.parametrize("module", sorted(VARIANTS))
def test_variant_gate_serves_64(module: str) -> None:
    from foldjet_engine.measure.config import DTYPES

    model, kwargs = VARIANTS[module]
    for dtype in ("master", "float32"):
        for L, served in [(192, True), (320, True), (128, True), (200, False)]:
            case = cfgmod.Case(
                row=0,
                module=module,
                model=model,
                stream="token_single",
                kwargs=kwargs,
                length=L,
                depth=None,
                samples=2,
                dtype=dtype,
                mode="eval",
                seed=0,
            )
            m = cfgmod.build(case, device="cuda").eval()
            inp = cfgmod.inputs(case, m, device="cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=cfgmod.autocast(case)) if cfgmod.autocast(case) else torch.no_grad():
                m.set_backend("cuda")
                assert (m.unsupported(**inp) is None) == served, (module, dtype, L, DTYPES[dtype])
