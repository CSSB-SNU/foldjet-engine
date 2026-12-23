"""H100: the wave-balanced schedules of the frozen unpadded D256 training route (``FJ_TM_K1WB_BAL``: backward K1 ``k1wb_d256_dplpipe_unpad_bal``;
``FJ_TM_K1F_BAL``: the forward ring K1 on the balanced ring schedule; ``FJ_TM_K1WB_REM``: packed remainder tiles) give y and dx bit for bit as the plain tile loops, at lengths whose last
wave is partial (R = 200 / 160 / 208 / 224 rows of Lp = 256 keys)."""

import pytest
import torch

from foldjet_engine.kernels.integrations import trimul_h100
from foldjet_engine.kernels.trimul_inproj.cuda import h100_b200style as HB
from foldjet_engine.measure.config import randomize
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _step(module, pair, cot, keep, lp):
    x = pair.clone().requires_grad_(True)
    y = trimul_h100.update_rowpadded(module, x, keep, lp)
    y.backward(cot)
    return y.detach().clone(), x.grad.detach().clone()


@pytest.mark.parametrize("length,partial_mask", [(195, False), (160, True), (208, False), (224, True), (176, False)])
@pytest.mark.parametrize("outgoing", [True, False])
def test_balanced_unpadded_route_is_bit_identical(length, partial_mask, outgoing, monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    torch.manual_seed(0)
    module = TriangleMultiplication(d_pair=256, d_hidden=256, outgoing=outgoing, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    with torch.no_grad():
        randomize(module, torch.Generator(device="cuda").manual_seed(1))
    for p in module.parameters():
        p.requires_grad_(False)
    pair = torch.randn(1, length, length, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    cot = torch.randn_like(pair) * 0.1
    keep = torch.ones(1, length, dtype=torch.bool, device="cuda")
    if partial_mask:
        keep[:, length - 7 :] = False
        keep[:, 3] = False
    lp = trimul_h100.training_pad(length)
    assert trimul_h100.rowpad_training_serves(module, pair, bidirectional=False) == lp
    out = {}
    for tag, on in (("plain", False), ("balanced", True)):
        monkeypatch.setattr(HB, "K1WB_BAL", on)
        monkeypatch.setattr(HB, "K1F_BAL_RING", on)
        monkeypatch.setattr(HB, "K1WB_REM", on)
        out[tag] = _step(module, pair, cot, keep, lp)
        out[tag] = _step(module, pair, cot, keep, lp)   # the second call serves the cached forms
    assert torch.equal(out["plain"][0], out["balanced"][0]), "balanced schedule changed y"
    assert torch.equal(out["plain"][1], out["balanced"][1]), "balanced schedule changed dx"
