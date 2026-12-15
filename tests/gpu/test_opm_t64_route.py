"""The native 64-granular fused OuterProductMean kernel (csrc/opm_fused_t64.cuh) against the 128-token tile kernel and the fp64 pytorch reference (H100)."""

from __future__ import annotations

import copy
import dataclasses

import pytest
import torch

from foldjet_engine.kernels.integrations import opm_train
from foldjet_engine.measure import config as C
from foldjet_engine.modules.primitives import unpadded_masks

pytestmark = [pytest.mark.gpu]
needs_h100 = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 (sm_90)")


def _case():
    cfg = C.from_dict({"modules": ["OuterProductMean"], "backends": ["cuda"], "lengths": "min", "depths": "min", "samples": "min"})
    return next(c for c in C.cases(cfg) if c.mode == "eval" and c.kwargs.get("d_msa") == 64 and c.kwargs.get("d_pair") == 128)


def _run(module, case, route):
    opm_train.FUSED_ROUTE = route
    module.set_backend("cuda")
    with unpadded_masks():
        inputs = C.inputs(case, module, device=torch.device("cuda"))
    with torch.no_grad(), torch.autocast("cuda", dtype=C.autocast(case)):
        out = module(**inputs)
    return (out[0] if isinstance(out, (tuple, list)) else out).float(), inputs


@needs_h100
@pytest.mark.parametrize("length", [64, 128, 192, 320, 448])
def test_t64_routes_bit_identical_and_accurate(length):
    case = dataclasses.replace(_case(), length=length)
    base = C.build(case, device=torch.device("cuda"))
    saved = opm_train.FUSED_ROUTE
    try:
        old, inputs = _run(copy.deepcopy(base), case, 0)
        for route in (1, 2, 3, 4):
            new, _ = _run(copy.deepcopy(base), case, route)
            assert torch.equal(new, old), f"route {route} differs from the 128 kernel at L={length}"
        ref = copy.deepcopy(base).double().to("cuda")
        ref.set_backend("pytorch")
        with torch.no_grad():
            r = ref(**{k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in inputs.items()})
        r = (r[0] if isinstance(r, (tuple, list)) else r).float()
        rms = float((old - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt())
        assert rms < 1e-2, rms
    finally:
        opm_train.FUSED_ROUTE = saved
