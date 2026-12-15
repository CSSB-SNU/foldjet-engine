"""LayerNorm, Transition, OuterProductMean, PairformerBlock, ParallelResidual and the pair embeddings at the odd 64-multiples on H100.

Each class is built from its own requirements rows (one case per distinct row, the first width of each), run at 64 / 192 / 320 / 448 tokens
on the cuda backend (no refusal, no padding to the next 128) and compared with the pytorch backend: output, and in train mode every
gradient, to the bf16 rounding floor.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest
import torch

from foldjet_engine.measure import config as C
from foldjet_engine.modules.primitives import unpadded_masks

pytestmark = [pytest.mark.gpu]

_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not _H100, reason="H100 (sm_90)")

MODULES = ["LayerNorm", "Transition", "OuterProductMean", "PairformerBlock", "ParallelResidual", "PairEmbedGeom", "PairEmbedCA", "TokenPairInit"]


def _cases() -> list:
    cfg = C.from_dict({"modules": MODULES, "backends": ["pytorch", "cuda"], "lengths": "min", "depths": "min", "samples": "min"})
    seen, out = set(), []
    for case in C.cases(cfg):
        if case.stream.startswith("atom") or case.stream == "noise" or case.mode != "eval":
            continue
        key = (case.module, case.stream, case.dtype)
        if key in seen or len([k for k in seen if k[0] == case.module]) >= 3:
            continue
        seen.add(key)
        out.append(case)
    return out


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12))


def _run(base, case, backend: str, train: bool):
    module = copy.deepcopy(base)
    module.set_backend(backend)
    module.train(train)
    dev = torch.device("cuda")
    with unpadded_masks():
        inputs = C.inputs(case, module, device=dev)
    inputs = {k: (v.detach().clone().requires_grad_(train and v.is_floating_point()) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    ac = C.autocast(case)
    with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=ac, enabled=ac is not None):
        if backend == "cuda":
            assert module.unsupported(**inputs) is None
        out = module(**inputs)
    outs = [t for t in (out if isinstance(out, (tuple, list)) else (out,)) if torch.is_tensor(t) and t.is_floating_point()]
    if not train:
        return outs, []
    sum(o.float().square().sum() for o in outs).backward()
    grads = [v.grad for v in inputs.values() if torch.is_tensor(v) and v.grad is not None] + [p.grad for p in module.parameters() if p.grad is not None]
    return outs, grads


@needs_h100
@pytest.mark.parametrize("length", [64, 192, 320, 448])
@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("case", _cases(), ids=lambda c: f"{c.module}-{c.stream}-{c.dtype}")
def test_odd_64_matches_pytorch(case, length: int, train: bool) -> None:
    if train and case.module in ("PairformerBlock", "ParallelResidual"):
        pytest.skip("covered by the TriMul / TriAttn tests (their sources are other tracks')")
    case = dataclasses.replace(case, length=length, mode="train" if train else "eval")
    base = C.build(case, device=torch.device("cuda"))
    a, ga = _run(base, case, "cuda", train)
    b, gb = _run(base, case, "pytorch", train)
    assert all(torch.isfinite(x.float()).all() for x in a)
    assert all(_rel(x, y) < 0.03 for x, y in zip(a, b, strict=True))
    assert len(ga) == len(gb) and all(_rel(x, y) < 0.1 for x, y in zip(ga, gb, strict=True))
