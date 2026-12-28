"""H100 TriMul single-direction D128 training: the LayerNorm passes of ``single_output`` / ``single_b1`` (forward and on-chip B1 derivatives)
read and write the transposed, TMA-swizzled tri tile without shared-memory bank conflicts (``B1_LNCF``). The per-token fp32 sums are
formed in another order than the lane = channel passes, so the result is not bit-identical; it must be as close to the float64 gold as
the lane = channel passes are (output, input gradient and every parameter gradient of the module, fp32 masters and bf16 parameters)."""

import copy

import pytest
import torch

from foldjet_engine.kernels.trimul_inproj.cuda import h100_single_output as SO
from foldjet_engine.modules.triangle import TriangleMultiplication

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _tensors(m, x, mask, dy, forward):
    for p in (x, *m.parameters()):
        p.grad = None
    y = forward(m, x, mask)
    y.backward(dy)
    return [y.detach().double(), x.grad.double(), *[p.grad.double() for p in m.parameters()]]


def _err(a, gold):
    return ((a - gold).abs().max() / gold.abs().max().clamp_min(1e-30)).item()


@pytest.mark.parametrize("master", [True, False])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("length", [256, 384])
@pytest.mark.parametrize("outgoing", [True, False])
def test_conflict_free_ln_passes_match_the_float64_gold(
    outgoing: bool, length: int, batch: int, master: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs an H100 (sm_90)")
    torch.manual_seed(0)
    m = TriangleMultiplication(128, outgoing=outgoing, p_drop=0.0, master_weights=master, backend="cuda").cuda().train()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 128**-0.5) if p.dim() > 1 else p.normal_(1.0, 0.1)
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(batch, length, length, 128, device="cuda", generator=g).bfloat16().requires_grad_()
    mask = torch.rand(batch, length, device="cuda", generator=g) > 0.08
    dy = torch.randn(batch, length, length, 128, device="cuda", generator=g).bfloat16()

    gold_m = copy.deepcopy(m).double()
    gx = x.detach().double().requires_grad_()
    gold = _tensors(gold_m, gx, mask, dy.double(), lambda mod, xx, mk: mod._forward_pytorch(xx, mk))

    monkeypatch.setattr(SO, "ROLE_SPLIT", False)  # the ablation macros belong to the serial kernel
    original_build = SO.build
    errs = {}
    for tag, flag in (("lanes", "-DB1_LNCF=0"), ("conflict_free", "-DB1_LNCF=3")):
        monkeypatch.setattr(SO, "build", lambda debug=False, master=False, flag=flag: original_build(debug, master, (flag,)))
        run = _tensors(m, x, mask, dy, lambda mod, xx, mk: mod(xx, mk))
        errs[tag] = [_err(a, b) for a, b in zip(run, gold, strict=True)]
    names = ["y", "dx", *[n for n, _ in m.named_parameters()]]
    print(
        f"ACC out={outgoing} L={length} B={batch} master={master} max|e|/max|gold| lanes -> conflict_free:",
        " ".join(f"{n}:{o:.2e}->{c:.2e}" for n, o, c in zip(names, errs["lanes"], errs["conflict_free"], strict=True)),
    )
    for i, (new, old) in enumerate(zip(errs["conflict_free"], errs["lanes"], strict=True)):
        # the same precision: within 25 % of the lane = channel passes' error (plus the float32 rounding of the summation order)
        assert new <= 1.25 * old + 1e-5, (i, new, old)
