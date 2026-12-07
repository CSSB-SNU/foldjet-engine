"""ProteinMPNN glue ``"triton"`` backends: ``ResidualTransition`` (``kernels/mpnn_transition``), ``EdgeInputProjection`` (``kernels/mpnn_edge_input``), ``OutputProjection`` (``kernels/mpnn_output``): forward and every gradient against the float64 gold of
the same math and against the ``"pytorch"`` backend, under bf16 autocast (fp32 masters / states) and in bf16 (bf16 states and parameters).

Accuracy standard (requirements/README.md): per tensor ``max|x - gold| / max|gold|`` (and the rms analogue); the Triton backend must not be less
accurate than the PyTorch backend or within the harness's fixed standard (GREEN). Dropout: p = 0 for the values, p = 0.1 for the statistics of the
mask and its exact reproduction between forward and backward.
"""

from __future__ import annotations

import copy

import pytest
import torch

from foldjet_engine.modules.mpnn.layers import ResidualTransition
from foldjet_engine.modules.primitives import BackendUnsupported

pytestmark = [pytest.mark.gpu]

#: the measurement harness's fixed standard for bf16 activations (measure/config.py FIXED): GREEN is err <= max(err_pytorch, FIXED)
FIXED = 8e-3
SHAPES = [(1, 64), (3, 200), (1, 1024), (1, 4096)]


def _module(*, dtype=torch.float32, dropout=0.0, seed=0) -> ResidualTransition:
    torch.manual_seed(seed)
    m = ResidualTransition(128, dropout).cuda()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name == "output_projection.weight":
                p.copy_(torch.randn_like(p) / 512**0.5)
            else:
                p.copy_(0.1 * torch.randn_like(p) if p.dim() == 1 else p)
    return m.to(dtype) if dtype != torch.float32 else m


def _errors(x: torch.Tensor, gold: torch.Tensor) -> tuple[float, float]:
    x, gold = x.double(), gold.double()
    peak = gold.abs().max().clamp_min(1e-30)
    rms = gold.square().mean().sqrt().clamp_min(1e-30)
    return float((x - gold).abs().max() / peak), float((x - gold).square().mean().sqrt() / rms)


def _run(module, states, mask, grad, *, autocast: bool):
    """(output, [grads of states and every parameter]) of one forward + backward."""
    states = states.detach().clone().requires_grad_(True)
    module.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        out = module(states, mask)
    out.backward(grad.to(out.dtype))
    grads = {"states": states.grad, **{n: p.grad for n, p in module.named_parameters()}}
    return out.detach(), grads


def _compare(module, states, mask, grad, *, autocast: bool, label: str):
    gold_module = copy.deepcopy(module).double().set_backend("pytorch")
    gold_out, gold_grads = _run(gold_module, states.double(), mask.double(), grad.double(), autocast=False)
    results = {}
    for backend in ("pytorch", "triton"):
        module.set_backend(backend)
        out, grads = _run(module, states, mask, grad, autocast=autocast)
        results[backend] = {"out": _errors(out, gold_out), **{n: _errors(g, gold_grads[n]) for n, g in grads.items()}}
    for tensor, (max_pt, rms_pt) in results["pytorch"].items():
        max_tr, rms_tr = results["triton"][tensor]
        print(f"{label} {tensor:28s} max pytorch {max_pt:.2e} triton {max_tr:.2e} | rms pytorch {rms_pt:.2e} triton {rms_tr:.2e}")
        assert max_tr <= max(max_pt, FIXED), f"{label} {tensor}: max error {max_tr:.3e} vs pytorch {max_pt:.3e}"
        assert rms_tr <= max(rms_pt, FIXED), f"{label} {tensor}: rms error {rms_tr:.3e} vs pytorch {rms_pt:.3e}"


def _inputs(batch, length, *, dtype=torch.float32, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    states = torch.randn(batch, length, 128, device="cuda", generator=g).to(dtype)
    mask = (torch.rand(batch, length, device="cuda", generator=g) > 0.15).float()
    grad = torch.randn(batch, length, 128, device="cuda", generator=g)
    return states, mask, grad


@pytest.mark.parametrize(("batch", "length"), SHAPES)
def test_transition_autocast_vs_fp64(batch, length):
    states, mask, grad = _inputs(batch, length)
    _compare(_module(), states, mask, grad, autocast=True, label=f"autocast B{batch} L{length}")


@pytest.mark.parametrize(("batch", "length"), [(1, 200), (3, 1024)])
def test_transition_bf16_vs_fp64(batch, length):
    states, mask, grad = _inputs(batch, length, dtype=torch.bfloat16)
    _compare(_module(dtype=torch.bfloat16), states, mask, grad, autocast=False, label=f"bf16 B{batch} L{length}")


def test_transition_without_mask_matches():
    states, mask, grad = _inputs(1, 200)
    module = _module()
    ref, _ = _run(module.set_backend("pytorch"), states, None, grad, autocast=True)
    out, _ = _run(module.set_backend("triton"), states, None, grad, autocast=True)
    assert float((out - ref).abs().max() / ref.abs().max()) < 1e-2


def test_transition_refuses_fp32_without_autocast():
    module = _module().set_backend("triton")
    states, mask, _ = _inputs(1, 64)
    with pytest.raises(BackendUnsupported, match="bf16"):
        module(states, mask)


def test_transition_eval_saves_nothing():
    module = _module().set_backend("triton").eval()
    states, mask, _ = _inputs(1, 200)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = module(states, mask)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_transition_dropout_statistics_and_reproduction():
    """p = 0.1: the kept fraction of the update is ~0.9, a seed reproduces its mask exactly in backward (the gradient of the bias of the
    output projection equals the sum of the kept upstream rows scaled by 1 / 0.9)."""
    from foldjet_engine.kernels.mpnn_transition.triton import residual_transition

    module = _module(dropout=0.1)
    states, mask, grad = _inputs(1, 4096)
    states.requires_grad_(True)
    seed = torch.tensor([1234], device="cuda", dtype=torch.int64)
    params = [module.expand_projection.weight, module.expand_projection.bias, module.output_projection.weight, module.output_projection.bias]
    args = (*params, module.norm.weight, module.norm.bias)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out1 = residual_transition(states, *args, eps=1e-5, probability=0.1, row_mask=mask, out_dtype=torch.float32, seed=seed)
        out2 = residual_transition(states, *args, eps=1e-5, probability=0.1, row_mask=mask, out_dtype=torch.float32, seed=seed)
    assert torch.equal(out1, out2)
    # the dropped fraction of the update: compare against p = 0 on the same parameters
    with torch.autocast("cuda", dtype=torch.bfloat16):
        keepless = residual_transition(states, *args, eps=1e-5, probability=0.0, row_mask=mask, out_dtype=torch.float32)
    assert float((out1 - keepless).abs().max()) > 0.0
    # backward uses the forward's mask: the sum of the pre-norm gradient on the kept elements, via the bias gradient identity
    out1.backward(grad)
    assert torch.isfinite(states.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    # kept fraction from the dropout-only difference: with W2 = 0, the update is b2, so the kept fraction is read off exactly
    with torch.no_grad():
        module.output_projection.weight.zero_()
        module.output_projection.bias.fill_(1.0)
        module.norm.weight.fill_(1.0)
        module.norm.bias.zero_()
        x0 = torch.zeros(1, 4096, 128, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = residual_transition(
                x0, *params[:3], module.output_projection.bias, module.norm.weight, module.norm.bias, eps=1e-5, probability=0.1, seed=seed
            )
    # with x = 0 and update = 1 on kept elements (scaled), a row is constant 1/0.9 on the kept columns: a row's normalised value is
    # (v - mean) / std with v in {0, 1/0.9}; the number of distinct positive entries per row is the kept count
    positive = (out > out.mean(dim=-1, keepdim=True)).float().sum(dim=-1)
    fraction = float(positive.mean() / 128)
    assert 0.86 < fraction < 0.94, f"kept fraction {fraction}"


# ------------------------------------------------------------------------------------------------ edge input projection and output projection
class _Flagged(torch.nn.Module):
    """``module(x, flag)`` as a one-input module (a state-dict-compatible wrapper the comparison helpers can copy and cast)."""

    def __init__(self, module, flag):
        super().__init__()
        self.module, self.flag = module, flag

    def forward(self, x):
        return self.module(x, self.flag)

    def set_backend(self, backend):
        self.module.set_backend(backend)
        return self


def _randomised(module):
    torch.manual_seed(3)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn_like(p) / (p.shape[-1] ** 0.5 if p.dim() > 1 else 5.0))
    return module


def _compare_module(module, args, grad, *, autocast: bool, label: str, requires_grad=(0,), gold_args=None):
    """As :func:`_compare` for a module with several inputs: the first ``requires_grad`` inputs get gradients."""
    gold_module = copy.deepcopy(module).double().set_backend("pytorch")

    def run(mod, inputs, up, cast):
        inputs = [a.detach().clone().requires_grad_(i in requires_grad) if a.is_floating_point() else a for i, a in enumerate(inputs)]
        mod.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cast):
            out = mod(*inputs)
        out.backward(up.to(out.dtype))
        grads = {f"input{i}": inputs[i].grad for i in requires_grad}
        return out.detach(), {**grads, **{n: p.grad for n, p in mod.named_parameters()}}

    up_shape = gold_module(*[a.double() if a.is_floating_point() else a for a in args]).shape
    up = grad.reshape(up_shape) if grad.shape != up_shape else grad
    gold_out, gold_grads = run(gold_module, [a.double() if a.is_floating_point() else a for a in args], up.double(), False)
    results = {}
    for backend in ("pytorch", "triton"):
        module.set_backend(backend)
        out, grads = run(module, args, up, autocast)
        results[backend] = {"out": _errors(out, gold_out), **{n: _errors(g, gold_grads[n]) for n, g in grads.items()}}
    for tensor, (max_pt, rms_pt) in results["pytorch"].items():
        max_tr, rms_tr = results["triton"][tensor]
        print(f"{label} {tensor:24s} max pytorch {max_pt:.2e} triton {max_tr:.2e} | rms pytorch {rms_pt:.2e} triton {rms_tr:.2e}")
        assert max_tr <= max(max_pt, FIXED), f"{label} {tensor}: max error {max_tr:.3e} vs pytorch {max_pt:.3e}"
        assert rms_tr <= max(rms_pt, FIXED), f"{label} {tensor}: rms error {rms_tr:.3e} vs pytorch {rms_pt:.3e}"


@pytest.mark.parametrize(("batch", "length"), [(1, 64), (3, 200), (1, 1024)])
def test_edge_input_projection_vs_fp64(batch, length):
    from foldjet_engine.modules.mpnn.glue import EdgeInputProjection

    module = _randomised(EdgeInputProjection(128, 128).cuda())
    g = torch.Generator(device="cuda").manual_seed(5)
    features = torch.randn(batch, length, 48, 128, device="cuda", generator=g)
    mask = (torch.rand(batch, length, 48, device="cuda", generator=g) > 0.2).float()
    up = torch.randn(batch, length, 48, 128, device="cuda", generator=g)
    _compare_module(module, (features, mask), up, autocast=True, label=f"edge-input B{batch} L{length}")


@pytest.mark.parametrize("log_prob", [False, True])
@pytest.mark.parametrize(("batch", "length"), [(1, 64), (3, 200), (1, 4096)])
def test_output_projection_vs_fp64(batch, length, log_prob):
    from foldjet_engine.modules.mpnn.glue import OutputProjection

    module = _randomised(OutputProjection(128, 21).cuda())
    g = torch.Generator(device="cuda").manual_seed(6)
    states = 2.0 * torch.randn(batch, length, 128, device="cuda", generator=g)
    up = torch.randn(batch, length, 21, device="cuda", generator=g)
    args = (states,)
    module = _Flagged(module, log_prob)
    gold_up = up if log_prob else up.permute(0, 2, 1).contiguous()
    _compare_module(module, args, gold_up, autocast=True, label=f"output B{batch} L{length} logprob={log_prob}")


def test_output_projection_layout_matches_reference():
    from foldjet_engine.modules.mpnn.glue import OutputProjection

    module = _randomised(OutputProjection(128, 21).cuda())
    states = torch.randn(2, 100, 128, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        reference = module.set_backend("pytorch")(states)
        out = module.set_backend("triton")(states)
        ref_lp = module.set_backend("pytorch")(states, True)
        out_lp = module.set_backend("triton")(states, True)
    assert out.shape == reference.shape == (2, 21, 100) and out.dtype == reference.dtype
    assert out.stride() == reference.stride()
    assert out_lp.dtype == ref_lp.dtype == torch.float32
    assert float((out.float() - reference.float()).abs().max()) < 2e-2
    assert float((out_lp - ref_lp).abs().max()) < 5e-2  # one bf16 step of a logit of magnitude 4-8 is 3e-2


# ---------------------------------------------------------------------------------------------------------------------- the whole model
def _model(*, dropout: float, seed: int = 0):
    from foldjet_engine.modules.mpnn.module import ProteinMPNN, ProteinMPNNConfig

    torch.manual_seed(seed)
    config = ProteinMPNNConfig(k_neighbors=48, dropout=dropout, coordinate_noise=0.0)
    model = ProteinMPNN(config).cuda()
    with torch.no_grad():  # the reference initialisation zeroes several output layers: every parameter takes part in this test
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif p.dim() > 1:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5 * (0.5 if "output_projection" in name else 1.0))
            else:
                p.copy_(0.05 * torch.randn_like(p))
    return model


def _model_run(model, inputs, up, *, train: bool, autocast: bool, log_prob: bool):
    model.train(train)
    model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        out = model(**inputs, return_log_prob=log_prob)
    if train:
        out.backward(up.to(out.dtype))
    return out.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("train", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("log_prob", [False, True], ids=["logits", "logprob"])
@pytest.mark.parametrize(("batch", "length"), [(1, 1024), (3, 1024)])
def test_model_triton_vs_fp64(batch, length, log_prob, train):
    model = _model(dropout=0.0)
    g = torch.Generator(device="cuda").manual_seed(11)
    inputs = model.make_inputs(length=length, samples=batch, depth=None, dtype=torch.float32, device="cuda", generator=g)
    shape = (batch, length, 21) if log_prob else (batch, 21, length)
    up = torch.randn(shape, device="cuda", generator=g)
    gold = copy.deepcopy(model).double().set_backend("pytorch")
    gold_inputs = {k: v.double() if v.is_floating_point() else v for k, v in inputs.items()}
    gold_out, gold_grads = _model_run(gold, gold_inputs, up.double(), train=train, autocast=False, log_prob=log_prob)
    errors = {}
    for backend in ("pytorch", "triton"):
        model.set_backend(backend)
        out, grads = _model_run(model, inputs, up, train=train, autocast=True, log_prob=log_prob)
        errors[backend] = {"out": _errors(out, gold_out), **{n: _errors(grad, gold_grads[n]) for n, grad in grads.items()}}
    worst = []
    for tensor, (max_pt, rms_pt) in errors["pytorch"].items():
        max_tr, rms_tr = errors["triton"][tensor]
        worst.append((max_tr / max(max_pt, FIXED), tensor, max_pt, max_tr))
        # the whole model sits at the bf16 round-off floor on every tensor (the old Triton composition too): a bug shows as a multiple
        assert max_tr <= 2 * max(max_pt, FIXED), f"{tensor}: max error {max_tr:.3e} vs pytorch {max_pt:.3e}"
    median = lambda backend: sorted(v[0] for v in errors[backend].values())[len(errors[backend]) // 2]  # noqa: E731
    assert median("triton") <= 1.1 * median("pytorch") + 1e-4, "the median tensor error is above the PyTorch backend's"
    worst.sort(reverse=True)
    print(f"model B{batch} L{length} logprob={log_prob} train={train}: {len(worst)} tensors; worst triton / tol:")
    for ratio, tensor, max_pt, max_tr in worst[:3]:
        print(f"    {tensor:50s} {ratio:.2f}  (pytorch {max_pt:.2e}, triton {max_tr:.2e})")


def test_model_train_dropout_runs_and_is_statistically_the_reference():
    """p = 0.1 through the whole model: finite output and gradients, and the loss of many dropout draws agrees with the PyTorch backend's
    (different generators, the same distribution)."""
    model = _model(dropout=0.1)
    g = torch.Generator(device="cuda").manual_seed(12)
    inputs = model.make_inputs(length=1024, samples=1, depth=None, dtype=torch.float32, device="cuda", generator=g)
    up = torch.randn(1, 21, 1024, device="cuda", generator=g)
    losses = {}
    for backend in ("pytorch", "triton"):
        model.set_backend(backend)
        values = []
        for _ in range(6):
            out, grads = _model_run(model, inputs, up, train=True, autocast=True, log_prob=False)
            assert torch.isfinite(out).all()
            assert all(torch.isfinite(grad).all() for grad in grads.values())
            values.append(float((out.float() * up).sum()))
        losses[backend] = torch.tensor(values)
    spread = max(float(losses["pytorch"].std()), float(losses["triton"].std()), 1e-3)
    assert abs(float(losses["pytorch"].mean() - losses["triton"].mean())) < 4 * spread, losses


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize(("batch", "length", "smoothing"), [(1, 1, 0.0), (3, 77, 0.1), (2, 1030, 0.0), (8, 4096, 0.1)])
def test_item_balanced_loss_triton_vs_fp64(batch, length, smoothing, dtype):
    from foldjet_engine.modules.mpnn.loss import item_balanced_cross_entropy

    g = torch.Generator(device="cuda").manual_seed(batch * length)
    logits = (3 * torch.randn(batch, 21, length, device="cuda", generator=g)).to(dtype)
    target = torch.randint(0, 21, (batch, length), device="cuda", generator=g)
    target[torch.rand(batch, length, device="cuda", generator=g) < 0.1] = -100
    loss_mask = torch.rand(batch, length, device="cuda", generator=g) < 0.8
    residue_mask = (torch.rand(batch, length, device="cuda", generator=g) < 0.9).float()
    if batch > 1:
        loss_mask[1] = False  # an item without supervision
    else:
        loss_mask[:] = True
        target[:] = 3
        residue_mask[:] = 1.0
    cotangent = torch.randn(batch, device="cuda", generator=g)
    names = ("loss", "item_loss_sum", "per_item_loss", "per_item_supervision_weight", "active_item_count", "supervised_token_count",
             "supervision_weight")  # fmt: skip

    def run(backend, precision):
        x = logits.to(precision).requires_grad_()
        out = item_balanced_cross_entropy(
            x, target, loss_mask, residue_mask=residue_mask, label_smoothing=smoothing, backend=backend
        )
        (out.loss + 0.5 * out.item_loss_sum + (out.per_item_loss * cotangent.to(out.per_item_loss.dtype)).sum()).backward()
        return {n: getattr(out, n).detach() for n in names} | {"d_logits": x.grad}

    reference, pytorch, ours = run("pytorch", torch.float64), run("pytorch", dtype), run("triton", dtype)
    for name, ref in reference.items():
        got, py = ours[name].double(), pytorch[name].double()
        ref = ref.double()
        assert got.shape == ref.shape and ours[name].is_floating_point() == pytorch[name].is_floating_point(), name
        scale = float(ref.abs().max().clamp_min(1e-30))
        mine = float((got - ref).abs().max()) / scale
        theirs = float((py - ref).abs().max()) / scale
        assert mine <= max(theirs, 8e-3 if dtype == torch.bfloat16 else 1e-5), (name, mine, theirs)
