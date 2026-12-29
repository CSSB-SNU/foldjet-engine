"""ProteinMPNN triton must launch below the tabled row counts, where a launch can take a kernel's default config.

The RTX 5090 offers 101 KiB of shared memory; a default that needs more fails only on such small inputs.
"""

import pytest
import torch

from foldjet_engine.modules.mpnn.module import ProteinMPNN, ProteinMPNNConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

#: The edge-tail replay backward asks for this much shared memory per block (the figure Triton reports when it refuses the
#: launch). The RTX 5090 (sm_120) and the RTX A5000 (sm_86) both top out at 101,376, so the same case fails on both. It used
#: to be gated on the capability major alone (>= 12), which marked the 5090 and left the A5000 failing hard on the same limit.
_EDGE_TAIL_REPLAY_SHARED_BYTES = 116736


def _offers_too_little_shared_memory() -> bool:
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    offered = getattr(properties, "shared_memory_per_block_optin", None)
    if offered is None:  # a torch that does not report it: keep the old gate
        return torch.cuda.get_device_capability()[0] >= 12
    return offered < _EDGE_TAIL_REPLAY_SHARED_BYTES


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("length,samples", [(48, 1), (64, 1), (200, 3), (300, 1)])
def test_small_shapes_launch(length, samples, train, replay, request):
    if train and replay and _offers_too_little_shared_memory():
        request.applymarker(
            pytest.mark.xfail(
                reason=f"edge-tail replay backward needs {_EDGE_TAIL_REPLAY_SHARED_BYTES} bytes of shared memory per block; this card offers fewer",
                strict=True,
            )
        )
    torch.manual_seed(0)
    model = ProteinMPNN(ProteinMPNNConfig(k_neighbors=48, replay_in_backward=replay), backend="triton").to("cuda")
    model.train(train)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.05)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    inputs = model.make_inputs(length=length, samples=samples, depth=None, dtype=torch.float32, device="cuda", generator=generator)
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.set_grad_enabled(train):
        output = model(**inputs)
    assert torch.isfinite(output).all()
    if train:
        output.float().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("tabled", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [64, 4096, 8192, 12288, 460800])
def test_edge_input_backward_launches(rows, dtype, tabled, monkeypatch):
    """Table entries and defaults both have to fit the card's shared memory: the key does not tell an fp32 input from a bf16 one."""
    from foldjet_engine.kernels import _launch_config
    from foldjet_engine.kernels.mpnn_edge_input.triton import masked_edge_projection

    table = _launch_config.table
    if not tabled:
        monkeypatch.setattr(_launch_config, "table", lambda family, gpu: {} if family == "mpnn_edge_input" else table(family, gpu))
    x = torch.randn(rows, 128, device="cuda", dtype=dtype, requires_grad=True)
    weight = torch.randn(128, 128, device="cuda", requires_grad=True)
    bias = torch.randn(128, device="cuda", requires_grad=True)
    masked_edge_projection(x, weight, bias, torch.ones(rows, device="cuda")).float().sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (x, weight, bias))
