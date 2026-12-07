"""ProteinMPNN triton must launch below the tabled row counts, where a launch can take a kernel's default config.

The RTX 5090 offers 101 KiB of shared memory; a default that needs more fails only on such small inputs.
"""

import pytest
import torch

from foldjet_engine.modules.mpnn.module import ProteinMPNN, ProteinMPNNConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("length,samples", [(48, 1), (64, 1), (200, 3), (300, 1)])
def test_small_shapes_launch(length, samples, train, replay, request):
    if train and replay and torch.cuda.get_device_capability()[0] >= 12:
        request.applymarker(pytest.mark.xfail(reason="edge-tail replay backward needs more shared memory than sm_120 has", strict=True))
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
