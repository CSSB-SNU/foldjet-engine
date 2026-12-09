"""``mutable_weights()``: a graph captured under it reads the weights of each replay, not those of capture time."""

import contextlib

import pytest
import torch

pytest.importorskip("foldjet_engine.capture")
from foldjet_engine.capture import mutable_weights, weights_changed
from foldjet_engine.kernels._capture import param_forms

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _replayed_after_update(*, mutable: bool) -> float:
    weight = torch.nn.Parameter(torch.ones(8, device="cuda"))

    def forms() -> torch.Tensor:
        # an inference-only form, as the engine's blocks keep (a cast, a fold ...)
        return param_forms("t", [weight], lambda: (weight.detach() * 2,), capture_reads_eager=True)[0]

    with torch.no_grad():
        forms()  # the eager entry a warm-up makes
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with contextlib.ExitStack() as stack:
            if mutable:
                stack.enter_context(mutable_weights())
            with torch.cuda.stream(side):
                forms()
            torch.cuda.current_stream().wait_stream(side)
            with torch.cuda.graph(graph):
                out = forms() + 0
        weight.add_(2.0)  # the optimizer's update
        weights_changed(weight)
        graph.replay()
        torch.cuda.synchronize()
    return float(out[0])


def test_a_mutable_capture_follows_the_weights():
    assert _replayed_after_update(mutable=True) == 6.0


def test_without_it_the_eager_form_is_held_for_good():
    assert _replayed_after_update(mutable=False) == 2.0
