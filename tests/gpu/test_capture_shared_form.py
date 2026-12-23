"""``kernels._capture.shared_form``: a small form of an activation (a padded token mask) is built once per CUDA-graph capture for the same
source (two views of one storage, same offset / shape / stride / version) and every replay re-makes it from the source's current values;
outside a capture every call builds."""

import pytest
import torch

from foldjet_engine.capture import shared_form

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


def test_eager_builds_every_call() -> None:
    mask = torch.ones(1, 8, dtype=torch.bool, device="cuda")
    calls = []
    for _ in range(3):
        shared_form(("t",), (mask,), lambda: calls.append(1) or mask.clone())
    assert len(calls) == 3


def test_capture_builds_once_and_replays_follow_the_source() -> None:
    base = torch.zeros(1, 16, dtype=torch.bool, device="cuda")
    base[:, :8] = True
    calls = []
    outs = []

    def run() -> None:
        outs.clear()
        for _ in range(4):
            view = base[..., :12]  # a new tensor object over the same storage each call, as the blocks of a trunk slice the key mask
            outs.append(shared_form(("t", 12), (view,), lambda v=view: calls.append(1) or v.int().sum(-1).clone()))

    run()  # warm-up (eager)
    calls.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    assert len(calls) == 1
    assert all(o is outs[0] for o in outs)
    held = outs[0]
    graph.replay()
    assert held.item() == 8
    base[:, 8:10] = True  # an in-place edit between replays: the graph re-makes the form from the current mask
    graph.replay()
    assert held.item() == 10


def test_another_source_or_version_misses() -> None:
    a = torch.zeros(1, 8, dtype=torch.bool, device="cuda")
    b = torch.zeros(1, 8, dtype=torch.bool, device="cuda")
    calls = []
    graph = torch.cuda.CUDAGraph()
    shared_form(("w",), (a,), lambda: a.clone())  # warm-up
    with torch.cuda.graph(graph):
        shared_form(("t",), (a,), lambda: calls.append("a") or a.clone())
        shared_form(("t",), (b,), lambda: calls.append("b") or b.clone())
        a.zero_()  # an in-place write: the version moves, so the same storage no longer names the same source
        shared_form(("t",), (a,), lambda: calls.append("a2") or a.clone())
    assert calls == ["a", "b", "a2"]
