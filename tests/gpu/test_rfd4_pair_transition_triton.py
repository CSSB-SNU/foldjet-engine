"""RFD4-Proteina's PairTransition on the portable Triton kernels (``kernels/rfd4_pair_transition/triton``): forward and every gradient
against an fp64 gold, no worse than the upstream formula under bf16 autocast, over several seeds; and a CUDA graph of the no-grad pass
follows the weights."""

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.kernels.rfd4_pair_transition.triton.main import pair_transition, supported

D, HID = 384, 768
SEEDS = range(4)
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def upstream(z, m, gamma, beta, w1, b1, w2, b2):
    x = F.layer_norm(z, (D,), gamma, beta, 1e-5)
    t = F.linear(torch.relu(F.linear(x, w1, b1)), w2, b2) * m[..., None]
    return (z + t) * m[..., None]


def case(seed, n, batch=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    params = [1 + 0.1 * rnd(D), 0.1 * rnd(D), rnd(HID, D) / D**0.5, 0.1 * rnd(HID), rnd(D, HID) / HID**0.5, 0.1 * rnd(D)]
    mask = torch.arange(n, device="cuda") < n - n // 8
    m = (mask[:, None] & mask[None, :]).expand(batch, n, n).float()
    z = ((rnd(batch, n, n, D) + 0.3) * m[..., None]).bfloat16()
    dy = (rnd(batch, n, n, D)).bfloat16()
    return z, m, params, dy


def run(fn, z, m, params, dy, dtype, grad):
    ps = [p.to(torch.float64 if dtype == torch.float64 else torch.float32, copy=True).requires_grad_(grad) for p in params]
    x = z.to(dtype, copy=True).requires_grad_(grad)
    with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        y = fn(x, m.to(dtype), *ps)
    out = {"y": y.detach()}
    if grad:
        y.backward(dy.to(y.dtype))
        out["dz"] = x.grad
        out.update({k: p.grad for k, p in zip(("dgamma", "dbeta", "dw1", "db1", "dw2", "db2"), ps)})
    return {k: v.double() for k, v in out.items()}


def rms(a, gold):
    return ((a - gold).pow(2).mean().sqrt() / gold.pow(2).mean().sqrt()).item()


@pytest.mark.parametrize("n, batch", [(96, 1), (67, 2), (256, 1)])
@pytest.mark.parametrize("grad", [False, True], ids=["eval", "train"])
def test_accuracy_against_fp64(n, batch, grad):
    ratios = {}
    for seed in SEEDS:
        z, m, params, dy = case(seed, n, batch)
        assert supported(z, params[2]) is None
        gold = run(upstream, z, m, params, dy, torch.float64, grad)
        ref = run(upstream, z, m, params, dy, torch.bfloat16, grad)
        got = run(pair_transition, z, m, params, dy, torch.bfloat16, grad)
        for k in gold:
            ratios.setdefault(k, []).append(rms(got[k], gold[k]) / rms(ref[k], gold[k]))
    mean = {k: sum(v) / len(v) for k, v in ratios.items()}
    print({k: round(v, 3) for k, v in mean.items()})
    assert max(mean.values()) < 1.1, mean


def test_masked_rows_are_zero():
    z, m, params, _ = case(0, 96)
    with torch.no_grad():
        y = pair_transition(z, m, *params)
    assert torch.count_nonzero(y[m == 0]) == 0


def test_graph_of_the_no_grad_pass_follows_the_weights():
    z, m, params, _ = case(1, 128)
    out = {}

    def call():
        with torch.no_grad():
            out["y"] = pair_transition(z, m, *params)

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    buffer = out["y"]
    for p in params:
        p.mul_(1.25)
    graph.replay()
    replayed = buffer.clone()
    call()
    assert torch.equal(replayed, out["y"])
