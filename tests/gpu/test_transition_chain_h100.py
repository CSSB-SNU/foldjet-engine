"""H100 D128 fused Transition forward: the chained loop (``CHAIN``) against the plain loop (equal bits in inference), the one-operation sigmoid
(``SIGMOID_TANH``) and the saving build against fp64, and a graph replay against the eager call."""

import contextlib

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="sm_90a kernels")

from foldjet_engine.kernels.transition.cuda import fused_sm90a as F

EPS = 1e-5
D = 128


@contextlib.contextmanager
def _flags(tag: str, **flags):
    """Builds inside the block carry ``flags``; the module name carries ``tag`` (pybind returns the first module of a name in a process)."""
    tuning, load = F._fwd_tuning_flags, F.load_extension

    def tuned(save, chain=True):
        d = dict(f[2:].split("=") for f in tuning(save, chain))
        d.update({k: str(v) for k, v in flags.items()})
        return [f"-D{k}={v}" for k, v in d.items()]

    F._fwd_tuning_flags = tuned
    F.load_extension = lambda name, **kw: load(name=f"{name}_{tag}" if name.startswith("transition_fused_sm90a") else name, **kw)
    F._build_ext.cache_clear()
    try:
        yield
    finally:
        F._fwd_tuning_flags, F.load_extension = tuning, load
        F._build_ext.cache_clear()


def _inputs(rows: int, n: int, outlier: bool = False):
    gen = torch.Generator(device="cuda").manual_seed(rows + n)
    r = lambda *s: torch.randn(*s, device="cuda", generator=gen)
    x = r(rows, D)
    if outlier:
        x[:, 7] = 200.0
    h = n * D
    wa, wb = ((r(h, D) * D**-0.5).bfloat16() for _ in range(2))
    return x.bfloat16(), 1 + 0.2 * r(D), 0.2 * r(D), wa, wb, (r(h, D) * h**-0.5).bfloat16(), EPS


def _reference(x, g, b, wa, wb, wst, eps):
    x, g, b, wa, wb, wst = (t.double() for t in (x, g, b, wa, wb, wst))
    m = x.mean(-1, keepdim=True)
    r = (((x - m) ** 2).mean(-1, keepdim=True) + eps).rsqrt()
    xn = (x - m) * r * g + b
    a = xn @ wa.T
    return x + (a * torch.sigmoid(a) * (xn @ wb.T)) @ wst, xn, r[:, 0], (m * r)[:, 0]


def _rms(got, ref) -> float:
    return ((got.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()


def _ext(save: bool, n: int):
    return F._build_ext(F.num_sms(torch.device("cuda", torch.cuda.current_device())), F.DW_REPL, save, n)


# rows / 128 tiles: fewer than the CTAs, one each, one CTA with a second tile, two and three waves, and a part-filled last wave
ROWS = [128, 132 * 128, 133 * 128, 192 * 192, 256 * 256]


@pytest.mark.parametrize("n", [4, 2])
def test_chained_inference_equals_the_plain_loop(n: int) -> None:
    with _flags("plain", CHAIN=0, SIGMOID_TANH=0):
        plain = _ext(False, n)
    with _flags("chain", SIGMOID_TANH=0):
        chain = _ext(False, n)
    assert plain.__file__ != chain.__file__
    for rows in ROWS:
        args = _inputs(rows, n)
        assert torch.equal(plain.transition_fused_fwd(*args, False)[0], chain.transition_fused_fwd(*args, False)[0]), rows


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("n", [4, 2])
def test_default_build_accuracy_and_replay(n: int, save: bool) -> None:
    """No worse than the plain loop against fp64; a graph replay gives the eager bits."""
    plain_flags = {"CHAIN": 0, "SIGMOID_TANH": 0, **({"LNFRAG": 0} if save else {})}
    with _flags("plain", **plain_flags):
        plain = _ext(save, n)
    ext = _ext(save, n)
    assert plain.__file__ != ext.__file__
    for rows in ROWS:
        for outlier in (False, True):
            args = _inputs(rows, n, outlier)
            got = [t.clone() for t in ext.transition_fused_fwd(*args, save)]
            old = plain.transition_fused_fwd(*args, save)
            ref = _reference(*args)
            count = 4 if save else 1
            assert _rms(got[0], ref[0]) <= 1.002 * _rms(old[0], ref[0]) + 1e-6
            if save:
                assert _rms(got[1], ref[1]) <= 1.002 * _rms(old[1], ref[1]) + 1e-6
                assert _rms(got[2], ref[2]) < 2e-7
                assert (got[3].double() - ref[3]).abs().max().item() < 3e-7
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = ext.transition_fused_fwd(*args, save)
            for _ in range(2):
                for t in out[:count]:
                    t.zero_()
                graph.replay()
                torch.cuda.synchronize()
                assert all(torch.equal(p, q) for p, q in zip(out[:count], got[:count], strict=True)), rows
