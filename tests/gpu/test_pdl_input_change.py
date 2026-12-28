"""Programmatic dependent launch: the FIRST graph replay after an input change equals eager on that input, bitwise, for every H100 route.

A kernel launched with the attribute may run while its predecessor still writes. If one of its loads is issued before
``griddepcontrol.wait`` (in the source, or because ptxas moved a ``const __restrict__`` load up), it reads the buffer's previous contents.
A replay on the SAME input cannot see that: the previous contents are the previous replay's, i.e. the right values. So the input changes
before every replay here (values, scale and sign), which leaves another input's intermediates in every buffer of the captured step, and
each first replay is compared with eager. The step holds two blocks in a row (the output of one is the input of the next where the
shapes allow it), so the block-to-block launches are covered as well as those inside a block.

``test_a_missing_wait_is_caught`` removes the wait of one kernel and requires the same procedure to fail.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)), reason="H100 (sm_90) routes"),
]

ORDER = (1, 2, 0, 1, 0, 2)  # the input of each replay; no two in a row are the same


def _tensors(o):
    if torch.is_tensor(o):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _tensors(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _tensors(v)


def _case(name: str, mode: str, dtype: str, length: int, samples: int, row: int):
    """The ``row``-th requirements case (constructor variant) of the class at this length."""
    from foldjet_engine.measure import config

    cfg = config.Config(modules=(name,), backends=("cuda",), dtypes=(dtype,), modes=(mode,), lengths=(length,), samples="all")
    found = [c for c in config.cases(cfg) if c.samples == samples]
    assert len(found) > row, (name, mode, dtype, length, samples, row)
    return found[row]


def _step(case, chain: int = 2):
    """(run, set_input): ``run()`` -> the outputs (train: and every gradient) of ``chain`` blocks; ``set_input(i)`` writes input i in place."""
    from foldjet_engine.measure import config

    dev = torch.device("cuda")
    module = config.build(case, device=dev)
    module.set_backend("cuda")
    return _steps(module, config.inputs(case, module, device=dev), case.mode == "train", config.autocast(case), chain)


def _steps(module, inputs: dict, train: bool, autocast, chain: int):
    dev = torch.device("cuda")
    # stride-0 views share one stored value per row: write their base
    floats = [t for t in _tensors(inputs) if t.is_floating_point() and t.numel() > 1 and 0 not in t.stride()]
    first = [t.detach().clone() for t in floats]
    leaves = [t for t in inputs.values() if torch.is_tensor(t) and t.is_floating_point() and t.is_leaf] if train else []
    for t in leaves:
        t.requires_grad_(True)
    params = [p for p in module.parameters() if p.is_floating_point()] if train else []

    def set_input(i: int):
        with torch.no_grad():
            for t, b in zip(floats, first, strict=True):
                t.copy_(b if i == 0 else b.reshape(-1).roll(12347 * i).reshape(b.shape) * ((1 + 0.75 * i) * (-1) ** i))

    def forward():
        key = None
        kw = inputs
        for _ in range(chain):
            with torch.autocast("cuda", dtype=autocast, enabled=autocast is not None):
                out = module(**kw)
            y = out if torch.is_tensor(out) else None
            if key is None and y is not None:
                key = next((k for k, v in inputs.items() if torch.is_tensor(v) and v.shape == y.shape and v.is_floating_point()), "")
            if key:
                kw = {**inputs, key: y.to(inputs[key].dtype)}
        return [t for t in _tensors(out) if t.is_floating_point()]

    if not train:

        def run():
            with torch.no_grad():
                return forward()

        return run, set_input
    gen = torch.Generator(device=dev).manual_seed(3)
    upstream = [torch.randn(o.shape, generator=gen, device=dev).to(o.dtype) for o in forward() if o.requires_grad]

    def run_train():
        for t in (*params, *leaves):
            t.grad = None
        out = [t for t in forward() if t.requires_grad]
        torch.autograd.backward(out, upstream)
        return [*out, *(t.grad for t in (*params, *leaves) if t.grad is not None)]

    return run_train, set_input


def _mismatches(run, set_input) -> list:
    """[(replay number, input, wrong elements)] of the replays that differ from eager; [] is the pass."""

    def seeded():  # the dropout masks: the same offsets in eager and in the replay
        torch.manual_seed(5)

    eager = {}
    for i in (0, 1, 2):
        set_input(i)
        seeded()
        eager[i] = [t.detach().clone() for t in run()]
        seeded()
        again = [t.detach() for t in run()]
        assert all(torch.equal(a.nan_to_num(), b.nan_to_num()) for a, b in zip(eager[i], again, strict=True)), (
            "eager is not deterministic here"
        )
    assert all(t.isfinite().all() for t in eager[0])
    assert not torch.equal(eager[0][0], eager[1][0]), "the inputs do not change the output"
    set_input(0)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # the capture stream's own allocations and lazily made packs
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        out = run()
    bad = []
    for n, i in enumerate(ORDER):
        set_input(i)
        seeded()
        graph.replay()
        wrong = sum(int((a.nan_to_num() != b.nan_to_num()).sum()) for a, b in zip(out, eager[i], strict=True))
        if wrong:
            bad.append((n, i, wrong))
    torch.cuda.synchronize()
    del out, graph
    torch.cuda.empty_cache()
    return bad


def _rfd4_trunk(train: bool, length: int = 256):
    """RFD4Trunk: pair-biased attention and conditioned transition, triangle multiplications (training: with the fused pair write), PairTransition."""
    from foldjet_engine.modules import RFD4Trunk, RFD4TrunkConfig

    config = RFD4TrunkConfig(layers=3)
    gen = torch.Generator().manual_seed(0)
    model = RFD4Trunk(config)
    with torch.no_grad():  # the zero inits would hide whole paths; the frozen triangle LayerNorm biases stay zero
        for p in model.parameters():
            if p.requires_grad:
                r = torch.randn(p.shape, generator=gen)
                p.copy_(r / p.shape[-1] ** 0.5 if p.ndim >= 2 else 1 + 0.1 * r)
    model = model.cuda().train(train).set_backend("cuda")
    shapes = {"s": (1, length, config.token_dim), "z": (1, length, length, config.pair_dim), "cond": (1, length, config.cond_dim)}
    inputs = {k: torch.randn(v, generator=gen).cuda() for k, v in shapes.items()}
    inputs["s"], inputs["z"] = inputs["s"].bfloat16(), inputs["z"].bfloat16()
    mask = torch.ones(1, length, dtype=torch.bool, device="cuda")
    mask[:, length - length // 16 :] = False
    return _steps(model, {**inputs, "mask": mask}, train, torch.bfloat16, 1)


ATOM = (
    "AtomDiTProtenix",
    "AtomDiTOpenFold3",
    "AtomDiTBoltz2",
    "AtomDiTRoseTTAFold3",
    "AtomDiTChai1",
    "AtomDiTESMFold2",
    "AtomDiTESMFold2Pair",
)
TOKEN = ("TokenDiTProtenix", "TokenDiTBoltz2", "TokenDiTChai1", "TokenDiTRoseTTAFold3", "TokenDiTMiniWorld", "TokenDiTMiniWorldBiasOnly")
TRI = ("TriangleMultiplication", "TriangleMultiplicationRF3", "BidirectionalTriangleMultiplication")

# (class, mode, dtype, length, samples, requirements variant)
CASES = [
    *((m, "eval", "master", n, 5, 0) for m in TOKEN for n in (256, 768)),
    *((m, "eval", "float32", 256, 5, 0) for m in TOKEN),
    *((m, "train", "master", 256, 48, 0) for m in ("TokenDiTProtenix", "TokenDiTMiniWorld", "TokenDiTMiniWorldBiasOnly")),
    ("TokenDiTMiniWorldBiasOnly", "train", "float32", 256, 48, 0),
    *((m, "eval", d, 2048, 5, 0) for m in ATOM for d in ("master", "float32")),
    ("AtomDiTProtenix", "train", "master", 2048, 48, 0),
    *((m, "train", "master", 2048, 1, 0) for m in ATOM[1:5]),
    *(("SWAAtomTransformer", "eval", d, 2048, 5, 0) for d in ("master", "float32")),
    *((m, "eval", "master", n, 1, r) for m in TRI for n in (128, 256, 512) for r in (0, 1)),
    *(("TriangleMultiplication", "eval", "master", n, 1, r) for n in (128, 384) for r in (2, 4, 6, 8)),
    *((m, "train", "master", 256, 1, 0) for m in TRI),
    ("PairformerBlock", "eval", "master", 256, 1, 0),
    ("PairformerBlock", "eval", "master", 512, 1, 0),
    *(("Transition", "eval", "master", n, 1, r) for n in (256, 512) for r in range(8)),
    *(("Transition", "train", "master", 256, 1, r) for r in range(4)),
    ("PairEmbedGeom", "eval", "master", 256, 1, 0),
    ("PairEmbedCA", "eval", "master", 256, 1, 0),
    *(("LayerNorm", "train", d, 256, 1, 0) for d in ("master", "float32")),
    *(("AlignEuler", "eval", "float32", n, 5, 0) for n in (1024, 4096)),
    *(("AugmentNoise", "eval", "float32", n, 5, 0) for n in (1024, 4096)),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(map(str, c)))
def test_first_replay_after_an_input_change(case):
    run, set_input = _step(_case(*case))
    assert _mismatches(run, set_input) == []


@pytest.mark.parametrize("train", [False, True], ids=["eval", "train"])
def test_rfd4_trunk(train):
    assert _mismatches(*_rfd4_trunk(train)) == []


@pytest.mark.parametrize("dtype", ["float32", "master"])
@pytest.mark.parametrize("samples", [1, 5])
def test_the_caller_may_be_on_any_stream_of_the_pool(dtype, samples):
    """PyTorch hands out 32 streams in turn, so the caller's (or a capture's) stream can be one of the engine's cached side streams.
    AttentionPairBias training then has to join its other side streams all the same: capture on every stream of the pool."""
    run, set_input = _step(_case("AttentionPairBias", "train", dtype, 256, samples, 0), 1)
    set_input(0)
    run()
    torch.cuda.synchronize()
    want = [t.detach().clone() for t in run()]
    pool = list({s.cuda_stream: s for s in (torch.cuda.Stream() for _ in range(32))}.values())
    assert len(pool) == 32
    home = torch.cuda.current_stream()
    bad = []
    for k, stream in enumerate(pool):
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                out = run()
            graph.replay()
            torch.cuda.synchronize()
            if not all(torch.equal(a, b) for a, b in zip(out, want, strict=True)):
                bad.append((k, "values"))
        except RuntimeError as e:  # "capturing stream has unjoined work"; torch then stays on the capture stream
            bad.append((k, str(e).split("\n")[0]))
            torch.cuda.set_stream(home)
        out = graph = None
    assert bad == []


def test_a_missing_wait_is_caught(monkeypatch, tmp_path):
    """The atom block's last kernel (``post90t.cu``) built without its wait reads the attention output of the previous replay."""
    import shutil

    from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as atom

    src = tmp_path / "sm90_atom"
    shutil.copytree(atom._dir, src, ignore=shutil.ignore_patterns("__pycache__"))
    text = (src / "post90t.cu").read_text()
    assert text.count("\n  pdl_wait();") == 1
    (src / "post90t.cu").write_text(text.replace("\n  pdl_wait();", "\n"))
    case = _case("AtomDiTProtenix", "eval", "master", 2048, 5, 0)
    caches = [f for f in vars(atom).values() if hasattr(f, "cache_clear")]
    try:
        monkeypatch.setattr(atom, "_dir", src)
        for f in caches:
            f.cache_clear()
        assert _mismatches(*_step(case)), "the broken kernel was not caught"
    finally:
        monkeypatch.undo()
        for f in caches:
            f.cache_clear()
    assert _mismatches(*_step(case)) == []
