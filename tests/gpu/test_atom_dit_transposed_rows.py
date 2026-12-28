"""The transposed bf16 row kernels of the H100 atom DiT (pre90t / post90t) against pre90 / post90: the error to fp64 at every tile height,
option and save mode, the automatic choice, and a captured graph against the eager call."""

import pytest
import torch

from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.h100,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90) row kernels"),
]
BF = torch.bfloat16


def _rn(*shape, scale=1.0):
    return torch.randn(*shape, device="cuda") * scale


def _pack():
    w = {n: _rn(*s, scale=c).to(BF) for n, s, c in [("wo", (128, 128), 0.09), ("wa", (256, 128), 0.09), ("wb", (256, 128), 0.09)]}
    w |= {"wd": _rn(128, 256, scale=0.06).to(BF), "wu": _rn(256, 128, scale=0.09).to(BF), "pre": _rn(512, 128, scale=0.09).to(BF)}
    p = {
        "wo": w["wo"],
        "wab": torch.cat([w["wa"].view(4, 64, 128), w["wb"].view(4, 64, 128)], 1),
        "wd": w["wd"].view(128, 4, 64).permute(1, 0, 2),
        "wu": w["wu"].view(4, 64, 128),
        "pre": w["pre"],
    }
    return w, {n: k90._prep(t, False).contiguous() for n, t in p.items()} | {"bq": _rn(128), "bs": _rn(128)}


def _ln(y, rms):
    mu = 0 if rms else y.mean(-1, keepdim=True)
    return (y - mu) / (((y - mu) ** 2).mean(-1, keepdim=True) + 1e-5).sqrt()


def _post_gold(a, o, sg, mod, w, opts):
    w = {n: t.double() for n, t in w.items()}
    a, o, sg = a.double(), o.double(), sg.double()
    m = mod.double()[torch.arange(a.shape[0], device="cuda") % mod.shape[0]]
    u = o if "NOOUT" in opts else (o * sg) @ w["wo"].T
    a2 = a + m[:, 256:384] * u
    x2 = _ln(a if "PARS" in opts else a2, "RMS" in opts) * m[:, 384:512] + m[:, 512:640]
    h = torch.nn.functional.silu(x2 @ w["wa"].T) * (x2 @ w["wb"].T)
    if "UP" in opts:
        h = h * (x2 @ w["wu"].T)
    t = h @ w["wd"].T
    return a2 + m[:, 640:] * t, u, a2, x2, t


def _pre_gold(x, mod, mkv, w, p, par, opts, kq):
    i = torch.arange(x.shape[0], device="cuda") % mod.shape[0]
    x, m, mk, w, rms = x.double(), mod.double()[i], mkv.double()[i], w["pre"].double(), "RMS" in opts
    x1 = _ln(x, rms) * m[:, :128] + m[:, 128:256]
    xkv = x1 if par == 2 else _ln(x if par else x1, rms) * torch.sigmoid(mk[:, :128] + p["bs"].double()) + mk[:, 128:]
    q, sg = x1 @ w[:128].T + p["bq"].double(), torch.sigmoid(x1 @ w[128:256].T)
    k, v = xkv @ w[256:384].T, xkv @ w[384:].T
    raw = torch.cat([q, k], 1)
    if kq is None:
        return q, sg, k, v, x1, xkv
    wq, bq, wk, bk = kq.double().chunk(4)
    return _ln(q, False) * wq + bq, sg, _ln(k, False) * wk + bk, v, x1, xkv, raw


def _err(got, gold):
    d = got.double() - gold
    return float(d.pow(2).mean().sqrt()), float(d.abs().max())


def _compare(run, switch, tiles, gold):
    """No tile height may be less accurate than the old kernel (rms; the largest single error may move by an order of summation)."""
    switch[0] = None
    old = [_err(r, g) for r, g in zip(run(), gold, strict=True)]
    for tile in tiles:
        switch[0] = tile
        for n, (r, g) in enumerate(zip(run(), gold, strict=True)):
            rms, top = _err(r, g)
            assert rms <= 1.01 * old[n][0] and top <= 1.5 * old[n][1], (tile, n, (rms, top), old[n])


@pytest.fixture(autouse=True)
def _restore():
    torch.manual_seed(0)
    old = k90._PRE_T[0], k90._POST_T[0]
    yield
    k90._PRE_T[0], k90._POST_T[0] = old


@pytest.mark.parametrize("opts", [(), ("UP",), ("PARS",), ("NOOUT", "PARS"), ("RMS",)])
@pytest.mark.parametrize(("rows", "samples"), [(1024, 1), (5120, 5)])
def test_post(opts, rows, samples):
    w, p = _pack()
    a, o, sg, mod = (
        _rn(rows, 128).to(BF),
        _rn(rows, 128).to(BF),
        _rn(rows, 128).sigmoid().to(BF),
        _rn(rows // samples, 768, scale=0.5).to(BF),
    )
    gold = _post_gold(a, o, sg, mod, w, opts)

    def run():
        saved = k90.post_fwd(a, o, sg, mod, p, False, save=True, nmod=rows // samples, options=opts)
        assert torch.equal(saved[0], k90.post_fwd(a, o, sg, mod, p, False, nmod=rows // samples, options=opts))
        return saved

    _compare(run, k90._POST_T, [*k90.POST_T_NA, "auto"], gold)


@pytest.mark.parametrize(("opts", "par"), [((), 0), ((), 1), ((), 2), (("KQLN",), 2), (("RMS",), 1)])
@pytest.mark.parametrize(("rows", "samples"), [(1024, 1), (25600, 5)])
def test_pre(opts, par, rows, samples):
    w, p = _pack()
    n, kq = rows // samples, _rn(512) if "KQLN" in opts else None
    x, mod, mkv = _rn(rows, 128).to(BF), _rn(n, 768, scale=0.5).to(BF), _rn(n, 256).to(BF)
    gold = _pre_gold(x, mod, mkv, w, p, par, opts, kq)

    def run():
        saved = k90.pre_fwd(x, mod, mkv, p, False, save=True, nmod=n, parallel_kv=par, options=opts, kq=kq)
        plain = k90.pre_fwd(x, mod, mkv, p, False, nmod=n, parallel_kv=par, options=opts, kq=kq)
        assert all(torch.equal(s, t) for s, t in zip(saved[:4], plain, strict=True))
        return saved

    _compare(run, k90._PRE_T, [16, 32, 48, 64, "64p", *([] if kq is not None else [80]), "auto"], gold)


@pytest.mark.parametrize(
    "name",
    [
        "AtomDiTProtenix",
        "AtomDiTBoltz2",
        "AtomDiTRoseTTAFold3",
        "AtomDiTChai1",
        "AtomDiTOpenFold3",
        "AtomDiTESMFold2Pair",
        "AtomDiTESMFold2",
    ],
)
@pytest.mark.parametrize("samples", [1, 5])
def test_module_graph_matches_eager(name, samples):
    """Three blocks back to back in a captured step (the kernels overlap there): every replay on new inputs equals the eager output."""
    from foldjet_engine.measure import config as C

    cfg = C.Config(modules=(name,), backends=("cuda",), dtypes=("master",), modes=("eval",), lengths=(2048,), samples="all")
    case = next(c for c in C.cases(cfg) if f" S{samples} " in c.label and " D" not in c.label)
    module = C.build(case, device=torch.device("cuda"))
    inp = C.inputs(case, module, device=torch.device("cuda"))
    module.set_backend("cuda")
    key = "single" if "single" in inp else next(iter(inp))  # the atom activations

    def step():
        x = inp[key]
        for _ in range(3):
            x = module(**{**inp, key: x})
        return x

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        eager = step().clone()
        assert torch.equal(eager, step())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = step()
        first = inp[key].clone()
        for scale in (2, 3, 1):  # new inputs: a kernel that reads ahead of its predecessor's end sees the last replay's values
            inp[key].copy_(first * scale)
            graph.replay()
            got = out.clone()
            assert torch.equal(step(), got)


@pytest.mark.parametrize(("length", "samples"), [(1024, 1), (1024, 5), (4096, 5)])
def test_swa_inference_rows(length, samples):
    """The out-projection + FFN of ESMFold2's SWA block: no less accurate than the slab kernels it replaces."""
    from foldjet_engine.kernels.swa_dit import dispatch

    rows = length * samples
    w, _ = _pack()
    wu = torch.cat([w["wa"], w["wb"]])
    q, g, o, mod = _rn(rows, 128).to(BF), _rn(rows, 128).to(BF), _rn(rows, 128).to(BF), _rn(length, 768, scale=0.5)
    ext = dispatch._cuda("slab", True, q.device)
    q1, _ = ext.oproj_fwd(q, g, o, mod, w["wo"], samples, 1, length, False)
    old = ext.ffn_fwd(q1, mod, wu, w["wd"], samples, 1, length, 1e-5, False)[0]
    m = mod.double()[torch.arange(rows, device="cuda") % length]
    gold1 = q.double() + m[:, 256:384] * ((g.double().sigmoid() * o.double()) @ w["wo"].double().T)
    y = _ln(gold1, True) * (1 + m[:, 512:640]) + m[:, 384:512]
    h = torch.nn.functional.silu(y @ w["wa"].double().T) * (y @ w["wb"].double().T)
    gold = gold1 + m[:, 640:] * (h @ w["wd"].double().T)
    pack = k90.swa_pack(w["wo"], wu, w["wd"])
    base = _err(old, gold)
    for tile in [*k90.POST_T_NA, "auto"]:
        na = k90.post_t_na(rows) if tile == "auto" else tile
        rms, top = _err(k90._post_fwd_t(q, o, g, mod, pack, False, 1e-5, length, ("RMS", "SWA"), na), gold)
        assert rms <= 1.01 * base[0] and top <= 1.5 * base[1], (tile, (rms, top), base)
