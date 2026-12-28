"""The transposed bf16 backward row kernels of the H100 atom DiT (tr_bwd90t / post_bwd90t / pre_bwd90t) against tr_bwd90 / post_bwd90 /
pre_bwd90: the error to fp64 at every tile height, option and conditioning mode, and a captured training step replayed on new inputs."""

import pytest
import torch

from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.h100,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90) row kernels"),
]
BF = torch.bfloat16
#: (rows, conditioning rows, shared): per-sample modulation in one round of CTAs, with persistent CTAs, repeated over five samples; the
#: shared conditioning in one round and with persistent CTAs
CASES = [(1024, 1024, False), (5120, 5120, False), (5120, 1024, False), (8192, 1024, True), (81920, 2048, True)]


@pytest.fixture(autouse=True)
def _restore():
    torch.manual_seed(0)
    old = k90._BWD_T[0]
    yield
    k90._BWD_T[0] = old


def _rn(*shape, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(BF)


def _pack():
    def prep(t):
        return k90._prep(t, False).contiguous()

    w = {"ab": _rn(512, 128, scale=0.09), "d": _rn(128, 256, scale=0.06), "o": _rn(128, 128, scale=0.09)}
    w["p"] = [_rn(128, 128, scale=0.09) for _ in range(4)]
    p = {
        "wab": prep(torch.cat([w["ab"][:256].view(4, 64, 128), w["ab"][256:].view(4, 64, 128)], 1)),
        "bs": torch.randn(128, device="cuda"),
        "wu": None,
    }
    half = [prep(x.T.contiguous().view(2, 64, 128)) for x in (w["o"], *w["p"])]
    pb = {
        "wabt": prep(w["ab"].T.contiguous().view(2, 64, 4, 128).permute(2, 0, 1, 3)),
        "wot": half[0],
        "wdt": prep(w["d"].T.contiguous().view(4, 64, 128)),
        "wbt": torch.stack(half[1:]).contiguous(),
    }
    return w, p, pb


def _ln(y):
    m = y.mean(-1, keepdim=True)
    r = (((y - m) ** 2).mean(-1, keepdim=True) + 1e-5).rsqrt()
    return (y - m) * r, r


def _ln_bwd(dn, n, r):
    return r * (dn - dn.mean(-1, keepdim=True) - n * (dn * n).mean(-1, keepdim=True))


def _err(got, gold):
    d = got.double() - gold
    return float(d.pow(2).mean().sqrt()), float(d.abs().max())


def _compare(run, gold, shared):
    """No tile height may be less accurate than the old kernel (rms; the largest single error may move by an order of summation).

    The column sums (1-D: 128 values, off by fp32 rounding alone, about 1e-7 of their size) depend on the order of the additions, torch's last
    one over the CTAs included: over 12 seeds the rms was 0.9 to 1.1 of the old kernels', a single draw of 128 values scatters more."""
    k90._BWD_T[0] = None
    old = [_err(r, g) for r, g in zip(run(), gold, strict=True)]
    for tile in ("auto",) if shared else (16, 32, "auto"):
        k90._BWD_T[0] = tile
        for n, (r, g) in enumerate(zip(run(), gold, strict=True)):
            rms, top = _err(r, g)
            a, b = (1.35, 2.5) if g.ndim == 1 else (1.01, 1.5)
            assert rms <= a * old[n][0] + 1e-12 and top <= b * old[n][1] + 1e-12, (tile, n, (rms, top), old[n])


def _setup(rows, nmod, shared):
    """-> modulation, K / V modulation, both per row in fp64, the ``shared`` argument, the reduction of a modulation gradient, a new dmod"""
    mod, mkv = _rn(nmod, 768, scale=0.5).sigmoid(), _rn(nmod, 256, scale=0.5)
    i = torch.arange(rows, device="cuda") % nmod

    def red(x):
        return x.view(rows // nmod // 4, 4, nmod, -1).sum(1) if shared else x

    def new():
        return torch.zeros(*((rows // (4 * nmod), nmod) if shared else (rows,)), 768, device="cuda", dtype=BF)

    return mod, mkv, mod.double()[i], mkv.double()[i], (4, nmod, 1) if shared else None, red, new


@pytest.mark.parametrize(("rows", "nmod", "shared"), CASES)
def test_transition(rows, nmod, shared):
    w, p, pb = _pack()
    mod, _, m, _, sh, red, _ = _setup(rows, nmod, shared)
    dy, t, x2 = _rn(rows, 128), _rn(rows, 128), _rn(rows, 128)
    s = m[:, 640:]
    dt, ab = dy.double() * s, x2.double() @ w["ab"].double().T
    a, b, dh = ab[:, :256], ab[:, 256:], dt @ w["d"].double()
    sg, dst = a.sigmoid(), dy.double() * t.double() * s * (1 - s)
    gold = [dt, a * sg * b, torch.cat([dh * b * sg * (1 + a * (1 - sg)), dh * a * sg], 1), red(dst), dst.sum(0)]

    def run():
        r = k90.tr_bwd(dy, t, mod, x2, p, pb, False, nmod, sh)
        return [r[0], r[1], r[2], r[3][..., 640:], r[4]]

    _compare(run, gold, shared)


@pytest.mark.parametrize("opts", [(), ("PARS",), ("IDENT", "NOOUT", "PARS")])
@pytest.mark.parametrize(("rows", "nmod", "shared"), CASES)
def test_post(opts, rows, nmod, shared):
    w, _, pb = _pack()
    mod, _, m, _, sh, red, new = _setup(rows, nmod, shared)
    dab, dy, a2, u, o = _rn(rows, 512, scale=0.5), _rn(rows, 128), _rn(rows, 128), _rn(rows, 128), _rn(rows, 128)
    sg = _rn(rows, 128).sigmoid()
    s2, so, noout = m[:, 384:512], m[:, 256:384], "NOOUT" in opts
    if noout:
        u = o
    dx2 = dab.double() @ w["ab"].double()
    n, r = _ln(a2.double())
    ln = _ln_bwd(dx2 * s2, n, r)
    ds2 = dx2 * n * (1 if "IDENT" in opts else s2 * (1 - s2))
    da = dy.double() + ln
    c = dy.double() if "PARS" in opts else da
    dso, du = c * u.double() * so * (1 - so), c * so
    dg, gate = (du, 1.0) if noout else (du @ w["o"].double(), sg.double())
    do = dg * gate
    dd = (do * o.double()).view(rows // nmod, nmod, 4, 32).sum(-1).permute(0, 2, 1)
    gold = [da, du, o.double() * gate, do, dd, dso.sum(0), ds2.sum(0)]
    gold += [dg * o.double() * gate * (1 - gate), red(torch.cat([dso, ds2, dx2], 1))]

    def run():
        dm, dp = new(), torch.zeros(rows, 512, device="cuda", dtype=BF)
        got = k90.post_bwd(dab, dy, a2, mod, u, sg, o, pb, dm, dp, nmod, False, 1e-5, nmod, sh, opts)
        return [*got, dp[:, :128], dm[..., 256:640]]

    _compare(run, gold, shared)


@pytest.mark.parametrize(("opts", "kv"), [((), 0), ((), 1), ((), 2), (("IDENT",), 2)])
@pytest.mark.parametrize(("rows", "nmod", "shared"), CASES)
def test_pre(opts, kv, rows, nmod, shared):
    w, p, pb = _pack()
    mod, mkv, m, mk, sh, red, new = _setup(rows, nmod, shared)
    dp, x1, x, da2 = _rn(rows, 512, scale=0.5), _rn(rows, 128), _rn(rows, 128), _rn(rows, 128)
    s1, q = m[:, :128], dp.double().view(rows, 4, 128)
    each = [q[:, i] @ w["p"][i].double() for i in range(4)]
    dx1, dkv, extra = each[0] + each[1], each[2] + each[3], 0.0
    if kv == 2:
        dx1, dk = dx1 + dkv, torch.zeros(rows, 256, device="cuda", dtype=torch.float64)
    else:
        sk = (mk[:, :128] + p["bs"].double()).sigmoid()
        n, r = _ln((x if kv else x1).double())
        ln = _ln_bwd(dkv * sk, n, r)
        dk = torch.cat([dkv * n * sk * (1 - sk), dkv], 1)
        dx1, extra = (dx1, ln) if kv else (dx1 + ln, 0.0)
    n, r = _ln(x.double())
    ds1 = dx1 * n * (1 if "IDENT" in opts else s1 * (1 - s1))
    gold = [da2.double() + _ln_bwd(dx1 * s1, n, r) + extra, red(dk), ds1.sum(0), dk[:, :128].sum(0), q[:, 1].sum(0)]
    gold.append(red(torch.cat([ds1, dx1], 1)))

    def run():
        dm = new()
        got = k90.pre_bwd(dp, x1, x, mod, mkv, da2, pb, p, dm, False, 1e-5, nmod, sh, kv, opts)
        return [*got, dm[..., :256]]

    _compare(run, gold, shared)


@pytest.mark.parametrize("name", ["AtomDiTProtenix", "AtomDiTOpenFold3", "AtomDiTBoltz2", "AtomDiTRoseTTAFold3", "AtomDiTChai1"])
@pytest.mark.parametrize("samples", [1, 8])
def test_training_graph_on_new_inputs(name, samples):
    """Two blocks in a captured training step: every replay on inputs changed in place equals the eager step on them, all gradients
    included (a kernel that reads an array before its writer has ended sees the last replay's values)."""
    from foldjet_engine.measure import config as C

    cfg = C.Config(modules=(name,), backends=("cuda",), dtypes=("master",), modes=("train",), lengths=(2048,), samples="all")
    cases = [c for c in C.cases(cfg) if f" S{samples} " in c.label]
    if not cases:
        pytest.skip(f"no S{samples} row")
    module = C.build(cases[0], device=torch.device("cuda"))
    inp = C.inputs(cases[0], module, device=torch.device("cuda"))
    module.set_backend("cuda")
    key = "single" if "single" in inp else next(iter(inp))  # the atom activations
    leaves = {n: v.detach().requires_grad_() for n, v in inp.items() if torch.is_tensor(v) and v.is_floating_point() and "mask" not in n}
    wrt = [*leaves.values(), *module.parameters()]
    seed = torch.randn_like(leaves[key])

    def step():
        with torch.autocast("cuda", dtype=BF):
            x = leaves[key]
            for _ in range(2):
                x = module(**{**inp, **leaves, key: x})
        return [x.detach(), *(g for g in torch.autograd.grad((x.float() * seed).sum(), wrt, allow_unused=True) if g is not None)]

    for _ in range(2):
        step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step()
    first = {n: v.detach().clone() for n, v in leaves.items()}
    for scale in (1.5, 0.5, 1.0):
        with torch.no_grad():
            for n, v in leaves.items():
                v.copy_(first[n] * scale)
        graph.replay()
        got = [x.clone() for x in out]
        want = step()
        assert len(got) == len(want) > 3
        for i, (g, e) in enumerate(zip(got, want, strict=True)):
            assert torch.equal(g, e), (scale, i, tuple(g.shape), float((g.float() - e.float()).abs().max()))
