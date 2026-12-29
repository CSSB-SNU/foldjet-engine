"""The opt-in approximate atom attention forms (colabfold-cuda's, sm100_atom_local/lattn90_cfa.cu, FOLDJET_CF_ATOM_APPROX): each mode's window
attention against fp64 next to main's h_attn_fwd, the f16 P V overflow redo, the f16 q / k / v of the pre kernels (QKV_F16), and the module:
off is the default and leaves the output untouched, every mode runs the five AtomDiT classes."""

import pytest
import torch

from foldjet_engine.kernels.augmented_attention.cuda import sm90_atom as k90
from foldjet_engine.kernels.augmented_attention.cuda import sm100_atom_local as local
from foldjet_engine.kernels.integrations import local_dit_h100 as ldh

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.h100,
    pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 (sm_90) kernels"),
]
LOG2E = 1.4426950408889634


def _case(A, N, nreal, seed, vscale=1.0, voff=0.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(A, N, 128, generator=g, device="cuda").bfloat16()
    k = torch.randn(A, N, 128, generator=g, device="cuda").bfloat16()
    v = (torch.randn(A, N, 128, generator=g, device="cuda") * vscale + voff).bfloat16()
    nwin = N // 32
    key = 32 * torch.arange(nwin, device="cuda")[:, None] - 48 + torch.arange(128, device="cuda")[None]
    ok = (key >= 0) & (key < nreal)
    b2 = (torch.randn(4, nwin, 32, 128, generator=g, device="cuda") * LOG2E).masked_fill(~ok[None, :, None, :], float("-inf")).contiguous()
    return q, k, v, b2, key


def _gold(q, k, v, b2, key):
    A, N, _ = q.shape
    nwin = N // 32
    kc = key.clamp(0, N - 1)
    s = torch.einsum("awihd,awjhd->awhij", q.double().view(A, nwin, 32, 4, 32), k.double()[:, kc].view(A, nwin, 128, 4, 32)) * 32**-0.5
    p = torch.softmax(s + (b2.double() / LOG2E).permute(1, 0, 2, 3)[None], -1)
    return torch.einsum("awhij,awjhd->awihd", p, v.double()[:, kc].view(A, nwin, 128, 4, 32)).reshape(A, N, 128)


def _run(mode, q, k, v, b2, ovf=None):
    f16 = mode & local.CFA_F16
    qkv = [t.half() if f16 else t for t in (q, k, v)]
    return local.attn_fwd_cfa(*qkv, b2.half() if mode & local.CFA_B16 else b2, mode, 1, ovf)[0]


@pytest.mark.parametrize("mode", local.CFA_MODES)
@pytest.mark.parametrize("A,N,nreal", [(5, 1024, 1024), (3, 2048, 1777)])
def test_modes_against_fp64(mode, A, N, nreal):
    q, k, v, b2, key = _case(A, N, nreal, 1)
    gold = _gold(q, k, v, b2, key)[:, :nreal]
    ref = local.attn_fwd_mma(q, k, v, b2)[0][:, :nreal].double()
    out = _run(mode, q, k, v, b2)
    assert torch.isfinite(out.float()).all()
    out = out[:, :nreal].double()
    e_ref = ((ref - gold).abs().max() / gold.abs().max()).item()
    e = ((out - gold).abs().max() / gold.abs().max()).item()
    r_ref, r = ((ref - gold).norm() / gold.norm()).item(), ((out - gold).norm() / gold.norm()).item()
    lim = 2.5 if mode == local.CFA_HE else 2.0  # HE without F16: the exp of a bf16 argument (measured 2.0x main at A 5, N 1024)
    assert e <= 8e-3 and e <= lim * e_ref, (e, e_ref)
    assert r <= 1.7 * r_ref, (r, r_ref)


def test_pvh_overflow_redo():
    q, k, v, b2, key = _case(5, 1024, 1024, 2, vscale=3000.0, voff=1500.0)  # |P V| beyond f16 in the f16 accumulators: redone in f32
    gold = _gold(q, k, v, b2, key)
    ovf = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = _run(31, q, k, v, b2, ovf).double()
    assert ovf.item() > 0
    assert ((out - gold).abs().max() / gold.abs().max()).item() <= 8e-3


def test_pre_qkv_f16():
    """QKV_F16 stores the same q / k / v values in f16 (the gate stays bf16); the default build is untouched."""
    torch.manual_seed(0)
    M = 4096
    x = torch.randn(M, 128, device="cuda").bfloat16()
    mod = torch.randn(M, 768, device="cuda").bfloat16() * 0.3
    mkv = torch.randn(M, 256, device="cuda").bfloat16() * 0.3
    p = {
        "pre": k90._prep(torch.randn(512, 128, device="cuda") * 0.09, False).bfloat16().contiguous(),
        "bq": torch.randn(128, device="cuda"),
        "bs": torch.randn(128, device="cuda"),
    }
    for tile in (None, "auto"):
        k90._PRE_T[0] = tile
        try:
            a = k90.pre_fwd(x, mod, mkv, dict(p), False, nmod=M)
            b = k90.pre_fwd(x, mod, mkv, dict(p), False, nmod=M, options=("QKV_F16",))
        finally:
            k90._PRE_T[0] = "auto"
        assert torch.equal(a[1], b[1])  # gate
        for i in (0, 2, 3):
            ah, bh = a[i].float(), b[i].view(torch.float16).float()
            assert ((ah - bh).abs() <= 2.0**-7 * ah.abs() + 1e-6).all()  # one bf16 vs one f16 rounding of the same fp32 value


@pytest.mark.parametrize("cls", ["AtomDiTProtenix", "AtomDiTOpenFold3", "AtomDiTBoltz2", "AtomDiTRoseTTAFold3", "AtomDiTChai1"])
def test_module_modes(cls):
    from foldjet_engine.measure import config

    cfg = config.Config(modules=(cls,), backends=("cuda",), dtypes=("master",), modes=("eval",), lengths=(1024,), samples="all")
    case = next(iter(config.cases(cfg)))
    m = config.build(case, device=torch.device("cuda")).set_backend("cuda").eval()
    inputs = config.inputs(case, m, device=torch.device("cuda"))
    assert ldh.CF_APPROX[0] == 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        base = m(**inputs).float()
        ldh.CF_APPROX[0] = local.CFA_B16  # the default length gate (CF_MIN_N 2048) keeps N 1024 on main's path
        try:
            assert torch.equal(m(**inputs).float(), base)
        finally:
            ldh.CF_APPROX[0] = 0
        for mode in local.CFA_MODES:
            ldh.CF_APPROX[0], gate, ldh.CF_MIN_N[0] = mode, ldh.CF_MIN_N[0], 0
            try:
                out = m(**inputs).float()
            finally:
                ldh.CF_APPROX[0], ldh.CF_MIN_N[0] = 0, gate
            assert torch.isfinite(out).all()
            assert ((out - base).abs().max() / base.abs().max()).item() < 2e-2, mode
        assert torch.equal(m(**inputs).float(), base)


@pytest.mark.parametrize("cls", ["AtomDiTProtenix", "AtomDiTRoseTTAFold3"])
def test_module_fp32_keeps_main(cls):
    """fp32 blocks never take the approximate route, whatever the switch and the length gate say."""
    from foldjet_engine.measure import config

    cfg = config.Config(modules=(cls,), backends=("cuda",), dtypes=("float32",), modes=("eval",), lengths=(1024,), samples="all")
    case = next(iter(config.cases(cfg)))
    m = config.build(case, device=torch.device("cuda")).set_backend("cuda").eval()
    inputs = config.inputs(case, m, device=torch.device("cuda"))
    with torch.no_grad():
        base = m(**inputs)
        ldh.CF_APPROX[0], gate, ldh.CF_MIN_N[0] = 31, ldh.CF_MIN_N[0], 0
        try:
            out = m(**inputs)
        finally:
            ldh.CF_APPROX[0], ldh.CF_MIN_N[0] = 0, gate
    assert torch.equal(out, base)
