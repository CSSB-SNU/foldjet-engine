"""Hostile verification of H100 MSABlock cross-module boundary fusion (``modules.msa.msa_block``).

Verifies full ``MSABlock`` (``OPM -> PWA -> MSA Transition``) outputs (``m_out``, ``z_out``), input gradients
(``dm``, ``dz``), and all parameter gradients against an FP64 reference across:
  - ``S=64, L=384 & 768`` with ``c=8`` and ``c=32`` (multi-seed)
  - Odd unaligned shapes ``(S=37, L=100)`` with masks
  - ``normalize_before_proj=False`` (``after=True``)
  - ``pair.requires_grad=False`` (``write_dzo=False``)
  - CUDA graph capture + replay
"""

import copy

import pytest
import torch

from foldjet_engine.kernels.integrations import msa_attention_transition_h100 as fused
from foldjet_engine.measure import config as C
from foldjet_engine.measure import speed
from foldjet_engine.modules import MSAPairWeightedAveraging, OuterProductMean, Transition
from foldjet_engine.modules.msa import msa_block
from foldjet_engine.modules.primitives import key_mask

pytestmark = [pytest.mark.gpu, pytest.mark.h100]


def _make_block(c: int, *, seed: int, normalize_before_proj: bool = True, master_weights: bool = False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    opm = OuterProductMean(
        64, 128, 32, normalize_before_proj=normalize_before_proj, master_weights=master_weights, backend="pytorch"
    ).cuda().train()
    pwa = MSAPairWeightedAveraging(
        64, 128, 8, c, p_drop=0.0, master_weights=master_weights, backend="pytorch"
    ).cuda().train()
    tr = Transition(64, 4, master_weights=master_weights, backend="pytorch").cuda().train()
    for mod in (opm, pwa, tr):
        C.randomize(mod, g)
    return opm, pwa, tr, g


def _run_unfused(opm, pwa, tr, m, z, mm, pm, dm_out, dz_out):
    m = m.detach().clone().requires_grad_(True)
    z = z.detach().clone().requires_grad_(z.requires_grad)
    z1 = opm(m, mm, residual=z)
    m1 = pwa(m, z1, pm)
    m2 = tr(m1)
    torch.autograd.backward((m2, z1), (dm_out, dz_out))
    pgrads = {f"{mn}.{pn}": p.grad.detach().clone() for mn, mod in (("opm", opm), ("pwa", pwa), ("tr", tr)) for pn, p in mod.named_parameters()}
    return m2.detach(), z1.detach(), m.grad.detach(), (z.grad.detach() if z.grad is not None else None), pgrads


def _run_fused(opm, pwa, tr, m, z, mm, pm, dm_out, dz_out):
    m = m.detach().clone().requires_grad_(True)
    z = z.detach().clone().requires_grad_(z.requires_grad)
    m2, z1 = msa_block(opm, pwa, tr, m, z, mm, pm)
    torch.autograd.backward((m2, z1), (dm_out, dz_out))
    pgrads = {f"{mn}.{pn}": p.grad.detach().clone() for mn, mod in (("opm", opm), ("pwa", pwa), ("tr", tr)) for pn, p in mod.named_parameters()}
    return m2.detach(), z1.detach(), m.grad.detach(), (z.grad.detach() if z.grad is not None else None), pgrads


def _rel_rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (a.double() - ref.double()).pow(2).mean().sqrt().item()
    denom = ref.double().pow(2).mean().sqrt().item()
    return diff / max(denom, 1e-8)


@pytest.mark.parametrize(
    "s,length,c,seed,masked,norm_before,master,z_grad",
    [
        (64, 384, 8, 11, True, True, False, True),
        (64, 384, 8, 22, False, True, True, True),
        (64, 384, 32, 33, True, True, False, True),
        (64, 384, 32, 44, True, False, True, True),
        (64, 768, 8, 55, True, True, False, True),
        (64, 768, 32, 66, True, True, False, True),
        (37, 100, 8, 77, True, True, False, True),
        (37, 100, 32, 88, True, True, False, True),
        (64, 384, 8, 99, True, True, False, False),
        (64, 384, 32, 101, True, True, False, False),
    ],
)
def test_msa_block_fp64_oracle(s, length, c, seed, masked, norm_before, master, z_grad) -> None:
    opm_ref, pwa_ref, tr_ref, g = _make_block(c, seed=seed, normalize_before_proj=norm_before, master_weights=master)
    opm_u, pwa_u, tr_u = copy.deepcopy(opm_ref), copy.deepcopy(pwa_ref), copy.deepcopy(tr_ref)
    opm_f, pwa_f, tr_f = copy.deepcopy(opm_ref), copy.deepcopy(pwa_ref), copy.deepcopy(tr_ref)
    for mod in (opm_u, pwa_u, tr_u, opm_f, pwa_f, tr_f):
        mod.set_backend("cuda")

    m = torch.randn(1, s, length, 64, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_(True)
    z = torch.randn(1, length, length, 128, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_(z_grad)
    mm = (torch.rand(1, s, length, device="cuda", generator=g) > 0.15) if masked else None
    pm = key_mask(1, length, device="cuda") if masked else None
    dm_out = torch.randn(1, s, length, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    dz_out = torch.randn(1, length, length, 128, device="cuda", dtype=torch.bfloat16, generator=g)

    assert fused.msa_block_refusal(opm_f, pwa_f, tr_f, m, z, mm, pm) is None

    # FP64 oracle
    m_g = m.detach().double().requires_grad_(True)
    z_g = z.detach().double().requires_grad_(z_grad)
    m2_g, z1_g, dm_g, dz_g, pg_g = _run_unfused(
        opm_ref.double(), pwa_ref.double(), tr_ref.double(), m_g, z_g, mm, pm, dm_out.double(), dz_out.double()
    )

    # Unfused CUDA baseline
    m2_u, z1_u, dm_u, dz_u, pg_u = _run_unfused(opm_u, pwa_u, tr_u, m, z, mm, pm, dm_out, dz_out)

    # Fused MSABlock CUDA
    m2_f, z1_f, dm_f, dz_f, pg_f = _run_fused(opm_f, pwa_f, tr_f, m, z, mm, pm, dm_out, dz_out)

    assert torch.isfinite(m2_f).all() and torch.isfinite(z1_f).all() and torch.isfinite(dm_f).all()
    if z_grad:
        assert dz_f is not None and torch.isfinite(dz_f).all()
    else:
        assert dz_f is None

    checks = [("m_out", m2_f, m2_u, m2_g), ("z_out", z1_f, z1_u, z1_g), ("dm", dm_f, dm_u, dm_g)]
    if z_grad:
        checks.append(("dz", dz_f, dz_u, dz_g))
    checks.extend((f"grad:{k}", pg_f[k], pg_u[k], pg_g[k]) for k in pg_g)

    for name, val_f, val_u, val_g in checks:
        assert torch.isfinite(val_f).all(), f"{name} non-finite"
        ef = _rel_rms(val_f, val_g)
        eu = _rel_rms(val_u, val_g)
        assert ef <= max(1.15 * eu + 1e-3, 0.015), f"{name}: fused rel_rms={ef:.5e} vs unfused={eu:.5e}"


@pytest.mark.parametrize("c", [8, 32])
def test_msa_block_cuda_graph(c: int) -> None:
    opm, pwa, tr, g = _make_block(c, seed=202 + c)
    for mod in (opm, pwa, tr):
        mod.set_backend("cuda")
    m = torch.randn(1, 64, 384, 64, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_(True)
    z = torch.randn(1, 384, 384, 128, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_(True)
    mm = torch.ones(1, 64, 384, device="cuda", dtype=torch.bool)
    pm = key_mask(1, 384, device="cuda")
    dm_out = torch.randn_like(m)
    dz_out = torch.randn_like(z)

    def step():
        m.grad = None
        z.grad = None
        for mod in (opm, pwa, tr):
            for p in mod.parameters():
                p.grad = None
        m2, z1 = msa_block(opm, pwa, tr, m, z, mm, pm)
        torch.autograd.backward((m2, z1), (dm_out, dz_out))
        return m2, z1

    eager_m2, eager_z1 = step()
    eager_m2, eager_z1 = eager_m2.detach().clone(), eager_z1.detach().clone()
    eager_dm, eager_dz = m.grad.detach().clone(), z.grad.detach().clone()

    out = {}

    def gstep():
        out["m2"], out["z1"] = step()

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        gstep()
    stream.synchronize()
    graph = speed._capture(gstep, stream)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out["m2"], eager_m2)
        assert torch.equal(out["z1"], eager_z1)
        assert torch.equal(m.grad, eager_dm)
        assert torch.equal(z.grad, eager_dz)


@pytest.mark.parametrize(
    "s,length,c,seed,masked,master",
    [
        (64, 384, 8, 301, True, False),
        (64, 384, 32, 302, True, True),
        (64, 768, 8, 303, True, False),
        (64, 768, 32, 304, True, False),
        (37, 100, 8, 305, True, False),
        (37, 100, 32, 306, True, False),
    ],
)
def test_msa_block_with_pair_transition_fp64_oracle(s, length, c, seed, masked, master) -> None:
    opm_ref, pwa_ref, tr_ref, g = _make_block(c, seed=seed, master_weights=master)
    ptr_ref = Transition(128, 4, master_weights=master, backend="pytorch").cuda().train()
    C.randomize(ptr_ref, g)

    opm_u, pwa_u, tr_u, ptr_u = copy.deepcopy(opm_ref), copy.deepcopy(pwa_ref), copy.deepcopy(tr_ref), copy.deepcopy(ptr_ref)
    opm_f, pwa_f, tr_f, ptr_f = copy.deepcopy(opm_ref), copy.deepcopy(pwa_ref), copy.deepcopy(tr_ref), copy.deepcopy(ptr_ref)
    for mod in (opm_u, pwa_u, tr_u, ptr_u, opm_f, pwa_f, tr_f, ptr_f):
        mod.set_backend("cuda")

    m = torch.randn(1, s, length, 64, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_(True)
    z = torch.randn(1, length, length, 128, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_(True)
    mm = (torch.rand(1, s, length, device="cuda", generator=g) > 0.15) if masked else None
    pm = key_mask(1, length, device="cuda") if masked else None
    dm_out = torch.randn(1, s, length, 64, device="cuda", dtype=torch.bfloat16, generator=g)
    dz_out = torch.randn(1, length, length, 128, device="cuda", dtype=torch.bfloat16, generator=g)

    def run_unfused(opm, pwa, tr, ptr, mi, zi, dmo, dzo):
        mi = mi.detach().clone().requires_grad_(True)
        zi = zi.detach().clone().requires_grad_(True)
        z1 = opm(mi, mm, residual=zi)
        m1 = pwa(mi, z1, pm)
        m2 = tr(m1)
        z2 = ptr(z1)
        torch.autograd.backward((m2, z2), (dmo, dzo))
        pgrads = {
            f"{mn}.{pn}": p.grad.detach().clone()
            for mn, mod in (("opm", opm), ("pwa", pwa), ("tr", tr), ("ptr", ptr))
            for pn, p in mod.named_parameters()
        }
        return m2.detach(), z2.detach(), mi.grad.detach(), zi.grad.detach(), pgrads

    def run_fused(opm, pwa, tr, ptr, mi, zi, dmo, dzo):
        mi = mi.detach().clone().requires_grad_(True)
        zi = zi.detach().clone().requires_grad_(True)
        m2, z2 = msa_block(opm, pwa, tr, mi, zi, mm, pm, pair_transition=ptr)
        torch.autograd.backward((m2, z2), (dmo, dzo))
        pgrads = {
            f"{mn}.{pn}": p.grad.detach().clone()
            for mn, mod in (("opm", opm), ("pwa", pwa), ("tr", tr), ("ptr", ptr))
            for pn, p in mod.named_parameters()
        }
        return m2.detach(), z2.detach(), mi.grad.detach(), zi.grad.detach(), pgrads

    assert fused.msa_block_refusal(opm_f, pwa_f, tr_f, m, z, mm, pm, pair_transition=ptr_f) is None

    m2_g, z2_g, dm_g, dz_g, pg_g = run_unfused(
        opm_ref.double(), pwa_ref.double(), tr_ref.double(), ptr_ref.double(), m.double(), z.double(), dm_out.double(), dz_out.double()
    )
    m2_u, z2_u, dm_u, dz_u, pg_u = run_unfused(opm_u, pwa_u, tr_u, ptr_u, m, z, dm_out, dz_out)
    m2_f, z2_f, dm_f, dz_f, pg_f = run_fused(opm_f, pwa_f, tr_f, ptr_f, m, z, dm_out, dz_out)

    checks = [("m_out", m2_f, m2_u, m2_g), ("z_out", z2_f, z2_u, z2_g), ("dm", dm_f, dm_u, dm_g), ("dz", dz_f, dz_u, dz_g)]
    checks.extend((f"grad:{k}", pg_f[k], pg_u[k], pg_g[k]) for k in pg_g)
    for name, val_f, val_u, val_g in checks:
        assert torch.isfinite(val_f).all(), f"{name} non-finite"
        ef = _rel_rms(val_f, val_g)
        eu = _rel_rms(val_u, val_g)
        assert ef <= max(1.15 * eu + 1e-3, 0.015), f"{name}: fused rel_rms={ef:.5e} vs unfused={eu:.5e}"


@pytest.mark.parametrize("c", [8, 32])
def test_msa_block_pair_transition_cuda_graph(c: int) -> None:
    opm, pwa, tr, g = _make_block(c, seed=402 + c)
    ptr = Transition(128, 4, backend="cuda").cuda().train()
    C.randomize(ptr, g)
    for mod in (opm, pwa, tr):
        mod.set_backend("cuda")
    m = torch.randn(1, 64, 384, 64, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_(True)
    z = torch.randn(1, 384, 384, 128, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_(True)
    mm = torch.ones(1, 64, 384, device="cuda", dtype=torch.bool)
    pm = key_mask(1, 384, device="cuda")
    dm_out = torch.randn_like(m)
    dz_out = torch.randn_like(z)

    def step():
        m.grad = None
        z.grad = None
        for mod in (opm, pwa, tr, ptr):
            for p in mod.parameters():
                p.grad = None
        m2, z2 = msa_block(opm, pwa, tr, m, z, mm, pm, pair_transition=ptr)
        torch.autograd.backward((m2, z2), (dm_out, dz_out))
        return m2, z2

    eager_m2, eager_z2 = step()
    eager_m2, eager_z2 = eager_m2.detach().clone(), eager_z2.detach().clone()
    eager_dm, eager_dz = m.grad.detach().clone(), z.grad.detach().clone()

    out = {}

    def gstep():
        out["m2"], out["z2"] = step()

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        gstep()
    stream.synchronize()
    graph = speed._capture(gstep, stream)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out["m2"], eager_m2)
        assert torch.equal(out["z2"], eager_z2)
        # Transition(128, 4) unified backward uses Hopper TMA reduce-add (1-ULP bf16 atomic nondeterminism across runs).
        assert _rel_rms(m.grad, eager_dm) <= 6e-3
        assert _rel_rms(z.grad, eager_dz) <= 6e-3
