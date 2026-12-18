"""The RTX A5000 / A6000 (capability 8.6, 99 KB of shared memory per block) take the token DiT's sm_80 path as the RTX 5090 does:
the gates admit (8, 6), the atom DiT variants (whose kernels have no sm_86 build) keep refusing it, and ``per_arch`` picks the ``sm86`` build."""

from __future__ import annotations

import types

import pytest
import torch

from foldjet_engine.kernels import _sm120, _sm120_builds
from foldjet_engine.modules import dit_variant_cuda, token_dit


def _tensor(cap, monkeypatch, module):
    """A stand-in CUDA tensor whose device reports ``cap``."""
    monkeypatch.setattr(module, "_devcap", lambda device=None: cap)
    return types.SimpleNamespace(is_cuda=True, device=torch.device("cuda", 0))


@pytest.mark.parametrize(("cap", "served"), [((8, 0), True), ((8, 6), True), ((12, 0), True), ((9, 0), False), ((10, 0), False)])
def test_token_dit_a100_gate(monkeypatch, cap, served):
    assert token_dit._a100(_tensor(cap, monkeypatch, token_dit)) is served


def test_token_dit_card_name(monkeypatch):
    assert "A5000" in token_dit._card(_tensor((8, 6), monkeypatch, token_dit))
    assert token_dit._card(_tensor((8, 0), monkeypatch, token_dit)) == "A100"


@pytest.mark.parametrize(
    ("cap", "token", "atom"), [((8, 0), True, True), ((8, 6), True, False), ((12, 0), True, True), ((10, 0), False, True)]
)
def test_variant_gates(monkeypatch, cap, token, atom):
    single = _tensor(cap, monkeypatch, dit_variant_cuda)
    assert dit_variant_cuda._a100(single) is token
    assert dit_variant_cuda._atom_sm80(single) is atom


@pytest.mark.parametrize(("cap", "small"), [((8, 0), False), ((8, 6), True), ((12, 0), True), ((9, 0), False)])
def test_small_smem_cards(monkeypatch, cap, small):
    monkeypatch.setattr(_sm120_builds, "_cc", lambda index: cap)
    monkeypatch.setattr(_sm120_builds, "_index", lambda device: 0)
    assert _sm120_builds.is_small_smem(None) is small
    assert _sm120_builds.is_sm86(None) is (cap == (8, 6))


@pytest.mark.parametrize(("cap", "which"), [((8, 0), "sm80"), ((8, 6), "sm86"), ((12, 0), "sm120")])
def test_per_arch_picks_the_card_build(monkeypatch, cap, which):
    monkeypatch.setattr(_sm120_builds, "_cc", lambda index: cap)
    monkeypatch.setattr(_sm120_builds, "_index", lambda device: 0)
    ext, _, _ = _sm120_builds.per_arch(lambda suffix, gencode: (suffix, gencode))
    suffix, gencode = ext()
    assert suffix == which
    assert gencode.endswith({"sm80": "sm_80", "sm86": "sm_86", "sm120": "sm_120a"}[which])
    assert ext.sm86() == ("sm86", _sm120_builds.SM86)


def test_sm86_build_target(monkeypatch):
    monkeypatch.setenv(_sm120.ENV, "sm86")
    assert _sm120.building_sm86() and _sm120.building_small_smem() and not _sm120.building_sm120()
    assert _sm120._target() == "86"
    flags = _sm120._retarget(["-gencode=arch=compute_80,code=sm_80", "-O3"], "86")
    assert "-gencode=arch=compute_86,code=sm_86" in flags
    assert "-DMWE_SM86" in flags and "-DMWE_SM120" in flags
