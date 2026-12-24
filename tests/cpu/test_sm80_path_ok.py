"""``kernels._device.sm80_path_ok``: the A100 (8.0) is always served, an sm86 card only within its opt-in shared memory, any other card never."""

from __future__ import annotations

import pytest

from foldjet_engine.kernels import _device

SM86_OPTIN = 101376  # RTX A5000 / A6000: 99 KiB


@pytest.mark.parametrize(
    ("cap", "need", "expected"),
    [
        ((8, 0), 0, True),
        ((8, 0), 160 * 1024, True),
        ((8, 6), 0, True),
        ((8, 6), SM86_OPTIN, True),
        ((8, 6), SM86_OPTIN + 1, False),
        ((8, 6), 163 * 1024, False),
        ((9, 0), 0, False),
        ((12, 0), 0, False),
        ((10, 0), 0, False),
    ],
)
def test_sm80_path_ok(monkeypatch, cap, need, expected):
    monkeypatch.setattr(_device, "capability", lambda device=None: cap)
    monkeypatch.setattr(_device, "smem_optin", lambda device=None: SM86_OPTIN)
    assert _device.sm80_path_ok(0, need) is expected
