"""``foldjet_engine._switches``: the development switches live in one process-local table, not in the environment."""

from __future__ import annotations

import os

import pytest

from foldjet_engine import _switches as sw


@pytest.fixture(autouse=True)
def _clean():
    sw.reset()
    yield
    sw.reset()


def test_defaults_are_the_call_site_defaults():
    assert sw.ENV.get("FJE_UP64", "1") == "1"
    assert "FJE_UP64" not in sw.ENV
    assert sw.snapshot() == {}


def test_override_restores_and_stringifies():
    with sw.override(FJE_UP64=False, FOLDJET_ENGINE_TOKEN_NATIVE64_ATTN_MAXL=128):
        assert sw.ENV.get("FJE_UP64", "1") == "0"
        assert sw.ENV["FOLDJET_ENGINE_TOKEN_NATIVE64_ATTN_MAXL"] == "128"
        with sw.override(FJE_UP64=None):
            assert "FJE_UP64" not in sw.ENV
        assert sw.ENV["FJE_UP64"] == "0"
    assert sw.snapshot() == {}


def test_removed_switch_has_no_environment_path(monkeypatch):
    monkeypatch.setenv("FJE_UP64", "0")
    assert os.environ["FJE_UP64"] == "0"
    assert sw.ENV.get("FJE_UP64", "1") == "1"


def test_user_interface_names_stay_readable_from_the_environment(monkeypatch):
    monkeypatch.setenv("FOLDJET_ENGINE_FP8", "safe")
    assert sw.ENV.get("FOLDJET_ENGINE_FP8", "") == "safe"
    with sw.override(FOLDJET_ENGINE_FP8="off"):
        assert sw.ENV.get("FOLDJET_ENGINE_FP8", "") == "off"
    assert sw.ENV.get("FOLDJET_ENGINE_FP8", "") == "safe"


def test_unknown_names_raise():
    with pytest.raises(KeyError):
        sw.set("FJE_NOT_A_SWITCH", 1)
    with pytest.raises(KeyError):
        with sw.override(FJE_NOT_A_SWITCH=1):
            pass
    with pytest.raises(ValueError):
        sw.parse_pairs(["FJE_NOT_A_SWITCH=1"])


def test_dynamic_families_are_registered_by_prefix():
    sw.set("FOLDJET_ENGINE_PAIR32_CFG_qkvg", "64,2,2,1")
    assert sw.ENV["FOLDJET_ENGINE_PAIR32_CFG_qkvg"] == "64,2,2,1"


def test_argv_pairs():
    rest = sw.apply_argv(["x.py", "--switch", "FJE_UP64=0", "48:384", "--switch=FJ_TM_ROWPAD64=1"])
    assert rest == ["x.py", "48:384"]
    assert sw.snapshot() == {"FJE_UP64": "0", "FJ_TM_ROWPAD64": "1"}


def test_the_read_sites_see_an_override_at_call_time():
    from foldjet_engine.kernels.triangle_attention.cuda import h100_t64

    assert h100_t64._skipdefs() == ()
    with sw.override(FJE_T64_NOSKIP=1):
        assert h100_t64._skipdefs() == ("T64_SKIPK=0", "T64_SKIPQ=0")
        assert h100_t64.odd64(256) is False
    with sw.override(FJE_T64_ALL=1):
        assert h100_t64.odd64(256) is True
    assert h100_t64.odd64(256) is False
