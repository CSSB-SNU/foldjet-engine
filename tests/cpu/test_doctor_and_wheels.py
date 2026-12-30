"""CPU tests for the public wheels API, doctor CLI, module discovery, and namespace-package invariant."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from foldjet_engine import doctor, modules, wheels


def test_namespace_package_has_no_top_level_init():
    """foldjet_engine must stay a namespace package so prebuilt kernel wheel extras never collide."""
    pkg_dir = Path(wheels.__file__).resolve().parent
    assert not (pkg_dir / "__init__.py").exists()


def test_wheels_public_api():
    assert wheels.VERSION
    assert set(wheels.BUNDLES) == {"sm80", "sm90", "sm100", "sm120"}
    assert wheels.bundle_for_arch("sm90a") == wheels.BUNDLES["sm90"]
    assert wheels.bundle_for_arch("SM80") == wheels.BUNDLES["sm80"]
    assert wheels.bundle_for_arch("sm75") is None
    assert wheels.bundle_for_capability(9, 0) == wheels.BUNDLES["sm90"]
    assert wheels.bundle_for_capability(12, 0) == wheels.BUNDLES["sm120"]
    assert wheels.bundle_for_capability(7, 5) is None
    st = wheels.status()
    assert st["version"] == wheels.VERSION
    assert set(st["bundles"]) == {"sm80", "sm90", "sm100", "sm120"}


def test_modules_discovery_and_typo_hint():
    table = modules.describe_modules()
    assert "TriangleMultiplication" in table
    assert "pytorch" in table["TriangleMultiplication"]
    assert "TriangleMultiplication" in modules.list_modules()
    assert "TriangleMultiplication" in modules.list_modules("cuda")
    assert modules.get_module("TriangleMultiplication") is modules.TriangleMultiplication
    with pytest.raises(KeyError, match=r"Did you mean:.*TriangleMultiplication"):
        modules.get_module("TriangleMultiplicaton")
    with pytest.raises(ValueError, match="Unknown backend"):
        modules.list_modules("not-a-backend")


def test_doctor_report_and_cli(capsys):
    report = doctor.collect_report()
    assert "foldjet_engine_version" in report
    assert "backends" in report and report["backends"]["pytorch"] is True
    text = doctor.format_report(report)
    assert "foldjet-engine" in text
    assert "Backends ready" in text

    assert doctor.main(["doctor", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["wheels"]["version"] == wheels.VERSION

    assert doctor.main(["wheels", "--json"]) == 0
    w_parsed = json.loads(capsys.readouterr().out)
    assert "sm90" in w_parsed["bundles"]

    assert doctor.main(["modules", "--backend", "cuda", "--json"]) == 0
    m_parsed = json.loads(capsys.readouterr().out)
    assert "TriangleMultiplication" in m_parsed

    assert doctor.main(["modules", "--backend", "bogus"]) == 2
    assert "Unknown backend" in capsys.readouterr().err

    assert doctor.main(["headers", "--json"]) == 0
    h_parsed = json.loads(capsys.readouterr().out)
    assert "cutlass" in h_parsed

    with pytest.raises(SystemExit) as exc_ver:
        doctor.main(["--version"])
    assert exc_ver.value.code == 0
    assert "foldjet-engine" in capsys.readouterr().out
