"""docs/module_reference.md is generated from the code: it must match the current classes and docstrings."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_module_reference_is_up_to_date():
    spec = importlib.util.spec_from_file_location("module_reference", ROOT / "tools" / "module_reference.py")
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.main(["--check"]) == 0, "run: python tools/module_reference.py"
