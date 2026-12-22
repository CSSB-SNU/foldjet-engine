"""The sm_86 text variants of shared .cu sources (kept so the A100 / RTX 5090 artifact keys, which hash the source text, stay as they were)
differ from their shared source in exactly the sm_86 guards."""

from __future__ import annotations

import difflib
from pathlib import Path

from foldjet_engine.kernels.trimul_inproj.cuda import sm80

_DIR = Path(sm80.__file__).parent / "sm80"


def _changed(shared: str, variant: str) -> list[str]:
    a = (_DIR / shared).read_text().splitlines()
    b = (_DIR / variant).read_text().splitlines()
    out = []
    for line in difflib.unified_diff(a, b, lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        out.append(line)
    return out


def test_wide_ops_sm86_differs_only_in_k1w8_guards():
    assert sm80.SM86_SOURCES == {"wide_ops.cu": "wide_ops_sm86.cu"}
    lines = _changed("wide_ops.cu", "wide_ops_sm86.cu")
    removed = [x for x in lines if x.startswith("-")]
    added = [x for x in lines if x.startswith("+")]
    # two replaced guards + the two header comment lines
    assert len(removed) == 2 and all(x.startswith("-#ifdef MWE_SM120") for x in removed)
    guards = [x for x in added if "#if defined(MWE_SM120) && !defined(MWE_SM86)" in x]
    comments = [x for x in added if x.startswith("+// wide_ops_sm86.cu") or x.startswith("+// byte-identical")]
    assert len(guards) == 2 and len(comments) == 2 and len(added) == 4
