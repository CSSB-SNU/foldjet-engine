"""``device_constant`` marks a function constant for Dynamo without importing ``torch._dynamo`` (sympy, networkx, inductor: ~0.9 s)."""

from __future__ import annotations

import subprocess
import sys


def test_marker_is_the_one_dynamo_sets() -> None:
    import torch._dynamo as dynamo

    from foldjet_engine.kernels._compile import device_constant

    def lazy(x):
        return x

    def real(x):
        return x

    device_constant(lazy)
    dynamo.assume_constant_result(real)
    assert lazy._dynamo_marked_constant is real._dynamo_marked_constant is True


def test_importing_the_engine_does_not_import_dynamo() -> None:
    code = "import sys, foldjet_engine.kernels._device; print('torch._dynamo' in sys.modules, 'sympy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["False", "False"]
