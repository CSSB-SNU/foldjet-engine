"""A run that never compiles must never import a compiler: no ``torch._dynamo`` from import to kernel launch.

Dynamo costs 0.40 s to import, and ``torch.onnx`` another 0.07 s behind it (Dynamo's polyfill loader pulls it in). Three
places in the engine used to pay that in every process, inference included -- ``device_constant`` at decoration time,
``_launch_config.choose``'s ``@torch.compiler.disable`` at import time, and torch's own ``_disable_dynamo`` around a
``custom_op`` launcher at first call. All three now reach for Dynamo only under a trace, where it is already loaded.

Two of the three replace something torch owns with an equivalent, so the tests here pin the names: a release that renames
``_dynamo_marked_constant`` or ``CustomOpDef._backend_fns`` fails a test rather than silently un-marking every constant,
or silently putting the import back. The subprocess tests are the property all of it was made for.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import torch

import foldjet_engine.kernels
from foldjet_engine.kernels._compile import _BACKEND_FNS, _DEFAULT_DEVICE, _MARKED_CONSTANT, device_constant, opaque


def test_it_marks_what_torch_marks():
    """Against ``torch._dynamo.assume_constant_result`` itself, on the installed torch."""
    from torch._dynamo import assume_constant_result

    def ours() -> int:
        return 7

    def theirs() -> int:
        return 7

    assert device_constant(ours) is ours  # the same object, as torch's returns the same object
    assert assume_constant_result(theirs) is theirs
    assert dict(vars(ours)) == dict(vars(theirs)) == {_MARKED_CONSTANT: True}


def test_the_decorated_lookups_carry_the_marker():
    """The places that use it: the SM count, the sm120 test, the shape key's axis tag."""
    from foldjet_engine.kernels._device import num_sms
    from foldjet_engine.kernels._shape_key import _axis_name_tag
    from foldjet_engine.kernels._sm120 import is_sm120_index

    for fn in (num_sms, is_sm120_index, _axis_name_tag):
        assert getattr(fn, _MARKED_CONSTANT, False) is True, fn


def test_importing_the_modules_package_does_not_import_dynamo():
    """The reason for all of the above, asserted on a fresh interpreter.

    ``torch.export`` is imported by ``import torch`` itself and is not ours to avoid; ``torch._dynamo``,
    ``torch._inductor`` and ``torch.onnx`` were, and must stay out until something actually compiles.
    """
    code = (
        "import sys, foldjet_engine.modules;"
        "print(sorted(n for n in ('torch._dynamo', 'torch._inductor', 'torch.onnx') if n in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=600)
    assert out.stdout.strip() == "[]", out.stdout


def test_the_launch_config_does_not_import_dynamo_either():
    """``_launch_config`` is imported by every Triton kernel, so its ``choose`` must not carry a Dynamo decorator.

    Importing it and calling ``choose`` outside a trace must leave Dynamo out; the compiling branch is the only one that
    reaches for it, and there Dynamo is already loaded.
    """
    code = (
        "import sys, foldjet_engine.kernels._launch_config as lc;"
        "lc.choose('layernorm', 'nope_op', {'M': 128}, 'float32', [{'BLOCK': 64}]);"
        "print(sorted(n for n in ('torch._dynamo', 'torch._inductor', 'torch.onnx') if n in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("[]"), out.stdout


def test_the_launch_configs_compiling_branch_answers_the_same(monkeypatch):
    """The branch no eager run reaches: the one that does import Dynamo must give the lookup's own answer.

    Worth its own test because the two branches are written out separately -- an earlier draft imported Dynamo as
    ``torch._dynamo`` here, which made ``torch`` a local name for the whole function and broke the EAGER branch on its
    first line. Pinning both answers to the same value keeps the pair honest.
    """
    from foldjet_engine.kernels import _launch_config as lc

    args = ("layernorm", "no_such_op", {"M": 128}, "float32", [{"BLOCK": 64}])
    eager = lc.choose(*args)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert lc.choose(*args) == eager


def _an_op(name: str):
    """A tiny ``opaque`` op, registered under ``name``, that doubles its input on any device."""

    def double(x: torch.Tensor) -> torch.Tensor:
        return x + x

    return opaque(fake=torch.empty_like, name=name)(double)


def test_the_launcher_is_called_without_torchs_dynamo_wrapper():
    """``_launch_without_dynamo`` replaced the entry torch filed, and the replacement still reaches the launcher."""
    op = _an_op("test_op_without_the_wrapper")
    launchers = getattr(op, _BACKEND_FNS)
    assert _DEFAULT_DEVICE in launchers, sorted(map(str, launchers))
    assert launchers[_DEFAULT_DEVICE].__name__ == "double"  # functools.wraps, so the launcher is still named in errors
    x = torch.arange(4, dtype=torch.float32)
    assert torch.equal(op(x), x + x)


def test_a_launch_does_not_import_dynamo():
    """The property, on a fresh interpreter: register an op, call it, and Dynamo must still be absent.

    A CPU op stands in for a Triton kernel here; the launch path through the dispatcher is the same one, and it is the
    dispatcher -- not the kernel -- that used to import Dynamo.
    """
    code = textwrap.dedent(
        """
        import sys

        import torch

        from foldjet_engine.kernels._compile import opaque


        def double(x: torch.Tensor) -> torch.Tensor:
            return x + x


        op = opaque(fake=torch.empty_like, name="test_op_launch_in_a_subprocess")(double)
        assert torch.equal(op(torch.ones(3)), torch.full((3,), 2.0))
        print(sorted(n for n in ("torch._dynamo", "torch._inductor", "torch.onnx") if n in sys.modules))
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("[]"), out.stdout


def test_no_module_marks_a_constant_through_torch_itself():
    """``torch.compiler.assume_constant_result`` imports Dynamo at decoration time (0.47 s on a CUDA-path command).

    Every per-card lookup in the engine is marked with :func:`device_constant`; the only place torch's own decorator may
    be named is ``_compile.py``, in the prose that says why it is not used. A source scan, so that a new kernel that
    copies the old spelling fails here and not in a command's start-up time.
    """
    import re
    from pathlib import Path

    import foldjet_engine

    root = Path(next(iter(foldjet_engine.__path__)))
    pattern = re.compile(r"^[^#\n]*assume_constant_result", re.MULTILINE)
    offenders = [
        str(path.relative_to(root)) for path in root.rglob("*.py") if path.name != "_compile.py" and pattern.search(path.read_text())
    ]
    assert offenders == []


def test_no_kernel_reaches_for_torchs_own_marker():
    """No kernel module calls ``torch.compiler.assume_constant_result``; they all use :func:`device_constant`.

    The two do the same thing, but torch's reaches for it through ``torch.compiler``, whose ``assume_constant_result``
    imports Dynamo in its body -- at DECORATION time, so at import of whichever kernel module holds the call. That is
    the cost the MPNN path was freed of; a card whose kernels live in ``cuda/sm80.py`` would otherwise pay it still.
    A grep rather than an import check because the modules concerned build CUDA extensions when they load.
    """
    kernels = Path(next(iter(foldjet_engine.kernels.__path__)))  # a namespace package: no __init__.py, so no __file__
    callers = sorted(
        path.relative_to(kernels).as_posix()
        for path in kernels.rglob("*.py")
        if path.name != "_compile.py" and "assume_constant_result" in path.read_text()
    )
    assert callers == [], callers
