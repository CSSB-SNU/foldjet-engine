"""Import first: ``check()`` asserts the engine under test is this checkout's ``src`` (the job scripts set PYTHONPATH to it).
``foldjet_engine`` is a namespace package and the env's editable install puts another checkout's ``src`` on sys.path: drop it."""

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[3] / "src")
sys.path[:] = [p for p in sys.path if p.rstrip("/") == SRC or not p.rstrip("/").endswith(("miniworld-engine/src", "foldjet-engine/src"))]


def check():
    import foldjet_engine

    paths = list(foldjet_engine.__path__)
    assert paths[0].startswith(SRC), f"engine not from {SRC}: {paths}"
    return paths
