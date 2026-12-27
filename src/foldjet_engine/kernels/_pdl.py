"""Programmatic Dependent Launch (PDL) for the H100 extensions: the switch and the include path of ``_pdl.cuh``.

``_pdl.cuh`` holds the device calls (``fjepdl::wait`` = ``griddepcontrol.wait``, ``fjepdl::trigger`` =
``griddepcontrol.launch_dependents``) and the host wrapper ``fjepdl::launch`` (``cudaLaunchKernelEx`` with
``cudaLaunchAttributeProgrammaticStreamSerialization``). A kernel launched with the attribute may start while its predecessor
drains; whatever it runs before ``fjepdl::wait`` (weight stages, bias tiles, table rows) overlaps the predecessor's tail. After a
kernel that is not PDL-aware (cuBLAS, a torch op) the launch behaves like an ordinary one. Scheduling only: the same values.

The switch (below, ``enabled``): off makes every launch ordinary (the kernels' pre-wait loads still run, after nothing: same bits).
Concept: colabfold-cuda dev/opus/TECHNIQUES.md sec. 2.2 (Beerware, Sergey Ovchinnikov; ``docs/credits-colabfold-cuda.md``).
"""

from __future__ import annotations

import os
from pathlib import Path

#: ``-I`` for an extension that includes ``_pdl.cuh``
INCLUDE = str(Path(__file__).parent)


def enabled() -> bool:
    """PDL launches on (the H100 PDL switch is not "0"): read once by the modules that route the launches."""
    return os.environ.get("FOLDJET_ENGINE_H100_PDL", "1") != "0"
