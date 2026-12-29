"""ptxas registers / spills of the pwa forward kernels (compile only): python ptxas.py FILE.cu ..."""
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import torch.utils.cpp_extension as ce

import foldjet_engine.kernels.integrations as I
from foldjet_engine.kernels._nvcc import nvcc_path

csrc = Path(I.__file__).with_name("csrc")
for f in sys.argv[1:]:
    cmd = [nvcc_path(), "-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xptxas=-v", "-c", "-o", "/dev/null", f"-I{csrc}", "-std=c++17",
           *[f"-I{p}" for p in ce.include_paths()], f"-I{sysconfig.get_paths()['include']}", "-DTORCH_EXTENSION_NAME=x", *os.environ.get("PTXAS_DEFS", "").split(),
           "-ccbin", os.environ.get("FOLDJET_ENGINE_HOST_CXX", "g++"), str(csrc / f)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f, os.environ.get("PTXAS_DEFS", ""), "rc", r.returncode)
    for line in (r.stderr + r.stdout).splitlines():
        if "registers" in line or "pill" in line or "serializ" in line.lower() or "error" in line.lower() or "Compiling entry" in line:
            print("  ", line.strip()[:700])
