#!/bin/bash
# The repository gate: lint, types and the CPU tests; the GPU tests separately (they need an H100).
#
#   tools/check.sh            ruff check + ruff format (report only) + pyright + CPU tests       (any machine, no GPU)
#   tools/check.sh gpu        GPU tests: tests/gpu (accuracy smoke of the engine backends, determinism; an H100, < 2 min warm)
#   tools/check.sh all        both
#
# Run it where Python may run: on a Slurm cluster that is inside a job, never on the login node, e.g.
#   sbatch --gres=none --time=00:10:00 --wrap "tools/check.sh"
#   sbatch --gres=gpu:h100:1 --time=00:10:00 --wrap "tools/check.sh gpu"
# Environment: the repo's Python (pixi `default` env: its bin/ on PATH) with the `dev` extra (ruff, pyright, pytest, matplotlib).
#   PYRIGHT   the pyright command (default `pyright`; e.g. "node /path/to/pyright/index.js" where the PyPI wrapper cannot download node)
#   FORMAT_STRICT=1   fail on `ruff format --check` differences (default: report the count only -- reformatting the kernel bodies
#                     would rewrite the @triton.jit sources that key the Triton cache and the content-keyed prebuilt kernels)
#   PYRIGHT_STRICT=1  fail on pyright errors (default: report the count only -- see the step for what is in it)
# What this gate guarantees today: ruff check is clean over src, tools and tests, including a second pass that reaches inside
# the blanket-ignored kernel bodies for the defect rules, and the CPU tests pass. Formatting and types are reported, not gated.
set -u
cd "$(dirname "$0")/.." || exit 2
what=${1:-cpu}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
rc=0
step() { echo; echo "=== $*"; }

if [ "$what" = cpu ] || [ "$what" = all ]; then
  step "docs/env_switches.md up to date"
  tools/env_switches.sh --check || rc=1
  step "ruff check"
  ruff check src tools tests || rc=1
  # The kernel bodies under kernels/**/{triton,cuda}/ carry `per-file-ignores = ["ALL"]` (their style debt is
  # vendored-in and their @triton.jit text keys the Triton cache), which would hide real defects too. This pass
  # ignores the configuration (`--isolated`) so the bug rules still reach them. F401 / F841 are the style debt
  # the blanket ignore is for; F821 / F722 only fire on jaxtyping shape strings ("nd d"), which are not names.
  step "ruff check: the bug rules inside the blanket-ignored kernel bodies"
  ruff check --isolated --select F --ignore F401,F841,F821,F722 src/foldjet_engine || rc=1
  step "ruff format --check (report)"
  ruff format --check src tools tests > /dev/null 2>&1; frc=$?
  ruff format --check src tools tests 2>&1 | tail -1
  if [ "${FORMAT_STRICT:-0}" = 1 ] && [ "$frc" != 0 ]; then rc=1; fi
  # Reported, not gated: [tool.pyright] (src/ and tests/, standard mode; the vendored triton/ and cuda/ kernel
  # bodies are excluded there) has ~914 errors -- 490 in tests/gpu, 397 in src, mostly argument and attribute
  # types around torch and the upstream modules. The number is printed so it can be driven down; set
  # PYRIGHT_STRICT=1 to fail on it.
  step "pyright: src + tests (report)"
  ${PYRIGHT:-pyright} --pythonpath "$(command -v python)" | tail -1; prc=${PIPESTATUS[0]}
  if [ "${PYRIGHT_STRICT:-0}" = 1 ] && [ "$prc" != 0 ]; then rc=1; fi
  step "pytest: CPU tests"
  CUDA_VISIBLE_DEVICES= python -m pytest tests/cpu -m "not gpu" -q || rc=1
fi
if [ "$what" = gpu ] || [ "$what" = all ]; then
  step "pytest: GPU tests"
  python -m pytest tests/gpu -m gpu -q || rc=1
fi
echo; [ $rc = 0 ] && echo "=== check: OK" || echo "=== check: FAILED"
exit $rc
