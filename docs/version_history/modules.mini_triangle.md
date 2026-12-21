# Version history: `foldjet_engine.modules.mini_triangle`

Each entry: `- **N** (date): text`.

## MiniTriangularUpdate

### version

- **1**: the module (BoltzGen's mini triangular update).

### backend_versions

- **cuda:h100_sm90 2** (2026-12-22): the gates and the layout changes around the two batched matmuls are one launch each, forward and backward
  (`kernels/design_glue`: `mtu_in` = `y1 * sigmoid(y2) * mask` written straight into the plane-major matrices the bmm reads, `mtu_cat` = the two
  contractions into the channel-last pair, `gate_mul` = the output gate), replacing about 25 torch kernels per call (sigmoid, mul, mask mul, split + four
  permute-copies, cat + permute-copy, sigmoid, mul) and their autograd twins. fp32 arithmetic inside, one bf16 rounding per launch (the torch statements
  round after each op), so output and gradients are at least as close to an fp64 evaluation (`tests/gpu/test_design_glue.py`). A `[B, N, N]` pair mask is
  read as it is. BoltzGen training, small config, accumulate 16, 30 steps, whole micro-batch as one CUDA graph, H100: 149.9 -> 138.4 ms/mb (median of 5
  alternating runs each, 1.083x), steady util 99.7 %. `FOLDJET_DESIGN_GLUE_OFF=mtu` takes the torch statements.
