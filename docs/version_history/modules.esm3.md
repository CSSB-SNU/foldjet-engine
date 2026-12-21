# Version history: `foldjet_engine.modules.esm3`

Each entry: `- **N** (date): text`.

## RotaryQK / SwiGLUGate

### version

- **1** (2026-12-21): the two elementwise parts of the ESM3 trunk block as engine modules: the rotary embedding of query and key (one launch for both) and
  the SwiGLU gate; `cuda` = `kernels/esm3_trunk` (sm80 / sm90 / sm100), bit-identical to the torch reference.
