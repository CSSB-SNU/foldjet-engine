# Version history: `foldjet_engine.modules.boltz_step_rows`

Each entry: `- **N** (date): text`.

## AtomEncoderIn / AtomTokenPool / AtomGatherAdd / AtomPositionHead

### version

- **1**: current value (no dated entry recorded).

### cuda:h100_sm90

- **1** (2026-12-15): the four row kernels of a Boltz-2 / BoltzGen denoiser step's atom <-> token glue (`kernels/boltz_step_rows/cuda/rows.cu`),
  moved out of a benchmark harness: bf16 activations, fp32 sums, one launch each (replacing the fp32 `index_add_` token mean, the `[:, tok]`
  gather, the fp32 LayerNorm + 3-wide head and the `r_to_q_trans` add of the release's torch glue).
