# Version history: `foldjet_engine.modules.mpnn.module`

Moved out of the source comments of `src/foldjet_engine/modules/mpnn/module.py` (otherwise as written).
Each entry: `- **N** (date): text`.

## ProteinMPNN

### triton

- **2** (2026-12-07): the residual transitions (with the residue mask), the edge input projection (with the structural mask) and the output projection
  (with its log-softmax) run Triton kernels (`kernels/mpnn_transition`, `mpnn_edge_input`, `mpnn_output`); version 1 ran them as PyTorch statements.

### cuda:5090_sm120

- **1** (2026-11-12): the sm_80 sources built for sm_120a (RTX 5090).

### cuda:b200_sm100

- **1** (2026-11-16): the sm_80 sources built for sm_100a (B200, kernels/_sm120.py sm80_load_extension).
