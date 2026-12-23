# Version history: `foldjet_engine.modules.backbone_update`

Each entry: `- **N** (date): text`.

## BackboneFrameUpdate

### version

- **1** (2026-12-23): first version (Genie 3's structure layer: the 6-column `bb_update` Linear, the unit quaternion and the frame composition in one kernel; inference only).

### cuda:h100_sm90

- **1** (2026-12-23): first version; fp32 throughout, the six dot products in a different summation order from the reference's GEMM (accuracy against float64 in `tests/gpu/test_backbone_update.py`).
