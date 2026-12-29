# Version history: `foldjet_engine.modules.pair_geometry`

Each entry: `- **N** (date): text`.

## PairGeometry

### version

- **1** (2026-12-23): first version (Genie 3's pair-input geometry: the masked Frenet frames of the noisy Calpha trace, their unit quaternions, the pair quaternion and the distance bins, in two kernels; inference only).

### cuda:h100_sm90

- **1** (2026-12-23): first version; fp32 in the order of the statements it replaces (`tests/gpu/test_pair_geometry.py`: bins identical, frames / quaternions within 2e-5).
