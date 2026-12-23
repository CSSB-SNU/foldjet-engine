# Version history: `foldjet_engine.modules.reduced_pair_attention`

Each entry: `- **N** (date): text`.

## ReducedPairAttention

### version

- **1** (2026-12-23): first version (Genie 3's latent block: the reduced IPA's pair-bias attention and pair read-out in one pass over the fp32 pair stream; inference only).

### cuda:h100_sm90

- **1** (2026-12-23): first version; fp32 throughout, sums in a different order from the reference (accuracy against float64 in `tests/gpu/test_reduced_pair_attention.py`).
