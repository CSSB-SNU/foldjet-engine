# Version history: `foldjet_engine.modules.reduced_pair_attention`

Each entry: `- **N** (date): text`.

## ReducedPairAttention

### version

- **1** (2026-12-23): first version (Genie 3's latent block: the reduced IPA's pair-bias attention and pair read-out in one pass over the fp32 pair stream; inference only).

### cuda:h100_sm90

- **1** (2026-12-23): first version; fp32 throughout, sums in a different order from the reference (accuracy against float64 in `tests/gpu/test_reduced_pair_attention.py`).

### changes without a version bump (outputs bit-identical to cuda:h100_sm90 v1)

- (2026-12-24, n2rpa): the shared-memory footprint of a CTA drops (the pair-bias sums, the logits and the attention weights share ONE `[R][H][N]` array in place; no per-key transposed copy, no `[R][N][16]` padding), the key / value / z loops keep several loads in flight, and the CTA row count (1 / 2 / 4) is chosen by waves x per-CTA cost (1 : 1.54 : 2.87). Verified bit-identical to the previous build for N in {17, 80, 272, 400, 528} and rows 0 / 1 / 2 / 4. S=1 N=528 278 -> 155 us (fp32 pytorch 247), S=16 N=512 4247 -> 2193 us (pytorch 3280); N <= 208 a further 15-30 % faster. `backend_versions` not bumped: judged outputs unchanged.
