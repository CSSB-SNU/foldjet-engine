# Version history: `foldjet_engine.modules.stream`

Moved out of the source comments of `src/foldjet_engine/modules/stream.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`.

## StreamAddCast

### version

- **1** (2026-12-14): first version (AlphaFold 2's design step: the fp32 residual stream's add fused with the pair transition's row mask
  and the next operation's bf16 cast).

### cuda:h100_sm90

- **1** (2026-12-14): first version; outputs bit-identical to the unfused `chain + keep * update.float()` and its cast.
