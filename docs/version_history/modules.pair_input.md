# Version history: `foldjet_engine.modules.pair_input`

Each entry: `- **N** (date): text`.

## TemplatePairInput

### version

- **1** (2026-12-23): first version (Genie 3's denoiser: the template-conditioned pair input, its broadcast sum and the zero pad of the global tokens / TriMul tail in one pass).

### cuda:h100_sm90

- **1** (2026-12-23): first version; matches the reference statements to fp32 rounding (the quaternion Linear's four products are added in order).
