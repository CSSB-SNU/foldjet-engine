# kernels/bias_only_attention/triton/pair_bias.py

## module

- (2026-10-29): `_bwd_warps`: 8 warps from 256 channels measured on H100 (R = 4 x 512^2, 16 outputs).
- (2026-11-19): the logits are exact fp32 (user rule 2026-11-19; a bf16 xh / W lost peptide bonds).
