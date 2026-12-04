# kernels/integrations/triattn_h100_sm90.py

Dates moved out of the code comments.

## module

- (2026-10-19): ``_bytes_per_token`` checked against the measured peaks of one launch, H100 80GB: fused +0 / +5 %, generic +0 / +25 %.
- (2026-10-30): FoldBench's 2432-token targets ran out of memory with 34 GiB in use and 44 GiB reserved but fragmented
  (``INFERENCE_WORKSET_FRACTION``).
