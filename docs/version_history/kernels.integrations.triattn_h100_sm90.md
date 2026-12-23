# kernels/integrations/triattn_h100_sm90.py

Dates moved out of the code comments.

## module

- (2026-10-19): ``_bytes_per_token`` checked against the measured peaks of one launch, H100 80GB: fused +0 / +5 %, generic +0 / +25 %.
- (2026-10-30): FoldBench's 2432-token targets ran out of memory with 34 GiB in use and 44 GiB reserved but fragmented
  (``INFERENCE_WORKSET_FRACTION``).

- (2026-12-23, o8cycle): the fused op's forward also returns the two bf16 weight packs at multiples of 128 (`h100_sm90.SHARE_PACK`), the backward reads them; fake shapes follow.
- (2026-12-23, f3tri): `_tail_route` / `af2_route` follow `FJE_TRIATTN_AF2_FUSED_128` and `FJE_TRIATTN_FINE` (both default off); the fake lse dim is ceil64(L) on the tail route.
