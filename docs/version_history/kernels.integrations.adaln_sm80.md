# kernels/integrations/adaln_sm80.py

## _tf32
- (2026-11-06): the fp32 path's GEMMs follow the caller's precision (the 2026-11-06 rule: fp32 with TF32 off is IEEE). It used to set
  allow_tf32 for the cuBLAS calls, which ran 's1688' TF32 GEMMs under a caller that had TF32 off; now a no-op.
