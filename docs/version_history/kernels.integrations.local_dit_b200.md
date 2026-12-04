# kernels/integrations/local_dit_b200.py

## module
- (2026-11-17, B200 round 3): the variant blocks (Boltz-2 / RoseTTAFold3 / Chai-1) on the same tcgen05 kernels (`variant_options`).

## _block_fwd / _block_bwd
- (2026-11-17): `var`, the variant block (one AdaLN for q and k / v) added to the forward and backward.

## _fused_wgrads
- (2026-11-17): the merge of 2026-11-17 dropped the variant path's `release` flag, which solved the same copy (the returned views
  below now serve autograd's AccumulateGrad on both the local and the variant blocks).
