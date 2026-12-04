# kernels/integrations/triattn_b200.py

Dates and run labels moved out of the code comments.

## module

- (part 12): the head-dim-32 core's HB build also at L128 when the L128 kernel does not serve the width (d_pair 256 / 384).
- (part 14): the head-dim-64 core's HB build, every length.
- (2026-10-20): ``_bytes_per_token`` against the measured peaks of one launch, B200 (seven widths x both nodes x padded / whole-tile L
  x B 1-4: -1.0 / +2.3 %).
