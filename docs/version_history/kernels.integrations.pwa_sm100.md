# kernels/integrations/pwa_sm100.py

History and measurements moved out of the code comments (verbatim apart from de-duplication).

## module

- (2026-11-16): ``_dw``: with the bf16 w and a bf16 dw, the pair-side gradients dz, dgamma_z, dWb were 1.0-1.5x the module's error at
  L 128-768: YELLOW (docs/b200/msa.md).
- (2026-11-17): ``_PAIR_SIDE``: B200, graph timing, side / serial: 0.96-0.98 at L 128-768.
- (2026-11-17): ``_PAIR_SIDE_TRAIN``: B200, train step graph, side / serial: L128 D384 167.0 -> 162.0 us, L384 323.8 -> 319.6. The wide
  build loses with it (128 / 8 x 8 / 256 L128 158.8 -> 166.0 us; 64 / 8 x 8 0.99-1.004).
- (2026-11-17): ``_PAIR_CTAS``: measured (five widths, split / whole GPU each): N 128 0.94-0.97, N 256 0.94-0.98, N 384 0.94-0.98 (0.96
  with 32 at 128 / 8 / 256), N 512 0.93-1.01; N 768 from 0.93 to 1.08 with the width, so not split.
- (2026-11-17): ``_DUAL``: B200, graph, L2 flushed, 64 / 8 x 32 / 128: L128 depth 384 44.9 -> 40.8 us, depth 1024 73.7 -> 71.6, L256
  depth 384 70.6 -> 63.4 (+16), L512 depth 384 131.5 -> 122.9 (+16); the same bits.
- (2026-11-17): the three bf16 copies in one launch (opm_cast_bf16; was three .to).
- (2026-11-17): ``_EAGER_W16``: B200, graph, L128 depth 1024: 128 / 8 x 8 63.3 -> 61.2 us, 64 / 8 x 8 44.9 -> 44.8: there pair_fwd on
  its 32 SMs is then the longer branch.
- (2026-11-18): ``_CTR_GATE``: B200, graph, L2 flushed, 64 / 8 x 32 / 128 L128: depth 128 32.6 -> 28.5 us, 256 34.8 -> 34.6, 384 42.8 ->
  38.9, 1024 73.5 -> 71.4.
