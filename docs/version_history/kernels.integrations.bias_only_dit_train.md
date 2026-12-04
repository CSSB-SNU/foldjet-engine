# kernels/integrations/bias_only_dit_train.py

History and measurements moved out of the code comments (verbatim apart from de-duplication).

## module

- (2026-10-08): bf16 step (in-process node A/B, A = 48, 16 x 48, L384 / L768): the weight pack is ONE launch (``pack16`` of the
  training rows: 49.7 / 57.2 -> 9.6 / 11.2 us); the dxt / dxa GEMMs write into their d-shift columns of dG (the two LayerNorm backward
  rows: 108.7 / 208.0 -> 101.8 / 193.6 us); the bias gradient on CTA pairs where 256-key tiles divide L (``dpbx2_sm100.cu``, L768
  61.2 -> 47.4 us). The old per-step switches are gone. fp32: the TF32 build of ``dpbx2_sm100.cu`` (L768 148.2 -> 104.0 us).
- (2026-11-17): ``_b200_f32_wide``: B200 cond 768 / pair 256 train in bf16 on the per-step backward launches since 2026-11-17.
- (2026-11-17): the B200 pair part on a side stream: pair_bias + softmax_t are 13 of r104 master L128's 155 us, 55 of L768's 333.
- (2026-11-17): the B200 pair backward on a side stream: 11.7 of r104 master L128's 155 us, 103 of L768's 333.
- (2026-11-17): ``_small32``: the fp32 backward on B200 at few rows (the A = 1 requirement rows, M = L <= 768).
- (2026-11-17): B200 few-row weight gradients as one GEMM straight into the weight's layout -- the row-chunk partials' sum and the
  narrow outputs' transposed copy were 11 of the 50 launches of r104 fp32 L128 (~70 us).
- (2026-11-19): user rule: EXACT fp32 logits (bf16 operands / products halved FoldBench lDDT and broke peptide bonds; TF32 products of
  ``pair_bias_tc`` left 1e-3..1 absolute error on logits of 1e3..2e5) and an exact fp32 dbias with no bf16 / TF32 rounding.
