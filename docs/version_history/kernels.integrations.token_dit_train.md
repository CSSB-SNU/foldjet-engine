# kernels/integrations/token_dit_train.py

History and measurements moved out of the code comments (verbatim apart from de-duplication).

## module

- (2026-11-17): B200, a model's options: the flat q / k LayerNorm (RoseTTAFold3, qknorm mode 2) leaves q unscaled for the B200 cores
  (they apply 1 / sqrt(head dim) themselves; the H100 exp2 scale had made it RED) and the identity AdaLN in fp32 (Chai-1) reads the
  fp32 cond itself as its raw conditioning: both served.
- (2026-11-17): B200 split-K weight gradients only from 4096 rows -- below, the batched GEMM + its sum cost more than the one GEMM:
  17 against ~8 us at 1024 rows.
- (2026-11-17, part 7): B200 bf16, one sample: attn_dkv reads the bias as stored (``sm100.backward(bias_nt=True)``, -DBIASNT=1) -- no
  bias_transpose launch on the backward chain. FOLDJET_ENGINE_TOKEN_B200_BIASNT=0: the transpose as before; 1: one sample only
  (part 7); 2 (part 10, default): every sample count.
- (part 10): B200 training: both to_scale weight gradients on side stream 0 right after dWo instead of behind the four q | k | v | g
  weight gradients at the end of side stream 2 (FOLDJET_ENGINE_TOKEN_B200_GEARLY=0: as before).
- (part 7): B200 bf16 training: attn_dqb on side stream 2 beside attn_dkv.
- (2026-11-17): ``_Side``: one-sample steps are launch-bound, so a branch runs beside the chain, not behind it.
- (2026-11-17): ``_colsum``: B200 column sums as one cuBLAS gemv. ``t.sum(0)`` is a strided reduction per column there: 20 us for
  [888, 1536], 13 us for [256, 3840]; gemv ~3 us.
- (2026-11-17): the native weight pack / conditioning prep / final-gradient kernels on B200 since 2026-11-17 (its torch pack and
  per-leaf gradient copies were ~60 small kernels of a training step).
- (2026-11-17): B200, a model's options through the native pack too -- the torch pack was ~25 small kernels, ~60 us of a Boltz-2 /
  RoseTTAFold3 / Chai-1 training step.
- (round 3 part 6): ``_DC_B200_ROWS``: dchat = dG Wn as ONE split-K cluster launch (``tdt_epi.mm``) -- cuBLAS split K into a separate
  reduce kernel. Measured r101 L 128 203.9 -> 198.0 us, r144 L 256 214.2 -> 207.0, r261 L 128 186.6 -> 174-185; at 1024 rows (r286 S 8)
  6 % slower, so not there.
- (2026-11-17): the AttentionPairBias pair pass on B200 bf16 since 2026-11-17 (natural units, the key mask as -inf in the same pass):
  it ran the LN(pair) rows, a bias GEMM and a mask fill forward, two GEMMs and the LN backward rows on the way back (r144 master L 512:
  88 + 102 us of 414).
- (2026-11-17): ``_pair_bwd_apb``: B200 bf16, pair 128: AttentionPairBias's one-pass pair backward -- 46 against 80 us at L 512 for the
  training rows' ``pair_bias_bwd``.
- (2026-11-17): B200 bf16 one-pass forward with the row stats: 16 pair rows / ns against 4.6 for ``pair_bias`` (57 us at L 512).
- (2026-11-17): B200 took the flat LayerNorm's q / k as raw column views of qkvg before 2026-11-17 (no LayerNorm at all: RoseTTAFold3
  training RED).
- (2026-11-17, part 3): the conditioning prep on its side stream issued first, so its few blocks are not queued behind the pack's grid.
- (2026-11-17, part 3): ``_final_b200`` / ``_rest_b200``: the final gradients beside the chain.
- (2026-11-17): the fused final-gradient kernels on B200 also for a model with the sigmoid AdaLN and no q / k norm (Boltz-2) -- its
  torch tail was unfold_lnw + ~8 small kernels + the 24-leaf copy.
- (2026-11-17, part 3): B200 weight gradients straight into their leaves, the rest beside the chain: a captured step ended in a 25 us
  tail (the cond-LN partials, the partial-row reductions, one copy of every weight gradient into its leaf) after the last row pass.
