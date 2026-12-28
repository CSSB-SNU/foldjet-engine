# Version history: `foldjet_engine.modules.embedder`

Moved out of the source comments of `src/foldjet_engine/modules/embedder.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`. For cuda:b200_sm100 from 29 on, inference versions are even and training versions odd.

## InputFeatureEmbedder

### version

- **1**: current value (no dated entry recorded).

### all backends

- **(no number)** (2026-11-10): kits; sm_80 paths; H100 inference (cached weight forms, slim modulation, fp32 global on the fp32
  stages, PDL).

### anthropic

- **2**: current value (no dated entry recorded).

### triton

- **2** (2026-11-12): served (its SWAAtomTransformer gained "triton", window and global).

### cuda:a100_sm80

- **6** (2026-11-12): bf16 training: the weight forms in one launch (train_forms), row-count launch shapes and K splits, the few-row
  modulation backward on cuBLAS (sm80.train_cfg).
- **7** (2026-11-13): its SWAAtomTransformer's (entry truncated in the source).
- **8** (2026-11-15): its atom_norm LayerNorm runs the changed forward row kernels (sm_80 / sm_120a; LayerNorm cuda 3 on both cards); no
  kernel row bump: one would also owe every triton case that lists it.

### cuda:h100_sm90

- **5** (2026-12-28): its atom transformer as SWAAtomTransformer 5 (inference).
- **3** (2026-11-12): bf16 / master global attention on the composed bf16 stages around FlashAttention-4 (was the native stages).
- **4**: current value (no dated entry recorded).

### cuda:5090_sm120

- **1** (2026-11-12): routed on the RTX 5090 (its children's sm_120a builds).
- **2** (2026-11-15): its atom_norm LayerNorm runs the changed forward row kernels (as cuda:a100_sm80 8).
- **5**: current value (no dated entry recorded).

### cuda:b200_sm100

- **1** (2026-11-16): routed on the B200 (its atom transformer and norms run their sm_100a builds).
- **2** (2026-11-17): its SWA atom transformer (SWAAtomTransformer cuda:b200_sm100 2: PDL, streams, FA4 global) and LayerNorm
  (cuda:b200_sm100 2: sub-warp row kernels) children changed.
- **3** (2026-11-17, round 3): its own statements on embed_glue.cu (RoPE tables + seqused, inference features + projection + LayerNorm,
  the token mean; training: the token mean as one Function) and its SWAAtomTransformer child (cuda:b200_sm100 3).
- **4** (2026-11-17, round 3): its SWAAtomTransformer child (cuda:b200_sm100 4: few-tile inference blocks).
- **5** (2026-11-17, round 3): its SWAAtomTransformer child (cuda:b200_sm100 5: many-tile inference blocks, modulation inside).
- **6** (2026-11-17, round 3, swa-global): its SWAAtomTransformer child (cuda:b200_sm100 6: global attention forward on gattn_fwd.cu).
- **7** (2026-11-17, round 3 part 4): its SWAAtomTransformer child (cuda:b200_sm100 7: float32 training of few tiles).
- **8** (2026-11-17, round 3 part 5): its SWAAtomTransformer child (cuda:b200_sm100 8: master training of one sample on the TF32
  kernels).
- **9** (2026-11-17, round 3 part 6): its SWAAtomTransformer child (cuda:b200_sm100 9: master training without fp32 copies, dy inside the
  FFN gate kernel).
- **10** (2026-11-17, round 3 part 2, swa-global): its SWAAtomTransformer child (cuda:b200_sm100 10: global attention training backward
  on gattn_bwd.cu).
- **11** (2026-11-17, merge of round 3 part 6 + swa-global part 2): its SWAAtomTransformer child (cuda:b200_sm100 11).
- **12** (2026-11-17, round 3 part 7): its SWAAtomTransformer child (cuda:b200_sm100 12).
- **13** (2026-11-17, round 3 part 3, swa-global): its SWAAtomTransformer child (cuda:b200_sm100 13).
- **14** (2026-11-17, round 3 part 8): its SWAAtomTransformer child (cuda:b200_sm100 14: master training on the bf16 forward + TF32
  backward).
- **15** (2026-11-17, round 3 part 4, swa-global): its SWAAtomTransformer child (cuda:b200_sm100 15: fp32 global inference on
  gattn_fwd32).
- **16** (2026-11-17, round 3 part 10): its SWAAtomTransformer child (cuda:b200_sm100 16: multi-lane TMA issue in the fp32 forward
  stages).
- **17** (2026-11-17, round 3 part 11): its SWAAtomTransformer child (cuda:b200_sm100 17: the few-tile fp32 FFN stage on CTA pairs); the
  RoPE tables in one launch also under a gradient into the positions (no B200 block Function differentiates cos / sin: the same bits;
  master training L 1024 window 436 -> 393 us, float32 training L 2048 global 725 -> 684) and its training statements as Functions on
  embed_glue.cu: features + projection + LayerNorm (_FeatB200: 1 launch forward, 1 + a GEMM + a column sum backward), the terminal norm +
  mask (_OutNormB200), the ReLU inside the token mean with a one-launch backward: master training L 1024 window 393 -> 358 us, legacy
  L 2048 window 479 -> 389 (lights within YELLOW, none above the B200 tokens).
- **18** (2026-11-18, round 3 part 12): its SWAAtomTransformer child (cuda:b200_sm100 18).
- **19** (2026-11-18, round 3 part 13): the LayerNorm weight / bias gradients of the features and the terminal norm as one cluster
  column-sum launch (embed_glue.cu swa_embed_colsum_sm100, fixed order) in place of gb.sum(1) (memset + 11-us reduce, twice a step).
- **20** (2026-11-18, round 3 part 14): the step's glue -- positions read in place (bf16 widened in the RoPE / feature kernels, dpos
  written bf16), W read in place by the feature kernels, the read-out weight form and the blocks' packs on a side stream, the terminal
  norm + read-out GEMM as one Function (weight gradient fp32 out on a side stream), the features' weight GEMM beside the column sum; the
  stack's x = c gradient summed inside the first block's dsilu launch (SWAAtomTransformer 19).
- **21** (2026-11-18, round 3 part 15): its stack as SWAAtomTransformer 20 (cluster dW sum, TF32-route prefetch).
- **22** (2026-11-18, round 3 part 16): its global blocks as SWAAtomTransformer 21 (F32IO training forward, eight-thread glue).
- **23** (2026-11-18, r3-swa part 17): the global blocks' attention forward of one sample on the cluster split (SWAAtomTransformer 22).
- **24** (2026-11-18, r3-swa part 18): the global blocks' attention backward of one sample on the cluster split (SWAAtomTransformer 23).
- **25** (2026-11-18, r3-swa part 19): its atom transformer's master training as SWAAtomTransformer 24.
- **26** (2026-11-18, r3-swa part 20): its atom transformer's training as SWAAtomTransformer 25 (the same bits).
- **27** (2026-11-18, r3-swa part 21): its atom transformer's training as SWAAtomTransformer 26.
- **29** (2026-11-18, N1 round 4, training): its atom transformer's global blocks as SWAAtomTransformer 27 (fused cast + delta launch,
  early attention trigger; the same bits).
- **30** (2026-11-18, N1 round 4, inference): the rope launch's seqused count (embed_glue.cu swa_embed_rope2: 16-byte loads in the
  one-block-a-row count that was the launch's tail, 7.4 - 10.8 -> 3.2 - 3.4 us) in inference (same integers, same bits); eval step -2 -
  -12 us (L 3072 - 8192).
- **31** (2026-11-18, N2 round, training): the features' weight gradient on one structured kernel (embed_glue.cu swa_embed_dwf_sm100:
  dense columns by row chunks over a cluster, the element one-hot columns by a block-ordered match list; fixed order; featbwd writes no F),
  the RoPE launch on a side stream beside the features, the TF32 route's weight forms made at the start of the step, the scatter8 launch in
  the training read-out, dWmod on the cluster dW kernel (its stack as SWAAtomTransformer 29); L 4096 master global training
  669.9 -> 647 us, L 8192 1418 -> 1386 us.
- **32** (2026-11-18, N2 round, inference): the terminal norm of the read-out on the one-launch norm of the training read-out
  (embed_glue.cu swa_embed_outnorm_sm100: fp32 statistics, rounded to the activation dtype, times the mask; it also zeroes the scatter's
  accumulator), the scatter on one thread a group of 8 atoms (swa_embed_scatter8_sm100: the same bits, 11 -> 8 us at 6144 atoms), the
  master read-out weight's bf16 form cached (no cast launch); L 6144 eval master legacy 305 -> 293 us, float32 360 -> 344 us.
- **33** (2026-11-19, N7, training) / **34** (inference): the global attention forward's split build (gattn_fwd.cu CMBS=2) combines the
  pieces' partials through shared memory, CTA order kept (same bits; N 1 L 5120 - 7168 -4 .. -7 % of the kernel).

## Development switches (module constants)

- `_READOUT_B200` (round 3 part 11): B200 training: the read-out's terminal norm + mask as `_OutNormB200`, the ReLU inside
  `_TokenMeanB200`, its backward one launch.
- `_ROPE2` (N1 round 4): the rope launch's seqused count on 16-byte loads (embed_glue.cu swa_embed_rope2), inference only (the step of a
  training forward measured +8 us at window 128 L 4096 with it, -4 us with global attention: the old launch stays there).
- `_GLUE_B200` (round 3 part 14): B200 training: the step's weight forms on a side stream ahead (_b200_side_forms, the blocks' packs),
  the positions cast once, the read-out norm + GEMM as one Function (_ReadoutB200).
- `_FEAT_B200` (round 3 part 11): B200 training: the features, projection and LayerNorm as `_FeatB200`.
- `_FEAT_DWK` (N2): swa_embed_dwf_sm100 for the features' weight gradient.
- `_EVAL_OUTNORM`, `_EVAL_RW`, ... (N2, 2026-11-18; all on): the inference read-out's terminal norm on swa_embed_outnorm_sm100 (it also
  zeroes the scatter's accumulator), the master read-out weight's bf16 form cached, the read-out scatter on one thread a group of 8 atoms
  (swa_embed_scatter8_sm100), the RoPE launch beside the features on a side stream (training).
- RoPE side stream (N2): the RoPE launch and the features ran back to back on the chain: 7 + 7 us.
