# kernels/augmented_attention/cuda/sm100/__init__.py

History and measurements moved out of the code comments (de-duplicated, otherwise verbatim).

## module

- (2026-11-17): the B200 fp32 token DiT inference key split of the TF32 core (`_TF32_KSPLIT`) came with AttentionPairBias part 7.
- (2026-11-17): `forward` at A = 1 (a training block of one sample): the -DQPAIR build replaced padding the whole block to A = 2,
  where the sample-pair schedule needed a zero partner sample.
- (2026-11-17): `backward_tf32` `det` added for the token DiT training block.
- (2026-11-17, part 7): `backward` `bias_nt` added for the token DiT; any A since part 10. `side` (det only) added in part 7.
- (2026-11-17): `bias_transpose64` added for the AttentionPairBias B200 training forward.
- **pair_bwd PB_SPLIT** (2026-11-17): a = a_hi + a_lo became pair_bwd.cu's default at <= 16 heads.

## Inference cores (TF32)

- (2026-11-17, AttentionPairBias part 7): one sample, few work items: the query-tile pairs x ns key chunks (key split).
- (2026-11-17, part 3): one sample: `attn_inf_tf32 -DQPAIR=1` where the sample-pair schedule computed a dropped partner sample.
- (2026-11-17, part 3): `folds`: NB folds in ONE launch; the per-fold launches were 5 x 7.8 us at L 128 (48 work items each on
  148 SMs).

## apb_ksplit / ApbInference

- (2026-11-17): key split from L 512 on. Measured 2026-11-17, master eval step, unsplit -> split: 16 x 128 L 256 32.6 -> 34.6 us,
  L 384 39.0 -> 38.9, L 512 48.9 -> 44.8, L 768 67.7 -> 65.4, L 1024 96.1 -> 92.1; 12 x 128 L 512 47.0 -> 44.8, L 768 69.4 -> 63.3;
  24 heads level.
- **v20** (2026-11-17, the core and the combine as programmatic dependents): from L 384 (`_KSPLIT_MIN_L`; master eval L 384
  unsplit -> split, trimmed means: 16 x 128 40.9 -> 39.0 us, 12 x 128 39.2 -> 37.6, 16 x 256 50.8 -> 49.7, 8 x 384 57.4 -> 55.9,
  24 heads and d 512 level; L 256 1.6-2.1 us slower).
- **v20** (2026-11-17): the key-split build as a programmatic dependent too (-DPDLW=1; bind() takes PDL launches).
- (2026-11-17, part 6): `__call__` `pdl`: the unsplit core launched as a programmatic dependent.

## apb_forward / apb_backward

- **v20** (2026-11-17): `apb_forward` `pdl`: the -DPDLW=1 build launched as a programmatic dependent.
- (2026-11-17): `apb_backward_stages` returns bias^T: it was not returned, so the caching allocator handed its block to the next
  allocation on the caller's stream -- the dO GEMM's output -- while the transpose wrote it on a side stream: wrong dK / dV on a
  cold first call.
- (2026-11-17, part 6): `bias_nt`: attn_dkv built -DBIASNT=1 reads the bias as stored.
- **v20** (2026-11-17): `dkv_pdl`: the -DPDLW=1 build launched as a programmatic dependent.

## apb_pair_fwd32

- (2026-11-17, part 6): AttentionPairBias's fp32 inference pair -> bias on tcgen05 kind::tf32 (`pair_fwd32.cu`) added.
