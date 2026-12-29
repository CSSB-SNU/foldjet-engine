# kernels/conditioned_transition/cuda/__init__.py

History and measurements moved out of the code comments (de-duplicated, otherwise verbatim).

## module

- (2026-11-17, part 2): the B200 bf16 inference side-stream fork measured 1-10 % slower with the pair pass issued first, where it
  held the SMs the chain needed; (part 3) issued after the folded conditioning GEMM: 1-8 % faster at L 128 - 512.
- (2026-11-24): `_B200_BF16_FORK` OFF by default since 2026-11-24 (FoldJet's per-shape sampler-graph cache: non-finite coordinates
  with the bf16 fork).
- (2026-11-17): `_prebuild_sm100`: the training rows built with rpb 2 as the B200 training block loads them since 2026-11-17.

## token_inference (B200)

- (2026-11-17): side-stream fork fp32 only: fp32 5-9 % faster at L 128, 2026-11-17.
- (2026-11-17): the default-option blocks keep their static weight pack too (a replay that repacked spent 17 of 82 us bf16 /
  13 of 104 us fp32 at L 128).
- (2026-11-17, part 4): B200 fp32, no gating query: ONE contiguous GEMM with the bias in its epilogue writes the gate columns too.
- (2026-11-17): the folded conditioning's operands belong to the static pack (a replay re-ran its cat, row sum and two casts, ~23 us
  of 88 at Boltz-2 master L 128).
- (2026-11-17): B200 fp32 one pass over the pair: the LN rows, a cuBLAS GEMM and the mask fill read / wrote the fp32 pair twice
  more (2026-11-17: r99 L2048 1.40 of 2.06 ms).
- (2026-11-17): B200: a wide pair at a head count `apb.pair_bias` is built for takes its one pass too.
- (2026-11-17, part 3): B200: every trunk_seed's bias in ONE pass, [H, B, L, L].
- (2026-11-17, part 3): B200 fp32 inside a capture: the pair pass is issued after the conditioning GEMMs.
- (2026-11-17, part 3): one sample: v^T on the chain; five samples keep it beside the chain: measured 4-6 % slower on the chain at
  L 256 - 512.
- (2026-11-17, part 3): B trunk_seeds in ONE launch (`core.folds`); the per-fold launches were 5 x 7.8 us at L 128.
- (2026-11-18, part 8): B200 inside a capture, the parallel block (RoseTTAFold3, Chai-1): the transition on a stream of its own
  beside the attention.
- (2026-11-18, part 8): B200 fp32, several samples: ONE q | k | v | g GEMM and the core reading v MN-major from its columns.
- (2026-12-22, H100 bf16 inference at L % 64): `gemm_swiglu_sm90.cu` takes M % 64 (ceil(M / 128) row tiles; the last tile's A loads zero-fill, its
  TMA stores clip); `attn_fwd.cu` `attn_inf` and `attn_tf32.cu` `attn_tf32_inf` take L % 64 (ceil(L / 128) query tiles per head; the last tile's rows past the sample are never
  stored -- they are the next sample's q, which the epilogue writes over -- and the TF32 core clamps the bias rows it reads to the sample). L % 128 == 0 launches the same grids and stores as before.
