# Version history: `foldjet_engine.modules.atom_dit`

Moved out of `src/foldjet_engine/modules/atom_dit.py` (the `backend_versions` comments). Each entry: `**N** (date): text`; an
entry the source gave without a number is marked `(unnumbered)`. Entries that said "as X N" refer to the entry N of class X below.

## _LocalAtomDiT (base of the block-local AF3 atom classes)

### several keys
- **(unnumbered)** (2026-11-10): kits; sm_80 paths.

### cuda:a100_sm80
- **3** (2026-11-13): a CTA whose keys are all masked writes its zero rows without computing (bitwise the same).
- **4** (2026-11-13): "slide" / "slide_qblock": the query windows past the last real one (padding queries only) read the slid keys
  [R - 128, R) as the reference does (the tail kernels of dit_variants edge.cu); they kept the clipped window. Real rows unchanged.
- **5** (2026-11-19): fp32 with TF32 off is IEEE (the fp32 train GEMMs of dit_variants / augattn: kernels/ieee_f32).

### cuda:b200_sm100
- **1** (2026-11-16): the B200 runs the sm_80 paths built for sm_100a (kernels/_sm120.building_sm100): local_dit_sm80_block and the
  dit_variants path, as the A100.
- **2** (2026-11-17): Protenix / OpenFold3 ("pad" / "slide") on the tcgen05 local DiT (kernels/integrations/local_dit_b200, the
  b200_atom / b200_atom_local kernels of origin/b200/ladder-final); the dit_variants path (Boltz-2, RoseTTAFold3, Chai-1; "pad" /
  "slide") on the tcgen05 window attention and pair bias (dit_variants/cuda/train._b200_core) where N is a multiple of 128.

## AtomDiTProtenix

### cuda:h100_sm90
- **(unnumbered)** (2026-11-10): H100 "slide": the five edge windows on the edge kernels (dit_variants edge.cu; were torch).
- **5** (2026-12-28): the inference and bf16 training row kernels (projection, output + FFN, conditioned transition and their backwards) with the
  atoms as the wgmma N, the weights resident in shared memory and one persistent CTA per SM (`sm90_atom/{pre90t,post90t,pre_bwd90t,
  post_bwd90t,tr_bwd90t}.cu`); not bitwise the previous kernels, the fp64 error is the same (bias gradients: the column sums add in another order).
- **3** (2026-11-12): H100 conditioning at 8448 .. 16832 rows (cond90_split grid.y 2) gave the out gates of LN(c): grid.y 4.
- **4** (2026-11-13): H100 "slide" / "slide_qblock": the query windows past the last real one read the slid keys [R - 128, R) (the tail
  kernels of dit_variants edge.cu; they kept the clipped window). Real rows unchanged.

### cuda:b200_sm100
- **3** (2026-11-17; this class's own entry): the inference packs of the tcgen05 block read by a capture from the eager warm-up (no cast /
  cat kernel per replay); B > 1 folds in one call; the conditioning tables and the K / V AdaLN's in one launch (cond_fwd -DKV=1: no
  LayerNorm launch, no cuBLAS product).
- **4** (2026-11-17): bf16 inference: the windowed pair bias inside the conditioning launch (cond_fwd -DPB=1: one launch fewer; its rows
  four in flight per thread, lbias_sm100.cuh) and the attention as a programmatic dependent launch (-DLATTN_PDL).
- **5** (2026-11-17): "slide" / "slide_qblock": the query windows past the last real one read the slid keys [R - 128, R) as the reference
  does (slide.cuh: the edge CTAs take every moved window up to the group's four, ltail.cuh runs the rest inside the same launches). Real
  rows unchanged.
- **6** (2026-11-17, round 3 part 4): the bf16 windowed pair bias by its own launch at eight CTAs an SM (lbias.cu; the conditioning
  launch's -DPB rows removed: they ran after the tables, one CTA an SM).
- **7** (2026-11-17, round 3 part 5): fp32 inference of few tiles: the fused TF32 kernels in quarter units (atom_post_tf32 32-row units,
  atom_pre_tf32 64-row x 256-column units when four a tile fit one wave); same outputs bit for bit.
- **8** (2026-11-17, round 3 part 6): fp32 inference of <= 2304 rows: atom_post_tf32 on CTA pairs (-DPAIR: one hidden half each, t_1
  added through DSMEM in a fixed order; 1024 atoms 55.3 -> 53.2 us).
- **21** (2026-11-18, round 3 part 8, r3-local-dit): fp32 inference: the pair bias launched beside atom_pre_tf32 as its programmatic
  dependent (local_bias_fwd_f32_early; <= 6144 rows, 16384 with a shared conditioning); the fused TF32 kernels stream their weights from
  several lanes and before the grid-dependency wait (the same bits).
- **24** (2026-11-18, round 3 part 12, r3-local-dit; all six AtomDiT classes): bf16 inference: the pair bias made by the projection
  launch's compute warps before their first tile (pre_*_eb, <= 12288 rows / 16384 shared; no bias launch); ESMFold2 fp32 inference: its
  pair bias beside atom_pre_tf32 as the programmatic dependent (esm_bias_early); the same bits.
- **25** (2026-11-18, round 3 part 13, r3-local-dit; all six AtomDiT classes): the plain pair-bias launches trigger their PDL dependents
  at once and read a bf16 pair row by one 256-bit load; fp32 training: dgated with the output gate's backward in its epilogue
  (gemm_rg_tf32 -DGATEB); the same bits.
- **27** (2026-11-18, round 3 part 15, r3-local-dit; all six AtomDiT classes): fp32 inference, the 64-row fp16-exact units: the pre's two
  row rounds from one load round, the post's x2 inputs one round ahead (-DPRE1R / -DPOST1R); the same bits.
- **28** (2026-11-23): the slid window's TAIL (query windows of padding atoms past the last real ones) runs on the tensor cores as extra
  edge groups of 4 windows (b200_atom_local slide.cuh; was CUDA cores in one CTA per head: F6 Protenix v1 1.149 -> 0.436 s / example).
  Real rows unchanged; the padding rows at the tf32 / bf16 level of the other windows (were fp32 CUDA-core).

## AtomDiTOpenFold3

### cuda:h100_sm90
- **(unnumbered)** (2026-11-10): H100 "slide" / "slide_qblock": the five edge windows on the edge kernels (dit_variants edge.cu; were
- **5** (2026-12-28): the inference and bf16 training row kernels (projection, output + FFN, conditioned transition and their backwards) with the
  atoms as the wgmma N, the weights resident in shared memory and one persistent CTA per SM (`sm90_atom/{pre90t,post90t,pre_bwd90t,
  post_bwd90t,tr_bwd90t}.cu`); not bitwise the previous kernels, the fp64 error is the same (bias gradients: the column sums add in another order).
  torch).
- **3** (2026-11-12): H100 conditioning at 8448 .. 16832 rows (cond90_split grid.y 2) gave the out gates of LN(c): grid.y 4.
- **4** (2026-11-13): H100 "slide" / "slide_qblock": the query windows past the last real one read the slid keys [R - 128, R) (the tail
  kernels of dit_variants edge.cu; they kept the clipped window). Real rows unchanged.

### cuda:b200_sm100
- **3** (2026-11-17; this class's own entry): "slide_qblock" and mask_form="af3" on the tcgen05 block (slide.cuh's QB rounding; they ran
  the sm_80 builds); the inference packs read by a capture from the eager warm-up; the conditioning tables and the K / V AdaLN's in one
  launch (cond_fwd -DKV=1).
- **4** (2026-11-17): as AtomDiTProtenix 4 (pair bias inside the conditioning launch, PDL attention).
- **5** (2026-11-17): as AtomDiTProtenix 5 (the slid window's padding-only query windows).
- **6** (2026-11-17): as AtomDiTProtenix 6 (the pair bias by its own launch at eight CTAs an SM).
- **7** (2026-11-17): as AtomDiTProtenix 7 (the fused TF32 kernels in quarter units at few tiles).
- **8** (2026-11-17): as AtomDiTProtenix 8 (atom_post_tf32 on CTA pairs at <= 2304 rows).
- **21** (2026-11-18, round 3 part 8, r3-local-dit): as AtomDiTProtenix 21 (fp32 inference: the pair bias launched beside atom_pre_tf32
  as its programmatic dependent, local_bias_fwd_f32_early; <= 6144 rows, 16384 with a shared conditioning; the fused TF32 kernels stream
  their weights from several lanes and before the grid-dependency wait; the same bits).
- **28** (2026-11-23): as AtomDiTProtenix 28 (the slid tail on the tensor cores).

## AtomDiTBoltz2

### cuda:h100_sm90
- **2, 3** (2026-11-10): H100 on the one atom DiT implementation (local_dit_h100; was kernels/dit_variants): 2 "pad", 3 "slide".
- **6** (2026-12-28): as AtomDiTProtenix 5; in training only the projection backward is new (its third branch does not fit in shared memory).
- **4** (2026-11-12): H100 conditioning at 8448 .. 16832 rows (cond90_split grid.y 2) gave the out gates of LN(c): grid.y 4.
- **5** (2026-11-13): H100 "slide" / "slide_qblock": the query windows past the last real one read the slid keys [R - 128, R) (the tail
  kernels of dit_variants edge.cu; they kept the clipped window). Real rows unchanged.

### cuda:b200_sm100
- **3** (2026-11-17, B200 round 3): the block on the tcgen05 local DiT's variant builds (integrations/local_dit_b200: UP post / backward
  row kernels, one-launch weight pack), inference and training, bf16 / master and fp32 (TF32); was the dit_variants sm_80 path.
- **4** (2026-11-17, B200 round 3b): bf16 / master, the AdaLN outputs and the residual updates with one rounding each (pre_fwd / post_fwd
  -DADA1 -DRES1: the bf16-autocast reference keeps its AdaLN in fp32; two output roundings less), the first input tiles prefetched into
  L2 (-DPF); fp32 values unchanged.
- **5** (2026-11-17, round 3, r3-local-dit): as AtomDiTProtenix 5 (the slid window's padding-only query windows).
- **6** (2026-11-17, round 3 part 4, r3-local-dit): the stand-alone bf16 pair bias at eight CTAs an SM (lbias.cu).
- **7** (2026-11-17, round 3 part 5, r3-local-dit): as AtomDiTProtenix 7 (fp32 inference: the fused TF32 kernels in quarter units).
- **20** (2026-11-17, round 3 part 7, r3-local-dit): fp32 inference: the up-gated post kernel (atom_post_tf32 -DUP) on CTA pairs at
  <= 2304 rows (-DPAIR: rank r the hidden quarters 2 r, 2 r + 1, t summed over DSMEM in a fixed order): 1024 atoms 57.9 -> 54.1 us,
  2048 atoms 59.9 -> 57.9 us.
- **21** (2026-11-18, round 3 part 8, r3-local-dit): fp32 inference: the pair bias launched beside atom_pre_tf32 as its programmatic
  dependent (local_bias_fwd_f32_early; <= 6144 rows, 16384 with a shared conditioning); the fused TF32 kernels stream their weights from
  several lanes and before the grid-dependency wait (the same bits).
- **28** (2026-11-23): as AtomDiTProtenix 28 (the slid-window tail on the tensor cores; reached with key_window='slide').

## AtomDiTRoseTTAFold3

### cuda:h100_sm90
- **2, 3** (2026-11-10): H100 on the one atom DiT implementation (local_dit_h100; was kernels/dit_variants): 2 "pad", 3 "slide".
- **6** (2026-12-28): the inference and bf16 training row kernels (projection, output + FFN, conditioned transition and their backwards) with the
  atoms as the wgmma N, the weights resident in shared memory and one persistent CTA per SM (`sm90_atom/{pre90t,post90t,pre_bwd90t,
  post_bwd90t,tr_bwd90t}.cu`); not bitwise the previous kernels, the fp64 error is the same (bias gradients: the column sums add in another order).
- **4** (2026-11-12): H100 conditioning at 8448 .. 16832 rows (cond90_split grid.y 2) gave the out gates of LN(c): grid.y 4.
- **5** (2026-11-13): H100 "slide" / "slide_qblock": the query windows past the last real one read the slid keys [R - 128, R) (the tail
  kernels of dit_variants edge.cu; they kept the clipped window). Real rows unchanged.

### cuda:b200_sm100
- **3** (2026-11-17, B200 round 3): as AtomDiTBoltz2 (PARS post / backward builds, the flat q / k LayerNorm in pre_fwd and kqln_bwd).
- **4** (2026-11-17, B200 round 3b): as AtomDiTBoltz2 4; fp32 inference: the parallel schedule's transition runs before the attention's
  end (atom_post_tf32 -DEARLY; same values).
- **5** (2026-11-17, round 3, r3-local-dit): as AtomDiTProtenix 5 (the slid window's padding-only query windows).
- **6** (2026-11-17, round 3 part 4, r3-local-dit): the stand-alone bf16 pair bias at eight CTAs an SM (lbias.cu).
- **7** (2026-11-17, round 3 part 5, r3-local-dit): as AtomDiTProtenix 7 (fp32 inference: the fused TF32 kernels in quarter units).
- **21** (2026-11-18, round 3 part 8, r3-local-dit): fp32 inference: the pair bias launched beside atom_pre_tf32 as its programmatic
  dependent (local_bias_fwd_f32_early; <= 6144 rows, 16384 with a shared conditioning); the fused TF32 kernels stream their weights from
  several lanes and before the grid-dependency wait (the same bits).
- **28** (2026-11-23): as AtomDiTProtenix 28 (the slid-window tail on the tensor cores; reached with key_window='slide').

## AtomDiTChai1

### cuda:h100_sm90
- **2, 3** (2026-11-10): H100 on the one atom DiT implementation (local_dit_h100; was kernels/dit_variants): 2 "pad", 3 "slide".
- **5** (2026-12-28): the inference and bf16 training row kernels (projection, output + FFN, conditioned transition and their backwards) with the
  atoms as the wgmma N, the weights resident in shared memory and one persistent CTA per SM (`sm90_atom/{pre90t,post90t,pre_bwd90t,
  post_bwd90t,tr_bwd90t}.cu`); not bitwise the previous kernels, the fp64 error is the same (bias gradients: the column sums add in another order).
- **4** (2026-11-13): H100 "slide" / "slide_qblock": the query windows past the last real one read the slid keys [R - 128, R) (the tail
  kernels of dit_variants edge.cu; they kept the clipped window). Real rows unchanged.

### cuda:b200_sm100
- **3** (2026-11-17, B200 round 3): as AtomDiTBoltz2 (IDENT tables / backward builds, PARS, the conformer mask in one launch).
- **4** (2026-11-17, B200 round 3b): as AtomDiTRoseTTAFold3 4.
- **5** (2026-11-17, round 3, r3-local-dit): as AtomDiTProtenix 5 (the slid window's padding-only query windows).
- **6** (2026-11-17, round 3 part 4, r3-local-dit): the stand-alone bf16 pair bias at eight CTAs an SM (lbias.cu).
- **7** (2026-11-17, round 3 part 5, r3-local-dit): as AtomDiTProtenix 7 (fp32 inference: the fused TF32 kernels in quarter units).
- **21** (2026-11-18, round 3 part 8, r3-local-dit): fp32 inference: the pair bias launched beside atom_pre_tf32 as its programmatic
  dependent (local_bias_fwd_f32_early; <= 6144 rows, 16384 with a shared conditioning); the fused TF32 kernels stream their weights from
  several lanes and before the grid-dependency wait (the same bits).
- **28** (2026-11-23): as AtomDiTProtenix 28 (the slid-window tail on the tensor cores; reached with key_window='slide').

## AtomDiTMiniWorld

### several keys
- **(unnumbered)** (2026-11-10): kits; sm_80 paths; H100 inference (cached weight forms, slim modulation, fp32 global on the fp32
  stages, PDL).

### triton
- **(backend added)** (2026-11-12): the fused block's Triton stages (engine 2.4's SWADiTBlock).

### cuda:a100_sm80
- **6** (2026-11-12): bf16 training: the weight forms in one launch (train_forms), row-count launch shapes and K splits, the few-row
  modulation backward on cuBLAS (sm80.train_cfg).
- **7** (2026-11-13): the sm_80 window attention exits on a tile past seqused (zero rows, the same bits).

### cuda:h100_sm90
- **3** (3.0.1): bf16 training: the modulation table is bf16 (hoist GEMMs on bf16 operands, slab kernels read it and write dmod in bf16);
- **4** (2026-12-28): inference: the out-projection and the FFN in one launch of the transposed row kernel (`sm90_atom/post90t.cu`, weights resident). Also AtomDiTESMFold2.
  A 48 x 4096 atoms, 3 blocks 11.09 -> 9.80 ms.

### cuda:5090_sm120
- **2** (2026-11-13): window inference on the fused stages re-tiled into 99 KB (sm80.block_infer_sm120 from 2049 rows bf16; the TF32
  row kernels with two-deep weight rings for fp32, composed._infer_fp32 sm120) in place of the composed row stages.
- **3** (3.0.5): global attention inference on its own sm_120a kernel (attn_global_sm120.cuh, in place of FlashAttention-2) and on the
  fused qkvg / FFN stages; bf16 training forward on the fused stages from 4096 rows; modulation backward on cuBLAS at every row count;
  weight casts in one launch.
- **4** (3.0.5): bf16 training backward on the RTX 5090: the FFN backward's dy kernel and the qkvg backward as K-split kernels streaming
  their weight through a cp.async ring (bwd_ks_sm120.cuh, in place of cuBLAS products + row stages), the five weight gradients as one
  grouped split-K GEMM (wgrad5_sm120.cu, in place of five cuBLAS products), the FFN gate kernel's launch table (fp32 sums in another
  order; no change of any other output).
- **5** (3.0.5): global-attention training up to 3072 rows per sample on the sm_120a forward with lse and backward (attn_global_sm120.cuh,
  in place of FlashAttention-2 fwd / bwd; outputs within bf16 noise).
- **6** (2026-11-20): fp32 window training on chunks of ~24576 rows of whole samples (the stage-to-stage tensors stay in the L2: 48 x
  4096 atoms 11.22 -> 10.25 ms; per-row results the same up to TF32 sums).
- **7** (2026-11-20): fp32 window inference: the out-projection + FFN kernel streams fp16 weight packs (the tf32-rounded values, exact)
  and takes 32-row tiles past one wave of 16-row tiles (L 2048 S 5: 0.162 -> 0.139 ms; outputs within TF32 sums).

### cuda:b200_sm100
- **1** (2026-11-16): the B200 on the dispatch's sm_100a stages (bf16 / master forward + backward, fp32 inference on TF32).
- **2** (2026-11-17): bf16 training as one Function with the modulation (_SWATrainB200: one-launch master cast, dQ || dK dV and the
  modulation backward || the weight gradients on side streams, PDL on the backward kernels, finer dW split-K), served from 7168 rows (was
  8192); global attention on FlashAttention-4 when installed (bf16 inference then at every row count).
- **3** (2026-11-17, round 3): the modulation on cuBLAS from 4096 rows (forward) / 16384 rows (backward), dmod by plain stores for A <= 8,
  the inference weight forms packed / read from the eager warm-up (bf16 and fp32), fp32 global attention's casts and the backward's
  head-wise tail in one launch each (gattn_tf32.cu).
- **4** (2026-11-17, round 3): bf16 inference of at most one 32-row tile per SM (<= 4736 rows) on the few-tile row kernels
  (qkvg_fwd1t.cu / ffn_fwd1t.cu: the modulation inside, W read in place, loads in the order of need; no modulation launch); the same bits.
- **5** (2026-11-17, round 3): bf16 inference on more rows than one tile per SM on the many-tile row kernels (qkvg_fwd3.cu / ffn_fwd3.cu:
  the modulation inside, overlapped tiles, loads two tiles ahead; no modulation launch); the same bits.
- **6** (2026-11-17, round 3 part 4): float32 training of at most one 128-row tile per SM -- the backward's launches as their
  dependencies allow (dK / dV beside dQ, the weight gradients and the modulation's dW on side streams), warp-per-row adaLN backward of
  one augment, ffn_bwd_gate_tf32 / oproj_bwd_fused_tf32 items of (tile, chunk / head group), dw_tf32 slices of 64 rows stored by TMA, the
  ffn_fwd_tf32 -DROWS=64 / 32 builds; the same bits.
- **7** (2026-11-17, round 3 part 5): master training on at most 8192 rows (one sample) on the TF32 kernels -- x and c cast to fp32, the
  float32 training block, the output back to bf16 (was: refused below 7168 rows, the bf16 stages from 7168).
- **8** (2026-11-17, round 3 part 6): master training on the TF32 kernels reads x / c / dy and writes out / dx / dc in bf16 in place (no
  fp32 copies: the same bits as 7); float32 / master training of few tiles computes dy = [da | db] Wab inside the FFN gate kernel
  (ffn_bwd_gate_tf32 DYF build: per-item partials summed by the adaLN backward; the cuBLAS dy GEMM launch gone, another K order).
- **9** (2026-11-17, round 3 part 7): float32 inference of one augment on <= 1792 rows makes shift_a / scale_a inside the qkvg stage
  (qkvg_fwd_tf32 -DMODF) with the modulation kernel beside it (one launch off the chain, the same bits); float32 training of global
  attention on one sequence of >= 4096 atoms takes FlashAttention-2's forward (accuracy: FA4's forward 2.45 / 2.52 x tol at L 7168 /
  8192 against the FA2-measured tokens 1.77 / 2.03).
- **10** (2026-11-17, round 3 part 8): master training of window attention on <= 8192 rows (one sample) runs the bf16 FORWARD (every
  weight form of both passes in one launch, wpack_bf16.cu; the bf16 modulation / row / attention stages) and the TF32 backward on its
  saves widened to fp32 in one launch (exact), the output bf16 also between a stack's blocks (was the TF32 forward: ESMFold2 L 1024
  109.0 -> 91.9 us); the bf16 backward kernels gained one-augment 64-row paths (qkvg_bwd / oproj_bwd A1) and the pre-wait weight builds
  (WPRE), mod_dc_slab.cu (development route _B200_MT_BF16_MAX_ROWS, off).
- **11** (2026-11-17, round 3 part 10): the fp32 (TF32) forward stages issue their TMA loads from several lanes (ffn_fwd_tf32 /
  qkvg_fwd_tf32 rings: up to 8, mod_fwd_tf32 4, attn_fwd_tf32 3; one thread issued ~one load per 600 clocks): the same bits; ESMFold2
  float32 inference L 1024 46.7 -> 44.9 us, L 8192 59.1 -> 57.3.
- **12** (2026-11-17, round 3 part 11): the few-tile fp32 FFN stage on a CTA pair per tile (ffn_fwd_tf32 -DPAIR: rank r the hidden
  chunks 4 r .. 4 r + 3, the partial ffn halves exchanged over DSMEM, p0 + p1 on both; 64-row tiles where 32-row pairs do not fit):
  ESMFold2 float32 inference L 1024 44.9 -> 42.8 us, L 3072 48.8 -> 44.9; float32 training L 1024 108.7 -> 104.6.
- **13** (2026-11-18, round 3 part 12): bf16 few-tile inference: qkvg_fwd1t on two CTAs per tile where 2 x tiles fit the SMs (rank r:
  projections r, r + 2 -- half of W, half the MMAs and epilogue; the same bits); the few-tile TF32 backward from 2048 rows: dx = dP W and
  dc = dmod Wmod as K-split batched GEMMs (2 / 3 slices) summed in slice order by the adaLN / dsilu kernels (deterministic).
- **14** (2026-11-18, round 3 part 14): the TF32 backward's weight-gradient reduce writes dWg into a tensor of its own (no clone launch;
  the same bits); master training's hybrid weight packs cached per weight version (param_forms: eager once per optimizer update, a
  capture once per capture).
- **15** (2026-11-18, round 3 part 15): the TF32 backward's five weight gradients summed inside one cluster per output tile over DSMEM
  (dw_tf32.cu DW_CL, bulk copies, rank order): no workspace, no reduce launch.
- **16** (2026-11-18, r3-swa part 19): master training of one sample -- the bf16 saves widened in the backward under the FFN gate kernel
  (swa_save32_lw_sm100, the gate reading y in bf16; <= 1024 rows or <= 96 gate CTAs); few-tile backwards with room beside the attention
  backward (1024 rows) split the c gradient's GEMM at column 2C (dcg_tf32.cu: early columns off the chain, silu' in the late launch).
- **17** (2026-11-18, r3-swa part 20): the TF32 backward's store round trips (few tiles, NG >= 4) -- the out-projection backward stages
  its three head tiles in ring slots no longer refilled, the DATT / DFFN stores are shared by a tile's items, the gate kernel stages its
  dy partial in its spent ring; the adaLN backward loads 4 - 8 dy partials at once (the same bits; ESMFold2 master train L 2048 96.2 ->
  94.3 us).
- **18** (2026-11-18, r3-swa part 21): few-tile TF32 backward -- dx = dP W as eight per-head partials in the window attention passes'
  epilogues (attn_dq / attn_dkv_tf32 DXP; the qkvg adaLN sums them: no dx GEMM after dK / dV), dWqkvg's m-blocks launched as their
  operands arrive (DWS), the dW cluster kernel's partials summed through an L2 workspace instead of DSMEM (DW_GX, the same bits);
  ESMFold2 master train L 1024 81.8 -> 78.2 us.
- **19** (2026-11-18, N1 round 4, training): the global blocks' glue (tf32_bwd._global_attn_bwd): the native backward's three head casts
  and dO16 + D in ONE launch (gattn_tf32.cu swa_gprep, launched programmatically), the forward cast launch triggering the attention's
  launch at once; the same bits; L 4096 ESMFold2 master step -9 - -17 us.
- **21** (2026-11-18, N2 round, training; training versions are odd): the modulation weight gradient dWmod = dmod^T silu(c) of the TF32
  block backward on the cluster dW kernel (dw_tf32.cu DWM build, tf32_bwd.DwModTf32) instead of a cuBLAS GEMM with K = rows (a 12-CTA
  sm80-style kernel, 11 - 20 us beside the chain): L 4096 master global embedder training 659 -> 647 us.

## SWAAtomTransformer

### several keys
- **(unnumbered)** (2026-11-10): kits; sm_80 paths; H100 inference (cached weight forms, slim modulation, fp32 global on the fp32
  stages, PDL).

### triton
- **2** (2026-11-12): global attention (half_window >= 65536 or negative) served, on the window kernels with every key in reach.

### cuda:a100_sm80
- **6** (2026-11-12): bf16 training: the weight forms in one launch (train_forms), row-count launch shapes and K splits, the few-row
  modulation backward on cuBLAS (sm80.train_cfg).
- **7** (2026-11-13): as AtomDiTMiniWorld.

### cuda:h100_sm90
- **3** (2026-11-12): bf16 / master global attention on the composed bf16 stages around FlashAttention-4
- **5** (2026-12-28): inference: the out-projection and the FFN in one launch of the transposed row kernel (`sm90_atom/post90t.cu`, weights resident).
  (dispatch._h100_global_composed; was the native stages): master train L 1024 S 48 2.19 -> 1.24 ms.
- **4** (3.0.1): as AtomDiTMiniWorld (bf16 training modulation table).

### cuda:5090_sm120
- **2** (2026-11-13): window inference on the fused stages within 99 KB (as AtomDiTMiniWorld).
- **4** (3.0.5): as AtomDiTMiniWorld (bf16 training backward kernels).
- **6** (2026-11-20): fp32 window training on chunks of ~24576 rows of whole samples (the stage-to-stage tensors stay in the L2: 48 x
  4096 atoms 11.22 -> 10.25 ms; per-row results the same up to TF32 sums).
- **7** (2026-11-20): fp32 window inference: the out-projection + FFN kernel streams fp16 weight packs (the tf32-rounded values, exact)
  and takes 32-row tiles past one wave of 16-row tiles (L 2048 S 5: 0.162 -> 0.139 ms; outputs within TF32 sums).

### cuda:b200_sm100
- **1** (2026-11-16): as AtomDiTMiniWorld (every block on the sm_100a stages).
- **2** (2026-11-17): as AtomDiTMiniWorld 2.
- **3** (2026-11-17, round 3): as AtomDiTMiniWorld 3; bf16 inference stacks on >= 4096 rows make silu(c) once.
- **4** (2026-11-17, round 3): as AtomDiTMiniWorld 4 (few-tile inference blocks; a stack in that range makes no silu(c) of its own).
- **5** (2026-11-17, round 3): as AtomDiTMiniWorld 5 (many-tile inference blocks with the modulation inside; no shared silu(c) launch).
- **6** (2026-11-17, round 3, swa-global): global attention's forward on the native tcgen05 kernel (gattn_fwd.cu: no running maximum --
  the qk RMSNorm bounds the logits --, merged commits) in place of FlashAttention-4's for inference (training keeps FA4's forward and
  backward); O no longer zeroed first there.
- **7** (2026-11-17, round 3 part 4): as AtomDiTMiniWorld 6 (float32 training of few tiles: shorter dependent chain).
- **8** (2026-11-17, round 3 part 5): as AtomDiTMiniWorld 7; a stack casts q and c to fp32 once for its blocks.
- **10** (2026-11-17, round 3 part 2, swa-global): global attention training on a native deterministic tcgen05 backward (gattn_bwd.cu:
  key-pair items, dQ added in a fixed rotated order through per-block counters) in place of FlashAttention-4's; the training forward
  stays FA4's (its max-subtracted P keeps the gradients GREEN); fp32 inference without the zero fill of O.
- **11** (2026-11-17): the merge of 10 (swa-global part 2) and 9 (round 3 part 6).
- **11** (2026-11-17, round 3 part 6): as AtomDiTMiniWorld 8; a master stack reads q in bf16 in its first block and writes the bf16
  output from its last (c in fp32 once, as before).
- **12** (2026-11-17, round 3 part 7): as AtomDiTMiniWorld 9.
- **13** (2026-11-17, round 3 part 3, swa-global): global attention training forward on the native gattn_fwd.cu (was FA4's); split mode
  of gattn_fwd / gattn_bwd (an item's key / query range cut across CTAs, fixed-order combine) where whole items leave SMs idle.
- **14** (2026-11-17, round 3 part 8): as AtomDiTMiniWorld 10 (13 is the swa-global agent's).
- **15** (2026-11-17, round 3 part 4, swa-global): fp32 global inference of at most 20480 rows on gattn_fwd32 (q read fp32 and O written
  fp32 inside the attention kernel: no q cast, no O16.float(); the same bits).
- **16** (2026-11-17, round 3 part 10): as AtomDiTMiniWorld 11 (multi-lane TMA issue in the fp32 forward stages).
- **17** (2026-11-17, round 3 part 11): as AtomDiTMiniWorld 12 (the few-tile fp32 FFN stage on CTA pairs); master training of global
  attention on one sample served from 1024 rows (_B200_MT_TF32_GLOBAL_MIN_ROWS; was 5120).
- **18** (2026-11-18, round 3 part 12): as AtomDiTMiniWorld 13.
- **19** (2026-11-18, round 3 part 14): as AtomDiTMiniWorld 14; master training stacks: the blocks' weight packs on a side stream ahead
  of them, c read in its own dtype, the blocks' dc summed inside their dsilu launches (tf32_bwd.DcAcc, the non-final ones on a stream of
  their own; the same bits where x and c differ).
- **20** (2026-11-18, round 3 part 15): as AtomDiTMiniWorld 15; master-training stacks on the TF32 forward: every block's forms and
  modulation made ahead on a side stream (_b200_prefetch_tf32), c read in its own dtype.
- **21** (2026-11-18, round 3 part 16): global attention on the TF32 training stages -- the forward on the F32IO attention build with
  the native backward's lse save (no q cast, no O16.float() copy; same bits), the backward's head-wise tail and delta with eight threads
  per (row, head) (gattn_tf32.cu gtail8 / gdelta8: one sample of 2048 atoms ran them on 32 SMs).
- **22** (2026-11-18, r3-swa part 17): the global attention forward of few items on the cluster split (gattn_fwd.cu CSPLIT: one item per
  cluster of 2 - 8 CTAs, key shares, partial (O, l) reduce-scattered over DSMEM by st.async, summed in rank order).
- **23** (2026-11-18, r3-swa part 18): the global attention backward of few items on the cluster split (gattn_bwd.cu CSB: one item per
  cluster of 2 - 4 CTAs, query shares, the dK | dV partials reduce-scattered over DSMEM by st.async, summed in rank order).
- **24** (2026-11-18, r3-swa part 19): its blocks' training as AtomDiTMiniWorld 16 (a stack's dc launches through DcAcc.late).
- **25** (2026-11-18, r3-swa part 20): its blocks' training as AtomDiTMiniWorld 17 (the same bits).
- **26** (2026-11-18, r3-swa part 21): its blocks' training as AtomDiTMiniWorld 18 (DXP, DWS; DW_GX also on the global blocks).
- **27** (2026-11-18, N1 round 4, training): its global blocks as AtomDiTMiniWorld 19 (the backward's three head casts + dO16 / D in one
  launch, swa_gprep, launched programmatically; the forward's cast launch triggers the attention at once; the same bits).
- **29** (2026-11-18, N2 round, training; training versions are odd): its blocks as AtomDiTMiniWorld 21 (the modulation weight gradient
  dWmod = dmod^T silu(c) on the cluster dW kernel, dw_tf32.cu DWM build, instead of a cuBLAS GEMM with K = rows; silu(c) made once for
  the stack; operands truncated by the MMA like the other weight gradients, the same bits run to run).
- **30 / 31** (2026-11-19, N7; 31 training, 30 inference): the native global attention forward's split build (gattn_fwd.cu CMBS=2)
  combines the pieces' partials through shared memory, CTA order kept: the same bits, N 1 L 5120 - 7168 -4 .. -7 % of the kernel.

## AtomDiTESMFold2Pair

### cuda:h100_sm90
- **3** (2026-12-28): inference: its projection and output + FFN row kernels as AtomDiTProtenix 5 (transposed rows, resident weights).

### cuda:a100_sm80
- **2** (2026-11-23): the A100 inference block (local_dit_esm._infer_a100) casts and packs its weights once per parameter version, no
  saved activations; same bits.

### cuda:5090_sm120
- **1** (2026-11-12): the sm_80 paths built for sm_120a (bias tile / band read from global memory).

### cuda:b200_sm100
- **1** (2026-11-16): the sm_80 paths built for sm_100a (kernels/_sm120.building_sm100).
- **2** (2026-11-17): inference on the tcgen05 ESMFold2 block of origin/b200/ladder-final (kernels/integrations/local_dit_esm_b200: the
  RMS row kernels of b200_atom, the rank-window attention / q-k norm / pair bias of b200_atom_local/esm.py; bf16 / master and fp32), its
  packs read by a capture from the eager warm-up (no cast kernels per replay); training keeps the sm_80 path.
- **3** (2026-11-17, round 3): bf16 inference: the transition's residual update with one rounding (post_fwd -DRES3: master eval 18 / 12
  -> 27 / 3 GREEN / YELLOW, worst e / tol 1.13 -> 1.03).
- **4** (2026-11-17, round 3 part 4, r3-local-dit): ESMFold2's pair bias by position (lesm.cu local_esm_bias) at eight CTAs an SM
  (<= 32 registers; it took 99 and ran two an SM) with its key-mask byte and pair row loaded independently; bf16 inference: the q / k
  RMSNorm + rotary inside the projection kernel (pre_fwd -DQKROPE: one launch fewer).
- **5** (2026-11-17, round 3 part 5, r3-local-dit): fp32 inference: the fused TF32 kernels in quarter units at few tiles (as
  AtomDiTProtenix 7; same outputs bit for bit).
- **6** (2026-11-17, round 3 part 6, r3-local-dit): fp32 inference: atom_post_tf32 -DRMS on CTA pairs at <= 2304 rows (as
  AtomDiTProtenix 8; 1024 atoms 55.3 -> 53.2 us).
- **20** (2026-11-17, round 3 part 7, r3-local-dit; numbered from 20 by the restart brief): training on the tcgen05 ESMFold2 block
  (local_dit_esm_b200 _EsmBlock / _EsmBlock32; it ran the sm_80 path): the AdaLNs with raw scale tables forward and backward (-DRAWSC),
  the packs in one launch (esm_pack.cu), q / k norm + rotary in the projection kernel (-DQKSAVE), side-stream forks at <= 4096 rows.
- **21** (2026-11-18, round 3 part 8, r3-local-dit): fp32 inference: the fused TF32 kernels issue their TMA loads from several lanes (the
  fp32 weights also before the grid-dependency wait; the same bits).

## Tuning notes (module constants, B200 SWA routing)

The measurements behind the B200 SWA routing constants, as they stood next to the constants:

- `_B200_BF16_MIN_ROWS = 7168`: bf16 SWA training on fewer rows (N S) stays off the sm_100a stages: measured slower than the (pretuned)
  Triton stages at 1024 - 4096 rows (one sample: every backward launch is 8 - 32 CTAs), faster from 7168 (2026-11-17, after the stream
  overlap of `_SWATrainB200`: ESMFold2 L 4096 S 1 0.195 against 0.174 ms, L 7168 S 1 0.238 against 0.256).
- `_B200_MT_TF32_MAX_ROWS = 8192`: master training on the TF32 kernels faster than the bf16 stages' 128-row tiles up to here (2026-11-17,
  round 3 part 5: ESMFold2 L 7168 S 1 0.206 against 0.227 ms, SWA 3 blocks L 8192 0.594 against 0.716; S 48 L 1024 (49152 rows) stays
  bf16: 0.708 against 0.823).
- `_B200_MT_TF32_GLOBAL = True` (2026-11-17, swa-global part 2; embedder L 7168 / 8192: 1.58 - 1.62 -> 1.47 - 1.54 ms, L 8192 1.72 -
  1.76 -> 1.65 - 1.69; relu L 7168 gradients 1.96 -> 1.16 x tol (H100 1.64), linear L 7168 1.28 -> GREEN 0.87; run-to-run
  deterministic, _tools/det.py). Below 7168 rows the same route served the refused cases faster than Triton (0.75 - 0.97 x) but slower
  than the H100 (1.08 - 1.17 x) and linear L 1024 at 1.48 x tol (H100 1.36, Triton 1.10): those stayed refused.
- `_B200_MT_TF32_GLOBAL_MIN_ROWS = 1024`: 2026-11-17, swa-global part 3 (native training forward, split global attention fwd / bwd):
  embedder master training L 5120 / 6144 0.82 - 0.85 x the H100 (served from 5120), L 1024 - 4096 1.03 - 1.11 x (refused). 2026-11-17,
  round 3 part 11: from 1024 rows -- with the embedder's own training statements on kernels (InputFeatureEmbedder cuda:b200_sm100 17)
  its L 1024 - 4096 master training measures 0.87 - 0.99 x the H100 (was refused; Triton 1.1 - 1.6 x).
- Global attention master training before swa-global part 2 (on FlashAttention-4's backward, through the TF32 row stages) measured
  slower than the H100 below 7168 rows (embedder L 1024 - 6144 1.07 - 1.36 x), one case less accurate than the H100 / triton tokens
  (L 5120 relu: 1.66 x tol against 1.47 / 1.41) and the embedder's L 8192 gradients not run-to-run deterministic (_tools/det.py).
- `_B200_MT_HYBRID_MAX_ROWS = 6144`: the widening of the twelve saves is bandwidth-bound (8.3 us at 4096 rows), so from 7168 rows the TF32
  forward is faster (A/B, same process, 2026-11-17: ESMFold2 hybrid / TF32 L 3072 0.953, 4096 0.984, 5120 0.991, 6144 1.000, 7168
  1.023, 8192 1.043; embedder linear L 4096 0.977, 6144 0.991, 8192 1.018).
- `_B200_TF32_PREFETCH`: the prefetch takes ~10 us of rounding + modulation off the chain between two blocks' stages (embedder global
  L 2048).
- `_B200_FA2_GLOBAL_MIN_ROWS = 8192`: without FlashAttention-4, FlashAttention-2 is slower than Triton below this (2026-11-16: L 1024 S 5
  0.106 against 0.099 ms); with FlashAttention-4 every row count wins (L 1024 S 5 0.072 ms).
- The hybrid route (bf16 forward + TF32 backward, round 3 part 8): ~30 us forward at 1024 rows against the TF32 forward's ~52.
- `_B200_MOD0_MAIN` / `_B200_EARLY_FORMS`: N2 (2026-11-18) development switches.
