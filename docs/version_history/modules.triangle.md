# Version history: `foldjet_engine.modules.triangle`

Moved out of `src/foldjet_engine/modules/triangle.py` (class `version` and `backend_versions` comments). One section per class, one
list per key, entries ordered by version number. Repeated entries (copies left by merges) appear once. Entries without a number are the
unnumbered notes of the original comments, kept as they were written. "See TriangleMultiplication" etc. refer to the sections below.

## _TriangleAttentionBase

### Unattributed notes

- (2026-11-10): kits; sm_80 paths
- **3**: A100 AF3 flip in the fronts, inference casts / packs read by captures

### `anthropic`

- **3** (2026-11-13): the block folds the residual (z += block(z)); the cu129 triattn prebuilts

### `anthropic:a100_sm80`

- **4** (2026-11-13): measured on the A100 kit stack (CUDA-13 compat driver library: triattn_native's sm_80 core instead of the k2b
  step-aside)

### `cuda:a100_sm80`

- **4** (2026-11-12): row-blocked inference past a whole-pair budget (FoldJet OpenDDE refiner, 2976 / 3968 tokens at d_pair 384; A100:
  also L % 128 != 0, padded) (with `triton` 2)
- **5** (2026-11-13): the register-resident inference core (attn_rf_fwd_sm80.cuh) at L >= 512, plain and gated
- **6** (2026-11-17): core2 runs the register-resident core from L 128 (64-channel heads) / L 256 (32- and 16-channel heads)

### `cuda:h100_sm90`

- **2** (2026-11-12): row blocks of <= 2 GiB of q | k | v | g far past the working-set cap -- served sizes up to L2048 keep their path
- **3** (2026-11-12): the training dropout scale drawn by the H100 Philox kernel in one launch
  (kernels/triangle_attention/cuda/h100_triattn.drop_scale; the same bits as the torch draw)
- **4** (2026-11-13): d_pair 128 x 4 heads inference: the tail projects the gate from x (fp32, never stored; the front writes q | k | v
  only) -- outputs change within rounding, see the classes' `version`; d_pair 256 x 8 heads: the wide front's CTA groups kept in step
  (FW_LAG; bitwise the same)
- **5** (2026-11-13): d_pair 256 x 8 heads inference: the LayerNorm folded into the wide front's weight pack (the GEMM reads the pair as
  loaded; outputs change within rounding, backend-only); d_pair 128 x 4 heads ending node: the tail reads o transposed and x / the output
  as stored (bitwise the same); AF3 d_pair 64 (4 heads x 16): the one-kernel front up to L2048 (was 768)
- **6** (2026-11-13): inference on the fp16 core: the 128-key tiles past each sample's last attended key (masked in every row) are
  neither loaded nor computed (h100_sm90.key_tiles; bitwise the same outputs)
- **7** (2026-11-14): the fp16 core counts the live key tiles from the mask itself (h100_sm90.key_args: no glue launches, bitwise the
  same) and requests the first task's tiles before reading it; heads of 16 channels (d_pair 64 x 4): one k16 score step (the padded half
  adds exact zeros) and every exponential on the MUFU (outputs change within rounding); the one-kernel front at d_pair 64 on two weight
  stages, without stored LayerNorm statistics, AF3's flipped bias stored by the whole warpgroup (bitwise)
- **8** (2026-11-14): d_pair 64 x 32-channel heads beyond L 768: the fp16-exact fused front (one kernel for LN + GEMMs + bias; outputs
  bitwise unchanged)
- **9** (2026-11-15): the unfused fp16 front (d_pair 384 x 12 heads) makes the pair bias in its LayerNorm kernel (mma.sync = the cuBLAS
  bias GEMM bits; outputs bitwise unchanged); also the dh16 core (software-pipelined sub-step, PV as m64n24, K in 16 channels: bitwise
  unchanged)

- **10** (2026-12-07): the 32- and 16-channel-head cores (triattn_sm90.cu, triattn_h16_sm90.cu incl. the FP8-PV build) write 0 for a
  fully masked row (row sum 0: only a batch-padding element) instead of NaN (the PyTorch reference averages all keys there); every
  other row bitwise unchanged
- **11** (2026-12-15, eng-bgpair): an fp32 pair on the H100 (inference, no grad) is a residual stream: the update-only kernels run on a bf16 copy and the update is added in fp32 (BoltzGen's fp32 trunk pair); a bf16 pair is unchanged

### `cuda:5090_sm120`

- **2**: the bias-only one-direction path on sm_120a
- **3** (2026-11-13): main's row-blocked / padded inference on the sm_120a build
- **4** (2026-11-17, re-measure only): the 2.5.14 register-resident core keeps 2 ring slots for 32- / 64-channel heads on sm_120a (two
  CTAs an SM; bitwise the same outputs, 1.04-1.09x module)
- **5** (2026-11-19): inference at D 256 on the rows engine: no constant columns in xh (K = 256) and the folded LayerNorm shift in the
  GEMM bias (addmm) for the Chai-1 / Chai-1 confidence variants at every L and for the plain AF3 / Protenix classes below L 256 (cuBLAS
- **6** (2026-12-16): inference at the odd multiples of 64 (L % 128 == 64, L^2 <= 2048^2) runs whole on a 64-query-tile core (sm80/odd64_sm120.cu) with "nn" front / output GEMMs instead of the padded row blocks, and is served for d_pair 64 and the variant path; multiples of 128 unchanged (bitwise)
  fell to its 32 x 32 wmma tile at K = 264: 147 vs 100 us at L 128); outputs within the bf16 rounding of the shift

### `cuda:b200_sm100`

- **1** (2026-11-16): the B200 sm_100a kernels (kernels/integrations/triattn_b200): fused d_pair 128 x 4 heads, wide d_pair 64 .. 512 (heads 16 / 32 / 64 / 96 / 128), every variant, inference and training
- **2** (2026-11-17): the head-dim-32 core forward shifts P by a power of two when a tile sum overflows finitely instead of recomputing S (wide logit spreads: d_pair 256 ending L128 eval 0.084 -> 0.055 ms)
- **3** (2026-11-17): the bias-only form's dropout scale (and residual) by tri_scale_rows instead of broadcast torch ops, no batch-buffer copy at B = 1 (L768 training 1.73 -> 1.30 ms)
- **4** (2026-11-17): on 2.5.12's bias-only structure (planes GEMM / logits / fused tail / fused gate backward built for sm_100a) the dropout pass re-applied B200-only (L768 training 1.58 -> 1.25 ms starting, 1.72 -> 1.36 ending)
- **5** (2026-11-17): the forward cores (head dim 32 / 64) carry their sub-step indices and issue the PV GEMMs from a second MMA warp (the same bits; L768 4 heads 661 -> 625 us, head dim 64 1115 -> 811 us), the wide path's weight packs in one launch (tri_wpack, the same bits; L128 training d_pair 64 x 4 x 16 154 -> 114 us)
- **6** (2026-11-17): the head-dim-32 core forward with three softmax groups (one pair row and one S / P buffer each, each draining its own row) at L >= 384 (the same bits; L768 4 heads 625 -> 583 us, L384 94.4 -> 90.3)
- **7** (2026-11-17): the training dropout scale drawn in one launch by the H100 Philox kernel built for sm_100a (pack.cu drop_scale, bitwise the torch draw; also the bias-only form): L128 training -3 to -7 us a step
- **8** (2026-11-17, fronts / tails): inference tail projects the gate from x (tailg_sm100.cuh, the H100 inference tail; front writes q / k / v only), RoseTTAFold3 d_pair 128 inference on the fused path (gate / out biases in the tail), d_pair 64 rows (heads x 32 = 64 / 128) on the fused front design (tri_front64, inference and training): L768 eval d128 830 -> 793 us, d64 x 2 x 32 458 -> 409, RF3 d128 904 -> 800
- **9** (2026-11-17, round 3 part 3): the forward core takes the three-row build at L256 once samples x heads >= 12 (the same bits; d_pair 384 x 12 L256 eval 0.256 -> 0.248 ms ending, 0.243 -> 0.235 starting)
- **10** (2026-11-17, fronts / tails part 2; 9 is the core agent's): the fused d_pair 128 training weight gradients are deterministic by default (per-CTA partials summed in CTA order; FOLDJET_ENGINE_TRIATTN_B200_DETERMINISTIC_WGRAD=0 opts back into fp32 atomics), tri_wgrad in two tensor groups at <= 8 tiles an SM (half the partials; L128 wgrad + slot sum 24.0 -> 22.5 us)
- **11** (2026-11-17, fronts / tails part 3): the bias-only form (use_self_attention=False) runs the ending node's per-head contractions on sm_100a tcgen05 kernels (bidir_sm100.cu bo_pv / bo_dp: one launch for every head instead of a batched GEMM (+ a torch sum for dP) per head; dP a deterministic cluster reduction), the softmax backward's row dot and the LayerNorm parameter partials in one launch each, no zero fill / add for the first sample's weight gradients (measurer, L128: training ending 0.178 -> 0.122 ms, starting 0.137 -> 0.120, eval ending 0.0430 -> 0.0387; native GEMMs at L <= 256, cuBLAS per head above); the wide backward's two weight-gradient GEMMs (G = Dall^T [xhat | 1], dWo = dy_s^T u) in one tcgen05 launch with a cluster split-K reduced in rank order (tallk_sm100.cu) at L128 and d_pair <= 256 and tri_db_rows on a thread per row piece (training L128 d_pair 64 x 4 x 32 0.1226 -> 0.1104 ms, 64 x 2 x 32 0.1060 -> 0.0984, d_pair 256 0.2107 -> 0.2025)
- **20** (2026-11-17, round 3 inference pass): programmatic dependent launches front -> core -> tail (tri_front / tri_front64 / tri_wfront trigger at entry; the head-dim-32 / 64 / 128 cores and tri_tail / tri_tailg / tri_wtail are PDL launches whose set-up, weight and x loads run before griddepcontrol.wait; the same bits; FOLDJET_ENGINE_TRIATTN_B200_PDL=0 launches ordinarily): d_pair 64 x 2 x 32 L128 eval 24.6-26.6 -> 22.5 us, L256 51.2 -> 47.2-48.3, AF3 d_pair 64 L384 153.4 -> 149.5
- **30** (2026-11-17, training tails round 6): the backward's set-up passes (dy o drop, the head-dim-32 core's bias^T, its zeroed dbias accumulator) in one launch (tri_bwd_pre; wide and fused d_pair 128 training), the deterministic slot sum on 16 lanes x 8 loads in flight (measurer, training L128: d_pair 64 x 2 x 32 0.0982 -> 0.0947 ms starting, 0.0996 -> 0.0957 ending; d_pair 128 fused 0.1248 -> 0.1220; d_pair 64 x 4 x 32 -2 %; the same bits except the d_pair 128 parameter gradients' summation order)
- **40** (2026-11-17): merge of 20 (inference PDL chain) and 30 (training tails)
- **41**: the attention cores' dbias (head dim 32 / 64 / 128) deterministic -- the query-side kernel runs consecutive tasks a CTA and writes per-CTA slabs (its first task in a (sample, head, query tile) stores, the later ones reduce-add after the earlier writes completed), summed in slab order by one launch (was a TMA fp32 reduce-add of every task into one buffer: dbias, dx, the LN / bias-projection gradients differed run to run, 91 of 322 checked tensors); no dbias zero fill
- **42** (2026-11-18, round 3 part 7): inference at L = 128 (d_pair 128 x 4 x 32 incl. RoseTTAFold3's gate / out biases; d_pair 64 with heads x 32 = 64 / 128, standard output) runs the whole update in one CTA a pair row (tri_l128_sm100.cu: LN + projections + exact-max softmax core + gate + out-projection + residual; the bias rows made by the CTAs themselves behind a grid barrier of a cooperative launch; FOLDJET_ENGINE_TRIATTN_B200_L128=0 runs the three-kernel chain): module eval L128 d_pair 128 32.8 -> 22.5-24.5 us, d_pair 64 x 2 x 32 22.5-24.6 -> 16.4, d_pair 64 x 4 heads 26.6-28.7 -> 20.5 (output error vs fp32 unchanged)
- **43** (2026-11-18): merge of the inference agent's 42 and the training tails' 41 / 43; training tails round 7 (2026-11-17): the slab sum on 32 columns x 8 slab lanes (L128 7.0 -> 3.7 us), the fused path's bias^T made by tri_gate_bwd's CTAs beyond the tiles (no tri_bwd_pre launch at L128)
- **44** (2026-11-18, round 3 part 9): inference runs the head-dim-32 core build whose bias tile is bf16(bias * log2 e) (the fronts take their bias weight rows times log2 e in fp32: one rounding) and adds it by one mixed fp32 + bf16 add (FHADD, no unpack) in 16-key chunks (TA_HB / TA_CK, no spill); module eval d_pair 128 L1024 1756 -> 1724 us, L2048 12.06 -> 11.71 ms, d_pair 256 L256 151.6 -> 146.0, d_pair 64 x 2 L256 47.1 -> 45.1 (error vs the fp64 gold unchanged, 86 GREEN); training bits unchanged
- **45** (2026-11-18, merge: TriAttn pack on the shared graph-RNG fill_ writer, pack_sm100.cu; same bits)
- **46** (2026-11-18, merge of the inference 44 and the 45 below)
- **47** (2026-11-18, training tails round 8): training at L = 128 on the wide path's d_pair 64 rows (heads x 32 = 64 / 128) runs the fused L128 kernel in a training form (tri_l128_train: q | k | v | g | o saved by TMA stores, base-2 LSE, bias, LN statistics, dropout in the epilogue) instead of tri_front64 -> core -> tri_wtail, and the wide path's head-dim-32 core backward at L = 128 launches as programmatic dependents (d_pair 64 x 2 x 32 L128 training 83.4 -> 77.5 us, 64 x 4 x 32 99.8 -> 92.4)
- **48** (2026-11-18, merge of 47 below and round 3 part 10, inference): the HB core takes 2 (L > 256) or 4 (L <= 256) of every 16 exponential pairs on the FMA pipe (TA_POLY: Cody-Waite + degree-3 polynomial); 16-channel heads on the d_pair 64 front (AF3 / TriangleAttention d_pair 64 x 4) run the TA_D16 core (v carries 1.0 in its padded channel 16, the row sum from the PV GEMM, one QK^T MMA, overflow checked at the drain with an exact recompute of a bad row); training bits unchanged
- **49** (2026-11-18, training tails round 9): the fused d_pair 128 training backward at 512-2048 row tiles (L256-512 at B1) runs tri_head_bwd and tri_wgrad as ONE CTA-split launch (tri_hw_bwd: head_bwd on 60-64 SMs, wgrad on the rest; fewer wgrad slots for the slot sum): step L256 294.7 -> 287.9 us, L384 645.0 -> 633.4, L512 1229.8 -> 1218.4 (starting; ending alike); dx bitwise unchanged, parameter gradients regrouped (<= 1.5e-6 relative), deterministic
- **50** (2026-11-18): merge of 49 (training tails round 9) and 48 (inference round 3 part 10)
- **52** (2026-11-18, merge of 50 below = training 49 + inference 48, and inference part 11) (2026-11-18, round 3 part 11, inference): 16-channel heads (AF3 / TriangleAttention d_pair 64 x 4 x 16) stay compact through the d_pair 64 front, the TA_D16C core (3-D maps whose 32-channel box zero-fills the padding; v's 1.0 written into the landed V tile) and the gate-from-x tail (K = 64): bit-identical outputs, module eval L256 61.4 -> 53.3 us, L384 145.4 -> 122.9, L768 693 -> 627, L1024 1459 -> 1354; the core's bias tile as one 3-D box (same bits); training bits unchanged
- **53** (2026-11-18, training tails round 10): the fused d_pair 128 training backward sums the gate backward's dWo partials in tri_wgrad's idle row warps (fixed CTA order, written in the parameters' dtype) instead of in tri_slot_sum (-1.0 to -1.8 us a step at L128-512; dWo regrouped, deterministic)
- **54** (2026-11-18, merge of training 53 and inference part 12)
- **54** (2026-11-18, round 3 part 12, inference): d_pair 256 / 384 at L128 (the wide chain) run the HB core (bias pre-scaled, FHADD adds, 4 / 16 polynomial pairs): module eval d_pair 256 L128 51.2 -> 49.2 us, d_pair 384 starting 73.7 -> 71.7; default core bits unchanged (TA_ONES row sums on the tensor core, fp16 P: built, measured, off); training bits unchanged
- **56** (2026-11-18, round 3 part 14, inference): 64-channel heads (AF3 d_pair 512 x 8, RF3 64 x 4 x 64, Chai-1 / confidence 256 x 4) run the head-dim-64 core's HB build (the head-dim-32 inference loop: bias pre-scaled by log2 e and added without unpack, offset fixed at the first 32 keys with the overflow guard after the tile instead of a per-chunk running maximum, 2 / 16 polynomial pairs, 16-key chunks): core 4 heads L512 -6 %, L1536 -7 %, L2048 -9 %; outputs change within the standard; training bits unchanged
- **58** (2026-11-18, S90 triattn-inf, inference): the bias-only form (row 188) at one 128 tile (L <= 128, d_pair 128 x 4 heads) runs the fused one-kernel L128 path with zero Wq / Wk (eval L128 34.8 -> 20.5 us)
- **60** (2026-11-18, S90 triattn-inf): bias-only inference at L % 128 == 0, B = 1 (row 188, L >= 256): tri_front writes the v projection as a channel-major plane (LN fused, no y / g / planes GEMM), softmax of the bias, one cuBLAS PV, tri_tailg_pl (gate from x, o read as a plane): eval L256-L768 -26..-33 %
- **62** (2026-11-18, S90 triattn-inf, inference): the d_pair 128 inference tail (tri_tailg, tri_tailg_pl) keeps FOUR x slots (shared memory squeezed: no alignment slack, one LN partial-sum buffer): tail L768 110.6 -> 102.2 us (plane), 107.7 -> 96.3 (token-major), same bits
- **63** (2026-11-18, S90 triattn-train, training): the bias-only single-direction backward writes the LayerNorm input gradient dyln as bf16 (row 188 training step -2.4 .. -3.0 %, accuracy unchanged class)
- **64** (2026-11-18, S90 triattn-inf, inference): the wide tail drain at L <= 256 (d_pair 256 / 384 and the other wide rows) stores 64-column x 32-row boxes (128B swizzle, two TMEM slices a round): d_pair 256 L128 tail 17.0 -> 15.9 us, same bits; 62 (the d_pair 128 tail keeps four x slots: tail L768 110.6 -> 102.2 us)
- **66** (2026-11-18, S90 triattn-inf, inference): the d_pair 256 wide tail at L <= 256 drains with eight warps (two a TMEM quadrant, alternate 32-column slices; no dropout): tail L128 16.2 -> 12.5 us, same bits
- **67** (2026-11-18, S90 triattn-train, training): the core backward's key-side and query-side kernels run as two branches of the captured graph (wide and fused paths; step -1 .. -5 %)
- **69** (2026-11-18, S90 triattn-train, training): the wide backward's dbias slab sum writes the head backward's bf16 dbias rows directly (no tri_db_rows; step -1 .. -4 %)
- **70** (2026-11-18, N2 triattn, inference; TriangleAttention itself is 72): the fused d_pair 128 front's bias projection on the tensor core (kernels/triangle_attention/cuda/b200_sources/triattn_mod_sm100.cu FR_TCB; AF3 / RF3 d_pair 128 inference run it: outputs within one bf16 ulp)
- **72** (2026-11-19, n7 triattn, inference; TriangleAttention itself is 74): the head-dim-32 inference core takes q pre-scaled by scale * log2 e (the q weight rows scaled once, cached; TA_QS) and keeps offset 0 for rows whose first 32 keys stay inside +-24: the logit is two FHADD a key pair (no FFMA2), 5 of 16 exponential pairs on the FMA pipe (TA_POLY, TA_PSUB); outputs within one bf16 ulp of 70 (every AF3 / RF3 / Chai-1 d_pair 128 case runs it)
- **74** (2026-11-19, n9 triattn-b, inference; TriangleAttention itself is 76): the 16-channel-head inference core (TA_D16, d_pair 64 x 4 heads: AF3 / RF3 / Chai-1 d_pair 64 too) takes the QS form from 384 padded tokens up (q pre-scaled by head_dim^-0.5 * log2 e, offset 0 for typical rows, 4 of 16 exponential pairs on the FMA pipe): core -5 .. -9 %, module -3.5 .. -7 % (L384 .. L768), outputs within one bf16 ulp; the head-dim-64 inference core (Chai-1 / RoseTTAFold3 4 x 64 heads) takes it above 512 padded tokens too (q pre-scaled by head_dim^-0.5 * log2 e, 2 of 16 exponential pairs on the FMA pipe: core -4 % at L1024, one bf16 ulp)
- **75** (2026-11-22, b200-nan-fix, inference): the FMA-pipe exponential of the core (ex2_poly2) had no upper clamp; a logit >= 2^129 above the row offset (AF3 / Chai-1 on real targets: 8e4h, L 256) gave garbage / NaN instead of the inf the overflow guard recomputes from; clamped at 128 in the three kernels

### `triton`

- **2** (2026-11-12): row-blocked inference past a whole-pair budget (as `cuda:a100_sm80` 4)

## TriangleAttention

### `version`

- **2** (2026-11-13): the H100 d_pair 128 x 4 heads inference gate in fp32 inside the tail (backend_versions cuda:h100_sm90 4)

### `cuda:a100_sm80`

- **6** (2026-11-14): the A100 row-blocked inference (sm80_wide.forward_rows: OpenDDE's refiner 2976 / 3968, L % 128 != 0) runs the
  whole-pair call's core at the padded L (the rf core at L >= 512, keys up to the last live one): each row's bits equal the whole-pair
  call's (was the 64-key AttnCfg core: within a bf16 ulp). Cases at multiples of 128 up to L2048 keep their path and bits.
- **7** (2026-11-17): as the base class (6): 16-channel heads on the register-resident core from L 256
- **8** (2026-11-19): training (forward_train) passes key_mask=None to the sm_80 attention op: every cuda train call raised before (rows
  recorded the error); inference unchanged

### `cuda:h100_sm90`

- **17** (2026-12-29): colabfold-cuda #1213 (560f103a): the work items of the stream core, the training forward core and the training backward kernels decoded without integer division; the training forward core issues the next sub-step's first bias loads behind the P V product (#1226 idea); the dQ kernel reuses a step's bias words for its second row. Bitwise the same outputs.

- **16** (2026-12-28, further changes under the same number): training: the query-side backward core holds a task's dbias rows in shared memory at S 256 - 512 and has a
  warp-uniform producer role above, the backward front / tail kernel (d_pair 128, 4 x 32) and the core forward are rewritten; inference: the
  fp16-logit core overlaps the exponentials with the P V products at S >= 384 (bitwise the same).
- **10** (2026-11-16): heads of 16 channels (d_pair 64 x 4 heads): half of the exponential pairs of the fp16 core on the FMA polynomial
  (outputs change within the fp16 rounding of P)
- **11** (2026-11-17, 2.5.15): re-measure only: the 2.5.13 fp16 core loop TA_RC (bit-identical, faster on 16 / 32-channel heads) reached
  this class without a bump, so its H100 speed tokens predated it
- **12** (2026-11-18, 3.0.1): training backward, query side from L 512: two warpgroups sum their dbias partials in shared memory (half the
  TMA reduce-adds; dq bitwise unchanged, dbias within fp32 summation order)

- **13** (2026-12-07): the 32- and 16-channel-head cores (triattn_sm90.cu, triattn_h16_sm90.cu incl. the FP8-PV build) write 0 for a
  fully masked row (row sum 0: only a batch-padding element) instead of NaN (the PyTorch reference averages all keys there); every
- **14** (2026-12-23, k1triattn): training at a length that is a multiple of 64 and not of 128 on the fused d_pair = d_hidden = 128, 4-head path (design bucket 64: L 192 / 320 / 448 / 576): the masked-tail kernels of kernels/triangle_attention/cuda/h100_up64.py run the pair as it is (no padded copy of the pair / dy, no cut of the output / dx); module step 1.49-1.71x (L 192 / 320 / 448), accuracy vs float64 as the padded route; lengths at multiples of 128 unchanged (bits)
  other row bitwise unchanged

- **14** (2026-12-15): odd 64-multiple lengths (L % 128 == 64, L <= 960) run the fp16 inference core with native 64-granular tiles
  (triattn_h16_n64d_sm90.cu: two warpgroups share one K / V stage) instead of the tail-tile core on the padded bias: the work of L, not of L + 64
  (outputs change within the fp16 rounding of P; 128-multiples bitwise unchanged)
- **16** (2026-12-28, d1): inference, d_pair 128 x 4 heads: L 64-256 run on colabfold-cuda's exact `flash90K` as its `shortBias200` builds it (module 7-22 % faster), L > 256 on colabfold-cuda's exact 4-row x 3-query-tile stream kernel
  (`streamRows16_4x3K`, P V summed in fp32, `ex2.approx` for every pair): core 0.78-0.93x, module 4-12 % faster; outputs change within rounding
  (fp64 rms equal). The same cores with the gate in their epilogue serve the 32-channel heads of d_pair 64 and 256-512 (module 1-25 % faster at 256-512; not
  d_pair 320 at L 128)
- **16** (2026-12-28, cfp-b5, training): the query-side core backward (L >= 512, ``triattn_bwd_q8_sm90``) stages its per-step dbias partial in shared memory as [col block of 8][row][8 floats] (a 3-D no-swizzle TMA reduce-add box: the 128B-swizzled [row][32] tile had 2-way bank conflicts on every STS.64 / LDS.64) and reads Q / dO as wgmma shared-memory A operands (no A fragments in registers); same arithmetic and order, parameter gradients bitwise equal to 15 (L512 TriangleAttention train step -1.5 %)

### `cuda:5090_sm120`

- **5**: see the base class
- **6** (2026-11-23): the bias-only form (use_self_attention=False): the P v contraction and the out-projection with its residual on
  CUTLASS tiles from L 256 (cuBLAS picks 32 x 32 WMMA tiles there; L 256 inference 204 -> 178 us, Triton 177; within bf16 rounding)
- **7** (2026-12-16): inference at the odd multiples of 64 (L % 128 == 64, L^2 <= 2048^2) runs whole on a 64-query-tile core (sm80/odd64_sm120.cu) with "nn" front / output GEMMs instead of the padded row blocks, and is served for d_pair 64 and the variant path; multiples of 128 unchanged (bitwise); the bias-only form at L 192 / 320 / 448 takes its "nn" planes GEMM

### `cuda:b200_sm100`

- **71** (2026-11-18, N1 triattn, training; the base entry stays 69: only the single-direction bias-only form changes): the bias-only
  paths' LayerNorm forward / backward and gate backward (C = 128, K = 128) on B200 kernels (b200_sources/lnbwd_sm100.cu: loads issued
  together and a row step ahead, 2-4 CTAs an SM, d gamma / d beta column sum in one launch), the dW / dWo GEMMs as graph branches at
  L <= 256 (dW alone above): row 188 training step -4.3 .. -15.4 % (measurer, L128-768) with tuned cublasLt tall-K GEMMs
  (b200_sources/ltmm_sm100.cu, deterministic, not bitwise equal to torch.mm); dx / dO / dG / y bitwise equal.
- **72** (2026-11-18, N2 triattn, inference; the base entry, i.e. AF3 / RF3 / Chai-1, is 70): the d_pair 128 x 4 heads fused path's
  front (tri_front, q / k / v only) computes its bias projection on the tensor core (N = 16 GEMM, bf16 hi + lo weights, fp32 accumulate,
  summed in the drain) instead of FMAs in the LayerNorm warps (the front's critical path: LN 2.8 -> 1.2 us a tile): front -6 us at L512
  (59.4 -> 53.3), module -1.3 .. -2.7 % (L256 .. L1536), outputs within one bf16 ulp of the 71 build (13 of 60 scan cases bitwise equal),
  accuracy GREEN.
- **72** (earlier): see git history of this line
- **74** (2026-11-19, n7 triattn, inference): the base entry 72 (QS core: q pre-scaled by scale * log2 e, FHADD-only logit, 5 of 16
  FMA-pipe exponentials)
- **76** (2026-11-19, n9 triattn-b, inference + training of the bias-only form): the 16-channel-head inference core (TA_D16, d_pair 64 x 4
  heads) takes the QS form from 384 padded tokens up and the head-dim-64 core above 512 (the base entry 74); and the bias-only form's
  tall-K fp32 GEMMs (kernels/triangle_attention/cuda/b200_sources/ltmm_sm100.cu, shared with the Bidirectional module) calibrate against
  a plain fp32 reference, not the TF32 one the measurer enables for the cuda backend: at L768 every cublasLt candidate was rejected
  against the TF32 reference and the dW GEMM fell back to a fp32 cast + TF32 GEMM (training step d_pair 128 use_self_attention=False L768
  2.0 -> 1.2 ms; same bits as before at the other lengths where a candidate passed)
- **77** (2026-11-22, b200-nan-fix): the base entry 75 (ex2_poly2 upper clamp)
- **15** (2026-12-16): no change in this tree (the training kernels for odd multiples of 64 this number was issued for were reverted before release: training takes 128-token buckets)

## TriangleAttentionAF2

### `version`

- **1** (2026-12-14, af2-pair-ops): new class. AlphaFold 2 / AlphaFold-Multimer's triangle attention: :class:`TriangleAttention`'s
  update (the ending node's bias from the transposed pair, which is what ``orientation: per_column`` gives -- the swap happens before
  the LayerNorm) with ``attention/gating_b`` on the gate and ``attention/output_b`` on the out-projection. Both are carried by the H100
  kernels already (they are RoseTTAFold3's biases), inference and training, on the width-generic sm90 path. Widths of the release:
  evoformer and extra-MSA stack d_pair 128 x 4 heads of 32, template pair stack 64 x 4 heads of 16.

### `cuda:h100_sm90`

- **13** (2026-12-29): as TriangleAttention 17 (bitwise the same).

- **12** (2026-12-22, af2-nowg): the width-generic backward skips every parameter gradient (the weight GEMMs `dWo` / `dW`, the gate and
  out-projection bias column sums, the LayerNorm partial sums and the unpad / cast copies) when no parameter of the call requires grad -- a
  design run descends the pair only. The pair gradient is bit-identical. L 256, fwd+bwd, CUDA graph: 731 -> 491 us (starting node), 743 -> 499 us
  (ending node). A call with a parameter requiring grad is unchanged.

## TriangleAttentionAF3

### `version`

- (2026-11-12): the H100 inference core of 64-channel heads (h100_dh) on a 128-query tile from L 384 (outputs bitwise unchanged)
- **3**: the training dropout scale by the H100 Philox kernel (as the base class)

### `cuda:a100_sm80`

- **7** (2026-11-19): as TriangleAttention 8 (training key_mask), base 6 otherwise
- **8** (2026-11-22): as 5090_sm120 6 (shared sm80 source)

### `cuda:h100_sm90`

- **22** (2026-12-29): as TriangleAttention 17 (bitwise the same).

- **21** (2026-12-28, further changes under the same number): training: the query-side backward core holds a task's dbias rows in shared memory at S 256 - 512 and has a
  warp-uniform producer role above, the backward front / tail kernel (d_pair 128, 4 x 32) and the core forward are rewritten; inference: the
  fp16-logit core overlaps the exponentials with the P V products at S >= 384 (bitwise the same).
- **6**, **7**, **8**, **9**: as the base
- **10** (2026-11-16): d_pair 64 x 4 heads of 16 channels: half of the exponential pairs of the fp16 core on the FMA polynomial (outputs
  change within the fp16 rounding of P)
- **11** (2026-11-17, 2.5.13 candidate): d_pair 512 x 8 heads of 64 channels on the fp16 wgmma core (h100_dh: fp16 front, fp16 scores;
  outputs change within rounding, accuracy GREEN)
- **13** (2026-11-18, 3.0.1): training, d_pair 512 x 8 heads of 64 channels: the wgmma bf16 forward core (h100_dh.ext_d64t) and the
  2-row query-side backward (two pair rows a CTA sum their dS in shared memory: bf16 dbias planes S / 2; outputs change within rounding)

- **14** (2026-12-07): the 32- and 16-channel-head cores (triattn_sm90.cu, triattn_h16_sm90.cu incl. the FP8-PV build) write 0 for a
  fully masked row (row sum 0: only a batch-padding element) instead of NaN (the PyTorch reference averages all keys there); every
  other row bitwise unchanged

- **15** (2026-12-15): as TriangleAttention 14 (odd 64-multiple lengths up to 960 on the native-64 fp16 core; 16-channel heads included)

- **19** (2026-12-16): 64-channel heads at odd multiples of 64, inference: LayerNorm and the pair bias in one 64-native pass over the pair (h100_dh.ext_d64_front_n64; outputs bitwise unchanged)
- **20** (2026-12-27): training of the ending node (d_pair 128 x 4 heads, no projection biases) on the fused kernels (front / core / tail / backward read the pair transposed) with the bias flipped between front and core and dbias flipped back, instead of the width-generic path (gradients not bitwise equal to the previous path: other kernels / reduction order; error vs fp64 lower in every tensor, deterministic; inference unchanged)
- **21** (2026-12-28, d1): as TriangleAttention 16 (inference cores on colabfold-cuda's short and 4x3 stream kernels, L >= 64; d_pair 256 x 8 heads included)
- **21** (2026-12-28, cfp-b5, training): as TriangleAttention 16 (query-side core backward: conflict-free dbias staging, Q / dO as shared-memory wgmma operands; bitwise the same gradients)

### `cuda:5090_sm120`

- **6** (2026-11-22): the ending node's training on the wide fused rows engine (flip in sm80_wide.trainable): d_pair 64 L 384 1.885 ->
  1.091 ms; gradients within bf16 rounding
- **7** (2026-12-16): inference at the odd multiples of 64 (L % 128 == 64, L^2 <= 2048^2) runs whole on a 64-query-tile core (sm80/odd64_sm120.cu) with "nn" front / output GEMMs instead of the padded row blocks, and is served for d_pair 64 and the variant path; multiples of 128 unchanged (bitwise)
- **16** (2026-12-16): no change in this tree (the training kernels for odd multiples of 64 this number was issued for were reverted before release: training takes 128-token buckets)
- **15** (2026-12-23, k1triattn): as TriangleAttention 14 (the fused d_pair-128 training route at lengths off the 128 granule)

## _TriangleAttentionFp32Softmax

### `cuda:h100_sm90`

- **20** (2026-12-29): as TriangleAttention 17: the training forward core and backward task decodes (bitwise the same).

- **19** (2026-12-28): training: the core forward of 32-channel heads (`triattn_sm90.cu`): the overflow of the speculative offset is judged once per task (RF3). Inference of the RF3 class (d_pair 128): the core of TriangleAttention 16 (d1).
- (2026-11-12): the H100 inference core of 64-channel heads (h100_dh) on a 128-query tile from L 384 (outputs bitwise unchanged)
- **3**: the training dropout scale by the H100 Philox kernel (as the base class)
- **4**: as the base class (RF3 at d_pair 128)
- **5**: as the base class (RF3 at d_pair 128: the ending node's tail, bitwise the same)
- **6**: as the base class (the fp16 core skips the dead trailing key tiles)
- **7** (2026-11-13): inference on the h100_dh core (64-channel heads) skips the dead trailing 64-key tiles (bitwise the same outputs)
- **8** (2026-11-13): 64-channel heads at L a multiple of 128 on the wgmma core (h100_dh.ext_d64; outputs change within rounding)
- **9**: as the base class (the fp16 core counts the live key tiles from the mask)
- **11**: as the base class (9)
- **12** (2026-11-17, 2.5.13 candidate): 64-channel heads on the fp16 wgmma core (h100_dh; within rounding)
- **13** (3.0.0 tree: training backward query side)
- **14** (2026-11-18, 3.0.1): training: the wgmma bf16 forward core and the 2-row query-side backward of 64-channel heads (within
  rounding)
- **16** (2026-12-16): no change in this tree (the training kernels for odd multiples of 64 this number was issued for were reverted before release: training takes 128-token buckets)

## TriangleAttentionRF3

### `version`

- **3** (2026-11-13): the H100 d_pair 128 x 4 heads inference gate in fp32 inside the tail

### `cuda:5090_sm120`

- **5** (2026-11-19): inference folds the gate bias into the front's shift columns (one plain mm instead of the biased-epilogue addmm:
  4.1 -> 3.0 ms of 12 at L 1024)
- **6** (2026-11-20): d_pair 128 x 4 heads inference splits the front into q | k | v | g (K = 128, N = 512 on cuBLAS' fast 64 x 64 tile,
  shift and gate bias as GEMM biases) and the bias heads (N = 8): 807 -> 520 us of the L 640 call (K = 136 / N = 520 ran 72 TFLOP/s
  against 125); outputs within the bf16 rounding of the shift
- **7** (2026-12-16): inference at the odd multiples of 64 (L % 128 == 64, L^2 <= 2048^2) runs whole on a 64-query-tile core (sm80/odd64_sm120.cu) with "nn" front / output GEMMs instead of the padded row blocks, and is served for d_pair 64 and the variant path; multiples of 128 unchanged (bitwise)

## TriangleAttentionChai1

### `cuda:h100_sm90`

- **16** (2026-12-29): as _TriangleAttentionFp32Softmax 20.

- **15** (2026-12-28): as _TriangleAttentionFp32Softmax 19. Inference with 32-channel heads: the gated cores of TriangleAttention 16 (d1).
- **3**: stays 3: no Chai-1 shape takes the d_pair 128 x 4 heads or the d_pair 256 x 8 heads path
- **4** (2026-11-13): inference with heads of 32 (d_pair 64, d_hidden 128) on the width-generic kernels and the fp16 core (the ending
  node's untransposed output in their out-projection; outputs change within rounding), 64-channel heads skip the dead key tiles
- **5**: the d_pair 256 heads (64 channels) on the wgmma core (L a multiple of 128) (as the parent class 8)
- **7** (2026-11-17): the fp16 wgmma core of 64-channel heads (as the parent class 12)
- **9** (2026-11-18, 3.0.1): as the parent class 14 (training core of 64-channel heads)

- **10** (2026-12-07): the 32- and 16-channel-head cores (triattn_sm90.cu, triattn_h16_sm90.cu incl. the FP8-PV build) write 0 for a
  fully masked row (row sum 0: only a batch-padding element) instead of NaN (the PyTorch reference averages all keys there); every
  other row bitwise unchanged
- **11** (2026-12-16): no change in this tree (the training kernels for odd multiples of 64 this number was issued for were reverted before release: training takes 128-token buckets)
- **14** (2026-12-16): as TriangleAttentionAF3 19 (bitwise)

## TriangleAttentionChai1Confidence

### `cuda:h100_sm90`

- **15** (2026-12-29): as _TriangleAttentionFp32Softmax 20.

- **14** (2026-12-28): as _TriangleAttentionFp32Softmax 19. Inference with 32-channel heads: the gated cores of TriangleAttention 16 (d1).
- **3**: stays 3 (as TriangleAttentionChai1)
- **4** (2026-11-13): the dead key tiles skipped on the h100_dh core (bitwise)
- **5**: the wgmma core of 64-channel heads (as TriangleAttentionChai1 5)
- **7** (2026-11-17): the fp16 wgmma core of 64-channel heads (as TriangleAttentionChai1 7)
- **9** (2026-11-18, 3.0.1): as the parent class 14 (training core of 64-channel heads)
- **10** (2026-12-16): no change in this tree (the training kernels for odd multiples of 64 this number was issued for were reverted before release: training takes 128-token buckets)
- **13** (2026-12-16): as TriangleAttentionAF3 19 (bitwise)

## BidirectionalTriangleAttention

### Unattributed notes

- (2026-11-10): the sm_80 build of the H100 path
- (2026-11-12): its sm_120a build

### `cuda:5090_sm120`

- **2** (2026-11-23): the starting direction's P v and the out-projection with its residual on CUTLASS tiles from L 256 (L 512 inference
  1.74 -> 1.44 ms; within bf16 rounding)

### `cuda:b200_sm100`

- **1** (2026-11-16): the same glue / gate-backward sources built for sm_100a (b200_bidir)
- **2** (2026-11-17): no batch-buffer copy of the LayerNorm input gradient at B = 1
- **3** (2026-11-17): 2.5.12's fused tails / planes kernels built for sm_100a (L768 eval 0.727 -> 0.643 ms, training 2.04 -> 1.97 ms)
- **4** (2026-11-17, triattn fronts / tails part 3): the ending direction's per-head contractions (O_e, dV_e, dP_e) on sm_100a tcgen05
  kernels, one launch each for every head (bidir_sm100.cu; dP a deterministic cluster reduction), the softmax backward's row dot and the
  LayerNorm parameter partials in one launch each (measurer, L128 training 0.196 -> 0.139 ms, eval 0.0551 -> 0.0490; L256 training
  0.352 -> 0.311; native GEMMs at L <= 256)
- **5** (2026-11-18, N1 triattn, training): the LayerNorm forward / backward and gate backward (C = 128) on B200 kernels
  (b200_sources/lnbwd_sm100.cu, shared with the single-direction bias-only path of TriangleAttention), the dW / dWo GEMMs as graph
  branches at L <= 256 (dW alone above), outputs and gradients bitwise equal
- **6** (2026-11-19, n9 triattn-b, training): the tall-K fp32 GEMMs (ltmm_sm100.cu) calibrate and fall back against a plain fp32
  reference with TF32 switched off (the measurer allows TF32 for the cuda backend: at L768 every cublasLt candidate failed the TF32
  reference and dW took a bf16 -> fp32 cast + TF32 GEMM; training step L768 3.27 -> 1.89 ms, bitwise deterministic, graph == eager)

## TriangleMultiplication

### triton (2026-12-29)

- **2** (all cards without a key of their own; per-card triton keys +1): the Triton LayerNorm statistics (`layernorm_linear/triton/stats`, `te_style`, `adaln/triton` inference / training / ln_strided, `layernorm/triton/transpose`) sum x minus the first tile's mean (variance clamped at 0), single-tile rows exact two-pass (colabfold-cuda da15199c; GREEN vs fp64 on large-mean rows that were NaN or wrong; bits change on every row). H100 launch tables re-pretuned.

### Unattributed notes

- (2026-11-10): rewired to the model kits
- (2026-11-11): A100 inference pack read by captures
- **3**: A100 D64 persistent front (k1w64)

### `anthropic`

- **3** (2026-11-13): the sealed CUDA-13 rows served wherever the driver loads them

### `anthropic:a100_sm80`

- **4** (2026-11-13): measured on the A100 kit stack (CUDA-13 compat driver library: trimul_native's sm_80 row native)

### `cuda:a100_sm80`

- **4**: k1w64 / k3w
- **5**: k3s
- **6**: D64 hidden 128 k1t
- **7**: inference contraction bounded by the mask's live extents on the measured L2048 cells (bitwise the same)
- **8** (2026-11-14): inference fronts: D256 k1tw (statistics in-kernel), outgoing planes written transposed (A^T B contraction), D64
  hidden 64 k1t from L 640

### `cuda:h100_sm90`

- **11** (2026-12-28, further changes under the same number): D128 training: one launch casts, packs and folds, and the K1 / K3 run the inference bodies
  (`h100_single_forward`; y not bitwise the previous); the backward B1 overlaps two tiles on specialised warpgroups, the B7 ring is deeper;
  inference: K1 / K3 on independent warpgroups with resident weights and programmatic dependent launch (bitwise the same).
- **2** (2026-11-12): inference planes past 8 GiB (OpenDDE refiner, d_pair 384 at 2976 / 3968) run K1 + the contraction in two halves of
  the hidden channels
- **3** (2026-11-12): the training row-dropout scale by the H100 Philox kernel in one launch (the same bits as the torch draw) and the
  small-L inference K1 / K3 tiles of the TriMul table (trimul_inproj h100_sm90 version 4)
- **5** (2026-11-13): deterministic training backward at D256-512 (W_o column sums and the wide LayerNorm dgamma / dbeta by per-block
  partials reduced in block order, no atomics)
- **6** (2026-11-13): the D256 port's K1 in n128 weight blocks (schedule 1, eight-slot ring) and its inference K3 with the weights in a
  ring of their own (k3.cu WSTAGES 3); outputs bitwise unchanged
- **7** (2026-11-13): the D256 K1 streams the z tile and packed, halved weight blocks through one ring (schedule 6) and gates with one
  FMA per value: planes within 1 bf16 ulp of version 6 (module version unchanged: only this backend's bits move)
- **8** (2026-11-15): the any-L inference K3 (D64 / D128) built with the k3.cu pipeline macros K3_XSPF / K3_XEARLY / K3_DESC / K3_EPI2
  (bitwise unchanged)
- **10** (2026-12-15, len64 row-pad): one-direction D128 inference takes the any-L (row-pad) form at L64 / 256 / 384 / 512 / 640 for one sample (0.94-0.97x the token-flat route; L128 stays token-flat, 1.06x there) and for B samples (L % 16 == 0) at every L from 64 (0.80-0.99x); outputs differ at bf16 level from version 9 (fp64 rms 2 % lower, max equal or lower)
- **9** (2026-12-15, eng-bgpair): an fp32 pair on the H100 (inference, no grad, D64 / D128, hidden = width): K1 + K3's update-only member (`trimul_h100.update_only_inference`) on a bf16 copy of the pair, the update added in fp32 (the residual is not rounded to ulp(|pair|)); a bf16 pair is unchanged
- **10** (2026-12-23, r5trimul, training): the row-padded D256 one-direction training form (`trimul_h100.update_rowpadded`, any L off the 128 granule) reads and writes the UNPADDED pair: masked-tail K1 / K3 (3-D TMA maps over the real extents) and gate / LN_in backward rows (`h100_b200style_unpad`), no pad / cut copies; outputs, input and parameter gradients bit-identical to version 9; ef2inv captured step 1.118x
- **11** (2026-12-23, k2trimul, training): the one-direction D128 / D64 native training kernels run a length that is a multiple of 64 at its own area (`trimul_h100.training_granule`: `h100_single.Plan` took `n % 128`, the kernels are exact at `n % 64 == 0`; design buckets of 64 tokens no longer pad to the 128 grid, off-grid lengths pad to the 64 grid): outputs and dx bit-identical to the 128-grid padding, parameter gradients equal up to fp32 accumulation order (rms / max vs float64 within 1.1x of the padded run); module fwd+bwd 1.63-1.84x at L192-576, Mosaic captured step (design bucket 64) 212.3 -> 180.5 ms (1.176x)
- **12** (2026-12-28, d2): incoming inference at L 320, 1152, 1216, 1408 and 1472: K1 reads the pair transposed, so the contraction runs in the outgoing form
  (outputs bitwise unchanged; L 1216 / 1408 about 4 % faster, the other three about 1 %).
- **12** (2026-12-28, b4): D128 training: the LayerNorm passes of the single-direction output / B1 kernels (single_output.cu: tri tile read and written through conflict-free 32-bit token-pair accesses, `B1_LNCF`) -- the per-token fp32 sums in another order, so the bits differ from 10 within the fp32 summation noise (fp64 error unchanged); single_b1 -11.7 % (L512), single_output -10 %, PairformerBlock L512 train graph -1.1 %

### `cuda:5090_sm120`

- (2026-11-12): the sm_80 sources built for sm_120a
- **2** (2026-11-13): sm_120 k1w / k3w launch choices, backward GEMM calls per shape
- **3** (2026-11-19, re-measure only): D64 hidden-128 inference front k1w64 up to L 256 and k3w ZPRE at L 128 (bitwise the same
  outputs, module -10 % at L 128, -6 % at L 256)
- **4** (2026-11-19): training forward keeps p' only (g' recomputed from x_n in the backward: -36 MiB a TriMul at L 384), D64
  hidden-128 inference k1w64 one-buffer form (two CTAs an SM) with its epilogue pipelined per 16-row block, the 64 x 64 plane-GEMM tile
  at hidden 128, L 128 / 256 (inference planes bitwise unchanged; training: p' bitwise, g' within bf16 noise)
- **5** (2026-11-19, 2): inference at D 64 / 128 with in-kernel statistics fills the SM: k3s (50176 B, was 50688: one CTA an SM) and
  k3w BN 64 for D 128 (two 50176 B CTAs) run two an SM, k1t hidden 128 keeps its statistics in registers (32768 B, three an SM); bitwise
  outputs, re-measure only
- **6** (2026-12-16): inference at the odd multiples of 64: the plane contraction takes the 64 x 64 tile of `contract_tuned.cu`, which divides them (L 576 / 704 were cuBLAS, 32 x 32 WMMA kernels at 576; L 192 / 320 / 448 had tiles with a dead half): length cliff at 576 1.2-1.9 -> <= 1.07

### `cuda:b200_sm100`

- **1** (2026-11-16): the B200 sm_100a TriMul (kernels/integrations/trimul_b200, from b200/ladder-final)
- **2** (2026-11-17): the LayerNorm-folded projections (b1s / b1g Wp'; D256+ inference Wp' / Wg') rounded once from the stored (fp32
  master) weights, not their bf16 casts: the D64 / D128 YELLOW weight gradients come back inside tolerance
- **3** (2026-11-17, B200 vs H100 round): inference graphs read the eager weight forms (no forms launch per replay); the row-dropout
  scale in one kernel; RoseTTAFold3's length factor formed in the forms launch (D64 / D128, one sample); D256+: k3w with 8 epilogue
  warps, a tile-grouped schedule, packed f32x2 epilogue arithmetic and a one-MUFU (tanh) gate; D256 k1w computes its own LayerNorm
  statistics (no k1w_stats pass)
- **4** (2026-11-17): D64 / D128 k3g -- accumulators double buffered and the training xn save through staging tiles at D64 (no x reload), LN_out on warps 8-11 at hidden == pair; b7m x / dy tiles double buffered
- **5** (2026-11-17): programmatic dependent launches (PDL) -- k3g after the contraction at one tile per CTA (set-up, x / weight loads, LN_in overlap the GEMM; its epilogue on two warp groups), forms / k1w / b1s / b7m / grad_reduce / drop_scale in training; D64 eval L128 20.4 -> 18.4 us
- **6** (2026-11-17): D256-512 training -- the six weight casts and the packed [W1; Wg] in one launch (wide_forms), the ten parameter gradients in one launch (wide_grad_pack; was ten copies + four elementwise launches), the gate backward on 888 blocks with 1024-thread column sums (was 2220 blocks and a 7-17 us column sum), S1 / S2 zeroed by one memset; D256 training L128 0.251 -> 0.177 ms, D384 0.334 -> 0.261, bidirectional D256 0.316 -> 0.241; inference D256-512: wide_ln_stats -> k3w as programmatic dependents (D384 eval L128 0.0552 -> 0.0532 ms, bidirectional D256 0.0531 -> 0.0511); D64 / D128 training: grad_reduce on 16 warps (D64 L128 69.8 -> 67.7 us); the L512 x 64-plane / L640 x 128-plane contractions through measured cuBLASLt configurations (LT_B200: D64 L512 training 0.2950 -> 0.2910 ms)
- **7** (2026-11-17): D64 one-direction training -- the unified B1 (b1s.cu b1u_kernel: front epilogue and LN_out backward in one CTA, dPr in shared memory; no L2 ring, ring flags or cooperative launch; tri / (xn | dy) rings 4 / 3 deep, Wg halved in shared memory for the gate tanh): D64 L384 training 0.1845 -> 0.1702 ms, L512 0.2895 -> 0.2582, L640 0.4434 -> 0.4056
- **8** (2026-11-17): inference at small L -- the contraction by ctr.cu (tcgen05, one programmatic-dependent launch for both directions, triggering k3g at entry; bitwise cuBLAS) in the measured cells (bidirectional L128 D64 26.5 -> 22.4 us, D128 32.6 -> 28.6, D256 51.0 -> 49.0, D64 L256 44.9 -> 43.0; one direction D128 L128 26.5 -> 24.4); k3g keeps a whole Wp resident instead of re-streaming it per tile (D64 hidden 128 L256 eval 42.8 -> 40.9 us); k1w_stats -> k1w as programmatic dependents at D384 / D512 (k1w loads x and its weights before the wait)
- **9** (2026-11-17, training pass 2): D64 hidden 128 / bidirectional D64 training on the unified B1 at H = 128 (b1s.cu b1v_kernel: A^T on 128 TMEM lanes, dnr in a two-slot ring of 64-channel halves; was the ring b1s): L384 0.2572 -> 0.2305 ms; the contraction backward of D64 / D128 training in one tcgen05 launch at L <= 256 (b7m.cu cgb_kernel; bidirectional D64 L256 0.1547 -> 0.1446); b1u db_o from shared memory and early PDL triggers in b1u / b1v / cgb (RF3 D64 L256 0.1096 -> 0.1036)
- **11** (2026-11-17, training part 3; 10 is the inference agent's): D128 one-direction training at L128 on the unified B1 at C = 128 (b1g.cu b1w_kernel: front epilogue and LN_out backward in one CTA, dnr in G's TMEM columns; no ring, flags or cooperative launch) with coalesced partial stores: D128 L128 0.1097 -> 0.097 ms; the row-dropout scale made by the forms launch from the reference draw (one launch fewer a training call); b1u / b7m partial stores coalesced
- **20** (2026-11-17, r3-trimul inference pass 6): D64 inference at L128 / L256 on M = 64 tcgen05 tiles (k1h.cu front, k3h.cu output; b200_infer.M64_CELLS: bidirectional D64 L128 22.4 -> 20.4 us, D64 L256 34.4 -> 32.9, bidirectional D64 L256 43.2 -> 42.1, hidden 128 L128 22.4 -> 21.6, L256 41.6 -> 41.0 (mean of graph replays))
- **30** (2026-11-17, training part 4; 20+ are the inference agent's): the D64 / D128 training forward's contraction by ctr.cu in its measured cells (bidirectional L128 D64 72.8 -> 68.8 us, D128 141.0 -> 136.4; one direction L128 at 128 contracted channels), b7m's LN_in backward in the MMA fragment layout with the dgi / dbi column sums reduced once per CTA (D64 L256 training 0.0975 -> 0.0933-0.0954 ms, L512 0.2572 -> 0.2408, hidden 128 L256 0.1343 -> 0.1321)
- **40** (2026-11-17): merge of training 30 and inference 20
- **41** (2026-11-17, training part 5): b1u / b1v loaders issue each tile's TMA loads from four lanes (D64 hidden 128 L128 training 0.0687 -> 0.0667 ms, D64 L256 0.0954 -> 0.0934)
- **43** (2026-11-17, training part 6): the dropout draw made inside the forms launch (Philox, torch.rand's bits; the rand launch removed), the graph RNG prologue's two fills as one programmatic launch, b7m's extra CTAs on free SMs sum the B1 partials at L128 (same bits; D64 L128 training 0.0564 -> 0.0552 ms, hidden 128 0.0687 -> 0.0675)
- **44** (2026-11-17, r3-trimul inference pass 8): k1w issues its weight ring from two warps at D >= 256 and reads the D >= 256 inference front packed (one [128][64] TMA box a slot, b200_infer.pack_front in the forms); D <= 128 keeps every weight K-block resident when they fit the ring; the same bits (eval L128 D384 60.4 -> 57.3 us, D512 85.2 -> 78.8, D256 40.0 -> 38.6-39.2, bidirectional D256 53.4 -> 51.4, D256 L256 98.5 -> 94.1; D128 L256-768 -0.4 to -1.3 %)
- **45** (2026-11-18, training part 7): the graph RNG prologue writer is the one B200 fill_ override shared with TriangleAttention (kernels/_graph_rng_sm100; before, the family registering last served only its own graphs: TriMul D64 L128 training 0.0588 -> 0.0561 ms in a process holding both; the same bits)
- **46** (2026-11-18, r3-trimul pass 9, inference): D64 one direction hidden 64 at L = 128, B = 1 runs the whole update in one cluster launch (tf_sm100.cu: front -> plane-row block counters -> contraction by the output tokens' CTAs (mma.sync, 4-CTA clusters, t through DSMEM bulk copies) -> LN_out + Wo + gate + residual; TRIMUL_B200_L128=0 runs the chain); eval L128 20.4 -> 16.2 us both directions, output error vs fp64 equal to the chain's; training bits unchanged
- **47** (2026-11-18, training part 10): b7m flushes its dW1 partial by TMA stores (the copy-out ran on the LSUs against the LN_in backward; bitwise: D64 L128 training 0.0560 -> 0.0552 ms, L256 0.0949 -> 0.0923) and, at 128 contracted channels (NCH 4), splits the last tile's LN_in backward rows over warps 12-15 and the idle warps 0-3 (dgi / dbi summed in a new fixed order, 2e-7 relative; hidden 128 L128 0.0702 -> 0.0679, bidirectional D64 L128 0.0701 -> 0.0680)
- **48** (2026-11-18, r3-trimul pass 10, inference): the D64 L128 one-launch kernel (tf_sm100.cu) loads its x tile with coalesced ld.global as its first instructions (no TMA box) and releases the planes with one fence a CTA (CUPTI 12.6 -> 12.1-12.5 us; the same bits)
- **49** (2026-11-18, training part 11): D64 one-direction L128 one-sample training forward in one cluster launch (tf_train_sm100.cu, the inference tf_sm100.cu plus the backward's saved set; a programmatic dependent of the forms launch, dependents triggered at the epilogue); outputs within 1-2 bf16 ulps of the chain, deterministic; b7m loads each dA chunk as one TMA box (B7M_DA1, bitwise)
- **50** (2026-11-18, merge of 49 training part 11 and inference pass 12)
- **50** (2026-11-18, r3-trimul pass 12, inference): D >= 256 from L384 on, k3w computes the LN_out statistics from its own t stages (four statistics warps, pivot-shifted sums + Chan merge; no wide_ln_stats launch; error vs fp64 equal to the ln_stats chain, deterministic); L <= 256 unchanged; k3w reads its per-channel epilogue vectors with ld.shared (was generic LD; same bits, training too)
- **52** (2026-11-18, r3-trimul pass 13, inference): D >= 256 at L128 (one token tile a CTA) -- k3w computes the LN_out statistics itself on the tile-grouped schedule (no wide_ln_stats launch; bidirectional D256 L128 50.1 -> 47.4 us, D384 55.7 -> 54.5), k1w a third weight issuer (warp 0 after its x stream; the same bits); training bits unchanged
- **54** (2026-11-18, r3-trimul pass 14, inference): the LN_in-folded k1w front (raw x into TMEM by tcgen05.cp, statistics in parallel, one K16 correction MMA per chunk; b200_infer.fold_cell: D128 with the k3w output, D256 / D384) and the D128 output on k3w (K3W_D128_CELLS)
- **56** (2026-11-18, r3-trimul pass 15, inference): D64 output on k3hf (both LayerNorms folded at M = 64, MMAs on raw x / t as they land, double-buffered accumulators and t; L128-1024), D64 front on the LN_in-folded k1w at L256 / L384 one direction, k3w multiplies x before its griddepcontrol.wait with ctr triggering it after its own wait (L128: D128, D >= 256), ctr for one direction D256-512 / bidirectional D384 L128; training bits unchanged
- **57** (2026-11-18, S90 trimul-train, training): D256-512 training: the dropout draw and its scale in the wide forms launch (bitwise the torch draw), the three column sums in one launch (colsum3), gate_bwd as a row per warp (no atomics / zeroing) and lnout_bwd with 16 channel rows per block (reordered fp32 sums: ln / bias gradients and bf16 dx within the standard, bitwise run to run); inference bits unchanged
- **58** (2026-11-18, S90 trimul-inf, inference): the front writes its channel-major planes as 128-byte rows ([64 ch][64 tok] SW128 boxes, a warp pair per box) for D <= 256 instead of 64-byte rows: D64 L1024 front 102.7 -> 79.0 us, L2048 548 -> 328 us; same bits
- **60** (2026-11-18, S90 trimul-inf part 2, inference): k3hf (D64 hidden-64 output) runs three CTAs an SM with one 128-column accumulator buffer (k3hf_kernel<C, H, 3>): same bits, D64 L384-2048 -2.5 to -4.4 %
- **61** (2026-11-18, S90 trimul-train part 2, training): D256-512 backward: ln_apply, the dWp GEMM and the dW1 GEMM on a side stream beside the input-gradient chain, k1wb requests the next da box as soon as the current one is read (same kernels / values, bitwise the same outputs; module graph -1 .. -3 % at D256 L256-L512, level at L128)
- **64** (2026-11-18, S90 trimul-inf part 4, inference): k3hf's epilogue adds the residual as one packed bf16x2 add (add.rn.bf16x2 on the two bf16 words; fewer instructions per element): D64 L1024 kernel 96.6 -> 93.6 us, fp64 errors unchanged
- **66** (2026-11-18, S90 trimul-inf part 6, inference, combined with training 65 = S90 trimul-train part 3: k3g keeps three x tiles in flight in training): k3g (D128 output) adds the residual as one packed bf16x2 add and keeps four tri-tile half slots (the next tile's t lands during this tile's LayerNorm): D128 L768-1536 kernel -5 to -10 %
- **68** (2026-11-18, S90 trimul-inf part 7, inference): k3w (D256-512 output) adds the residual as one packed bf16x2 add: D256 L1024 kernel 578 -> 560 us, D384 L768 519 -> 487, D512 L512 355 -> 349
- **70** (2026-11-18, S90 trimul-inf part 9, inference): k3w's four per-channel fold vectors are read as 128-bit broadcasts (half the shared-memory wavefronts): D512 L512 341-352 -> 324 us, D256 / D384 level
- **72** (2026-11-18, S90 trimul-inf part 11, inference): k1w (D128-D512 inference fronts) loads the packed weights as 3-D boxes of two K-blocks (32 KB per TMA op instead of 16 KB: the per-SM TMA op rate, not the lane count, bounds the weight stream): module D128-D512 L128-L512 -4 to -9 %, same bits
- **73** (2026-11-18, S90 trimul-train part 4, training): D256-512 training at L >= 384: the LN_out statistics computed inside k3w (the inference OST warps) and saved for the backward: no wide_ln_stats launch (k3w D256 L512 209 + 28 -> 220 us); the statistics differ in the last bits (pivot-shifted sums), outputs within the standard, bitwise run to run
- **74** (2026-11-18, S90 trimul-inf part 12, inference): k1w (D128-D512 inference fronts) loads the packed weights as 3-D boxes of two K-blocks (32 KB TMA ops, shift / mask ring indexing): module D128-D512 L128-L512 -4 to -9 %, same bits
- **75** (2026-11-18, S90 trimul-train part 5, training): one-direction b7g source groups by length (L384 21, L512 20, L768+ 22; L512 train step -2 %; the dW1 group partials regroup, bits of dW1 differ from 73 (deterministic, accuracy class unchanged))
- **76** (2026-11-19, n1-trimul, inference): ctr contraction also in the (L256, hidden 128) and (L256, bidirectional, 128) cells (D64 hidden 128 L256 -5 %, bidirectional D128 L256 -5.8 %), bitwise the cuBLAS products
- **77** (2026-11-19, n1-trimul, training): b7g source EW warps split by tile parity at L256 / L512 (bitwise the same results), k3g LN_in statistics in one pivot-shifted pass (training and inference; sustained step -0.25..-0.5 % at the power cap); D128 one-direction backward on the unified b1w up to L256 (B1W_MAX_L 128 -> 256; L256 step -4.3 %), same kernel, bits of the L256 step differ in the order of the per-CTA sums
- **78** (2026-11-18, n2-trimul, inference): k3w epilogue without the constant dropout-scale multiply when there is no dropout (the same bits; k3w body D256 L128 -8 %); k3w (D256 one direction): the next item's per-channel vectors and mu_i / rs_i prefetched, the output store issued by the residual-loader warp, two residual / output tiles (L128 -0.4 us, L256 -3 %, L384-L1024 -4..-6 %), ctr at L128 with 384 or more items (D384 / D512 / bidirectional D256) as two CTAs an SM (single-stage ring: D512 L128 -2 %), results bitwise the same as 77

## TriangleMultiplicationAF2

### `version`

- **1** (2026-12-14, af2-pair-ops): new class. AlphaFold 2 / AlphaFold-Multimer's triangle multiplicative update in its fused form
  (``fuse_projection_weights=True``, which every Multimer v3 block selects): the bias-free statements of
  :class:`TriangleMultiplication` with ``projection/bias``, ``gate/bias``, ``output_projection/bias`` and ``gating_linear/bias``.
  ``pytorch`` only: no engine TriMul kernel of any card carries a per-channel constant on the four projections, and no exact fold into
  the weights or into LN_in's affine survives bf16 (see the class docstring). ``load_af2_fused`` takes the released
  ``[d_pair, 2 * d_hidden]`` matrices and exchanges the halves for the incoming direction (AlphaFold 2's ``kjc,kic->ijc``).

### `cuda:h100_sm90`

- **1** (2026-12-14, trimul-bias): first cuda backend. The H100 K1 / K3 and B1 / B7 carry the four vectors in their ``BIAS``
  instantiations (name field ``_c1``): ``K1Params.bias_g`` / ``bias_p`` per plane channel and ``K3Params.bias_og`` / ``bias_o`` per
  output channel are added to the fp32 wgmma accumulators before ``sigmoid(g) p m``, and the backward's two extra column sums (B1's
  over the output preactivation gradients, B7's over the front's) ARE the bias gradients. A separate instantiation per kernel, so
  every bias-free TriMul is unchanged byte for byte. d_pair = d_hidden = 128 (AlphaFold-Multimer's own width), bf16, inference and
  training; the biased inference always takes the packaged K1 / K3, since neither the port's row-padded form nor its folded K3 has a
  slot for a constant.
- **2** (2026-12-14, trimul-bias-d64): d_pair = d_hidden = **64** as well -- AlphaFold 2's TEMPLATE PAIR STACK. Inference is the same
  packaged K1 / K3 family, instantiated at (64, 64) for the tiles that width's table selects. Training is a DIFFERENT family
  (``h100_uni_d64_b200gate``: packaged K1, ``save_k3_d64``, B1 / B2 / finish) and has its own ``_c1`` members: B1 folds the two
  output constants into ``pb`` / ``gb``, the per-output-channel constants it already stages, so its tile loop is untouched and its
  existing ``dpsum`` / ``dglsum`` column sums ARE the two output bias gradients; B2 stages the front's four permuted and gate-halved
  with W1 and reduces their column sums with one extra ``m64n8k16`` per weight block against a resident ones tile, past
  ``b2::SMEM``. B = 1 (the preparation builds the fp32 pair mask from one sample). No bias-free kernel of either width changes.
- **3** (2026-12-14, trimul-update-only): ``forward(..., residual=False)`` returns the block's UPDATE instead of
  ``pair + update``, on both backends. The pair is a residual stream and ``bf16(pair + update)`` resolves the update only to
  ``ulp(|pair|)``; over 48 evoformer blocks that costs the design gradient its direction (cosine 0.998 -> 0.837 against JAX, control
  0.988). The update leaves K3's own fp32 accumulator with the output bias on it, rounded once to its own magnitude. Update-only
  members of the same cubins: ``tmn_k3_..._c1_u`` (inference, both widths, the existing ``UPD`` parameter), ``save_k3_c1u`` (both
  training forwards -- ``NORESID``, not ``UPD``: the save-K3's bulk-store training epilogue asserts ``!UPD``, so only the residual
  READ is dropped and the staged ``zr`` stays zero) and, for ``dx`` without the identity term, ``b7_joint_c1u`` (D128) /
  ``uni64_b2w_*_c1u`` (D64). Every parameter gradient is ``torch.equal`` either way; ``residual=True`` runs the same members it ran
  at 2, proved by a SASS diff of every touched compilation unit against HEAD (``af2engine/scripts/r10_sass.py``), so no existing
  cell moves. The update-only K3 lookup refuses loudly rather than falling back to the residual form
  (``k3(..., require_update=True)``).
- **4** (2026-12-23, k2trimul, training): as TriangleMultiplication 11 (the biased D128 / D64 training route at multiples of 64; `af2_training_pad_serves` pads to the 64 grid)

## TriangleMultiplicationRF3

### triton (2026-12-29)

- **2** (all cards without a key of their own; per-card triton keys +1): the Triton LayerNorm statistics (`layernorm_linear/triton/stats`, `te_style`, `adaln/triton` inference / training / ln_strided, `layernorm/triton/transpose`) sum x minus the first tile's mean (variance clamped at 0), single-tile rows exact two-pass (colabfold-cuda da15199c; GREEN vs fp64 on large-mean rows that were NaN or wrong; bits change on every row). H100 launch tables re-pretuned.

### Unattributed notes

- (2026-11-10): sm_80 paths
- **3**: the inference pack read by captures
- **4**: A100 D64 persistent front (k1w64)

### `anthropic`

- **3** (2026-11-13): the sealed CUDA-13 rows served wherever the driver loads them

### `anthropic:a100_sm80`

- **4** (2026-11-13): measured on the A100 kit stack (CUDA-13 compat driver library: trimul_native's sm_80 row native)

### `cuda:a100_sm80`

- **6**, **5**: as its 6 / 5, 4
- **7**: as its 7 (the bounded contraction)
- **8** (2026-11-14): as TriangleMultiplication's 8 (D64: transposed planes, k1t)

### `cuda:h100_sm90`

- **6** (2026-12-28, further changes under the same number): D128 training: one launch casts, packs and folds, and the K1 / K3 run the inference bodies
  (`h100_single_forward`; y not bitwise the previous); the backward B1 overlaps two tiles on specialised warpgroups, the B7 ring is deeper;
  inference: K1 / K3 on independent warpgroups with resident weights and programmatic dependent launch (bitwise the same).
- **2** (2026-11-12): the training row-dropout scale by the H100 Philox kernel, the small-L inference tiles of the TriMul table
- **3** (2026-11-13): fp32-master weight casts once per parameter version
- **4** (2026-11-15): as TriangleMultiplication 8 (K3 pipeline macros, bitwise unchanged)
- **5** (2026-12-15): as TriangleMultiplication 10 (D128 row-pad route table)
- **5** (2026-12-23, k2trimul, training): as TriangleMultiplication 11 (the one-direction D128 / D64 training route at multiples of 64)
- **6** (2026-12-28, d2): as TriangleMultiplication 12 (incoming inference in the outgoing form).
- **6** (2026-12-28, b4): as TriangleMultiplication 12 (D128 training LayerNorm passes of single_output.cu)

### `cuda:5090_sm120`

- (2026-11-12): the sm_80 sources built for sm_120a
- **2** (2026-11-13): sm_120 k1w / k3w launch choices, backward GEMM calls per shape
- **4** (2026-11-19): training forward keeps p' only (g' recomputed from x_n in the backward: -36 MiB a TriMul at L 384), D64
  hidden-128 inference k1w64 one-buffer form (two CTAs an SM) with its epilogue pipelined per 16-row block, the 64 x 64 plane-GEMM tile
  at hidden 128, L 128 / 256 (inference planes bitwise unchanged; training: p' bitwise, g' within bf16 noise)
- **5** (2026-11-19, 2): inference at D 64 / 128 with in-kernel statistics fills the SM: k3s (50176 B, was 50688: one CTA an SM) and
  k3w BN 64 for D 128 (two 50176 B CTAs) run two an SM, k1t hidden 128 keeps its statistics in registers (32768 B, three an SM); bitwise
  outputs, re-measure only
- **6** (2026-12-16): inference at the odd multiples of 64: the plane contraction takes the 64 x 64 tile of `contract_tuned.cu`, which divides them (L 576 / 704 were cuBLAS, 32 x 32 WMMA kernels at 576; L 192 / 320 / 448 had tiles with a dead half): length cliff at 576 1.2-1.9 -> <= 1.07

### `cuda:b200_sm100`

- **1** (2026-11-16): the B200 sm_100a TriMul (kernels/integrations/trimul_b200, from b200/ladder-final)
- **2** (2026-11-17): the LayerNorm-folded projections (b1s / b1g Wp'; D256+ inference Wp' / Wg') rounded once from the stored (fp32
  master) weights, not their bf16 casts: the D64 / D128 YELLOW weight gradients come back inside tolerance
- **3** (2026-11-17, B200 vs H100 round): inference graphs read the eager weight forms (no forms launch per replay); the row-dropout
  scale in one kernel; RoseTTAFold3's length factor formed in the forms launch (D64 / D128, one sample); D256+: k3w with 8 epilogue
  warps, a tile-grouped schedule, packed f32x2 epilogue arithmetic and a one-MUFU (tanh) gate; D256 k1w computes its own LayerNorm
  statistics (no k1w_stats pass)
- **4** (2026-11-17): D64 / D128 k3g -- accumulators double buffered and the training xn save through staging tiles at D64 (no x reload), LN_out on warps 8-11 at hidden == pair; b7m x / dy tiles double buffered
- **5** (2026-11-17): programmatic dependent launches (PDL) -- k3g after the contraction at one tile per CTA (set-up, x / weight loads, LN_in overlap the GEMM; its epilogue on two warp groups), forms / k1w / b1s / b7m / grad_reduce / drop_scale in training; D64 eval L128 20.4 -> 18.4 us
- **6** (2026-11-17): grad_reduce on 16 warps; the L512 x 64-plane / L640 x 128-plane contractions through measured cuBLASLt configurations (LT_B200; RF3 D64 L512 training 0.2918 -> 0.2880 ms)
- **7** (2026-11-17): D64 one-direction training -- the unified B1 (b1s.cu b1u_kernel: front epilogue and LN_out backward in one CTA, dPr in shared memory; no L2 ring, ring flags or cooperative launch; tri / (xn | dy) rings 4 / 3 deep, Wg halved in shared memory for the gate tanh): D64 L384 training 0.1845 -> 0.1702 ms, L512 0.2895 -> 0.2582, L640 0.4434 -> 0.4056
- **8** (2026-11-17): inference at small L -- the contraction by ctr.cu in the measured cells (one direction at 128 contracted channels, L128), k3g keeps a whole Wp resident
- **9** (2026-11-17, training pass 2): D64 hidden 128 / bidirectional D64 training on the unified B1 at H = 128 (b1s.cu b1v_kernel: A^T on 128 TMEM lanes, dnr in a two-slot ring of 64-channel halves; was the ring b1s): L384 0.2572 -> 0.2305 ms; the contraction backward of D64 / D128 training in one tcgen05 launch at L <= 256 (b7m.cu cgb_kernel; bidirectional D64 L256 0.1547 -> 0.1446); b1u db_o from shared memory and early PDL triggers in b1u / b1v / cgb (RF3 D64 L256 0.1096 -> 0.1036)
- **11** (2026-11-17, training part 3; 10 is the inference agent's): D128 one-direction training at L128 on the unified B1 at C = 128 (b1g.cu b1w_kernel: front epilogue and LN_out backward in one CTA, dnr in G's TMEM columns; no ring, flags or cooperative launch) with coalesced partial stores: D128 L128 0.1097 -> 0.097 ms; the row-dropout scale made by the forms launch from the reference draw (one launch fewer a training call); b1u / b7m partial stores coalesced
- **20** (2026-11-17, r3-trimul inference pass 6): D64 inference at L256 on M = 64 tcgen05 tiles (k1h.cu, k3h.cu; b200_infer.M64_CELLS)
- **30** (2026-11-17, training part 4; 20+ are the inference agent's): the D64 / D128 training forward's contraction by ctr.cu in its measured cells (bidirectional L128 D64 72.8 -> 68.8 us, D128 141.0 -> 136.4; one direction L128 at 128 contracted channels), b7m's LN_in backward in the MMA fragment layout with the dgi / dbi column sums reduced once per CTA (D64 L256 training 0.0975 -> 0.0933-0.0954 ms, L512 0.2572 -> 0.2408, hidden 128 L256 0.1343 -> 0.1321)
- **40** (2026-11-17): merge of training 30 and inference 20
- **41** (2026-11-17, training part 5): b1u / b1v loaders issue each tile's TMA loads from four lanes (D64 hidden 128 L128 training 0.0687 -> 0.0667 ms, D64 L256 0.0954 -> 0.0934)
- **43** (2026-11-17, training part 6): the dropout draw made inside the forms launch (Philox, torch.rand's bits; the rand launch removed), the graph RNG prologue's two fills as one programmatic launch, b7m's extra CTAs on free SMs sum the B1 partials at L128 (same bits; D64 L128 training 0.0564 -> 0.0552 ms, hidden 128 0.0687 -> 0.0675)
- **44** (2026-11-17, r3-trimul inference pass 8): k1w two weight-issuing warps and the packed front at D >= 256, resident front weights at D <= 128 (the same bits)
- **45** (2026-11-18, training part 7): the graph RNG prologue writer is the one B200 fill_ override shared with TriangleAttention (kernels/_graph_rng_sm100; before, the family registering last served only its own graphs: TriMul D64 L128 training 0.0588 -> 0.0561 ms in a process holding both; the same bits)
- **46** (2026-11-18, r3-trimul pass 9, inference): D64 one direction hidden 64 at L = 128, B = 1 runs the whole update in one cluster launch (tf_sm100.cu: front -> plane-row block counters -> contraction by the output tokens' CTAs (mma.sync, 4-CTA clusters, t through DSMEM bulk copies) -> LN_out + Wo + gate + residual; TRIMUL_B200_L128=0 runs the chain); eval L128 20.4 -> 16.2 us both directions, output error vs fp64 equal to the chain's; training bits unchanged
- **47** (2026-11-18, training part 10): b7m flushes its dW1 partial by TMA stores (the copy-out ran on the LSUs against the LN_in backward; bitwise: D64 L128 training 0.0560 -> 0.0552 ms, L256 0.0949 -> 0.0923) and, at 128 contracted channels (NCH 4), splits the last tile's LN_in backward rows over warps 12-15 and the idle warps 0-3 (dgi / dbi summed in a new fixed order, 2e-7 relative; hidden 128 L128 0.0702 -> 0.0679, bidirectional D64 L128 0.0701 -> 0.0680)
- **48** (2026-11-18, r3-trimul pass 10, inference): the D64 L128 one-launch kernel loads x by coalesced ld.global at entry and releases the planes with one fence a CTA (the same bits)
- **49** (2026-11-18, training part 11): D64 one-direction L128 one-sample training forward in one cluster launch (tf_train_sm100.cu, the inference tf_sm100.cu plus the backward's saved set; a programmatic dependent of the forms launch, dependents triggered at the epilogue); outputs within 1-2 bf16 ulps of the chain, deterministic; b7m loads each dA chunk as one TMA box (B7M_DA1, bitwise)
- **50** (2026-11-18, merge of 49 training part 11 and inference pass 12)
- **50** (2026-11-18, r3-trimul pass 12, inference): D >= 256 from L384 on, k3w computes the LN_out statistics from its own t stages (four statistics warps, pivot-shifted sums + Chan merge; no wide_ln_stats launch; error vs fp64 equal to the ln_stats chain, deterministic); L <= 256 unchanged; k3w reads its per-channel epilogue vectors with ld.shared (was generic LD; same bits, training too)
- **52** (2026-11-18, r3-trimul pass 13, inference): D >= 256 at L128 (one token tile a CTA) -- k3w computes the LN_out statistics itself on the tile-grouped schedule (no wide_ln_stats launch; bidirectional D256 L128 50.1 -> 47.4 us, D384 55.7 -> 54.5), k1w a third weight issuer (warp 0 after its x stream; the same bits); training bits unchanged
- **54** (2026-11-18, r3-trimul pass 14, inference): the LN_in-folded k1w front (raw x into TMEM by tcgen05.cp, statistics in parallel, one K16 correction MMA per chunk; b200_infer.fold_cell: D128 with the k3w output, D256 / D384) and the D128 output on k3w (K3W_D128_CELLS)
- **56** (2026-11-18, r3-trimul pass 15, inference): D64 output on k3hf (both LayerNorms folded at M = 64, MMAs on raw x / t as they land, double-buffered accumulators and t; L128-1024), D64 front on the LN_in-folded k1w at L256 / L384 one direction, k3w multiplies x before its griddepcontrol.wait with ctr triggering it after its own wait (L128: D128, D >= 256), ctr for one direction D256-512 / bidirectional D384 L128; training bits unchanged
- **57** (2026-11-18, S90 trimul-train, training): D256-512 training: the dropout draw and its scale in the wide forms launch (bitwise the torch draw), the three column sums in one launch (colsum3), gate_bwd as a row per warp (no atomics / zeroing) and lnout_bwd with 16 channel rows per block (reordered fp32 sums: ln / bias gradients and bf16 dx within the standard, bitwise run to run); inference bits unchanged
- **58** (2026-11-18, S90 trimul-inf, inference): the front writes its channel-major planes as 128-byte rows ([64 ch][64 tok] SW128 boxes, a warp pair per box) for D <= 256 instead of 64-byte rows: D64 L1024 front 102.7 -> 79.0 us, L2048 548 -> 328 us; same bits
- **60** (2026-11-18, S90 trimul-inf part 2, inference): k3hf (D64 hidden-64 output) runs three CTAs an SM with one 128-column accumulator buffer (k3hf_kernel<C, H, 3>): same bits, D64 L384-2048 -2.5 to -4.4 %
- **61** (2026-11-18, S90 trimul-train part 2, training): D256-512 backward: ln_apply, the dWp GEMM and the dW1 GEMM on a side stream beside the input-gradient chain, k1wb requests the next da box as soon as the current one is read (same kernels / values, bitwise the same outputs; module graph -1 .. -3 % at D256 L256-L512, level at L128)
- **62** (2026-11-18, S90 trimul-inf part 3, inference): the RoseTTAFold3 length factor is applied on the left projection inside the front kernels (tf / k1h / k1w; counted from the token mask in the kernel) instead of folded into W_l by a per-call forms launch: D64 L128 19.9 -> 17.4 us, D128 L128 28.5 -> 26.5, mid L -3 to -6 %; outputs change within the standard (rms vs fp64 equal)
- **64** (2026-11-18, S90 trimul-inf part 4, inference): k3hf's epilogue adds the residual as one packed bf16x2 add (add.rn.bf16x2 on the two bf16 words; fewer instructions per element): D64 L1024 kernel 96.6 -> 93.6 us, fp64 errors unchanged
- **66** (2026-11-18, S90 trimul-inf part 6, inference, combined with training 65 = S90 trimul-train part 3: k3g keeps three x tiles in flight in training): k3g (D128 output) adds the residual as one packed bf16x2 add and keeps four tri-tile half slots (the next tile's t lands during this tile's LayerNorm): D128 L768-1536 kernel -5 to -10 %
- **68** (2026-11-18, S90 trimul-inf part 7, inference): k3w (D256-512 output) adds the residual as one packed bf16x2 add: D256 L1024 kernel 578 -> 560 us, D384 L768 519 -> 487, D512 L512 355 -> 349
- **70** (2026-11-18, S90 trimul-inf part 9, inference): k3w's four per-channel fold vectors are read as 128-bit broadcasts (half the shared-memory wavefronts): D512 L512 341-352 -> 324 us, D256 / D384 level
- **72** (2026-11-18, S90 trimul-inf part 11, inference): k1w (D128-D512 inference fronts) loads the packed weights as 3-D boxes of two K-blocks (32 KB per TMA op instead of 16 KB: the per-SM TMA op rate, not the lane count, bounds the weight stream): module D128-D512 L128-L512 -4 to -9 %, same bits
- **73** (2026-11-18, S90 trimul-train part 4, training): D256-512 training at L >= 384: the LN_out statistics computed inside k3w (the inference OST warps) and saved for the backward: no wide_ln_stats launch (k3w D256 L512 209 + 28 -> 220 us); the statistics differ in the last bits (pivot-shifted sums), outputs within the standard, bitwise run to run
- **74** (2026-11-18, S90 trimul-inf part 12, inference): k1w (D128-D512 inference fronts) loads the packed weights as 3-D boxes of two K-blocks (32 KB TMA ops, shift / mask ring indexing): module D128-D512 L128-L512 -4 to -9 %, same bits
- **75** (2026-11-18, S90 trimul-train part 5, training): one-direction b7g source groups by length (L384 21, L512 20, L768+ 22; L512 train step -2 %; the dW1 group partials regroup, bits of dW1 differ from 73 (deterministic, accuracy class unchanged))
- **77** (2026-11-19, n1-trimul): see TriangleMultiplication (b1w to L256, ctr cells at L256)
- **78** (2026-11-18, n2-trimul, inference): see TriangleMultiplication

## BidirectionalTriangleMultiplication

### triton (2026-12-29)

- **2** (all cards without a key of their own; per-card triton keys +1): the Triton LayerNorm statistics (`layernorm_linear/triton/stats`, `te_style`, `adaln/triton` inference / training / ln_strided, `layernorm/triton/transpose`) sum x minus the first tile's mean (variance clamped at 0), single-tile rows exact two-pass (colabfold-cuda da15199c; GREEN vs fp64 on large-mean rows that were NaN or wrong; bits change on every row). H100 launch tables re-pretuned.

### Unattributed notes

- (2026-11-10): sm_80 k1w64 front (D64)

### `cuda:a100_sm80`

- **3**: k1w64 / k3w
- **4** (2026-11-14): D64 inference k3s (bit-identical)

### `cuda:h100_sm90`

- **2** (2026-11-12): the training row-dropout scale by the H100 Philox kernel, the small-L inference tiles of the TriMul table
- **3** (2026-11-13): fp32-master weight casts once per parameter version
- **4** (2026-11-13): deterministic training backward at D256-512 (W_o column sums and the wide LayerNorm dgamma / dbeta by per-block
  partials reduced in block order, no atomics)
- **6** (2026-11-16): D128 inference L >= 160 through the port K3 (h100_inference.PORT_K3; not bit-identical, within the standard)
- **7** (2026-12-13): D384 bidirectional training (h100_b200style.BIDIR_TUNED, pair 384 / h 768) on the hidden != pair kernels: no unit
  dropout scale, unified-ring K1, dplane-pipelined backward K1, row backward; with `skip_masked_rows` (RFD4-Proteina-psk) masked-row skipping
  and the pipelined K3. B4 N256 fwd + bwd kernels 8.64 -> 7.42 ms (24 % masked rows), 7.77 ms without skipping; fp64 errors unchanged

### `cuda:5090_sm120`

- (2026-11-12): the sm_80 sources built for sm_120a
- **2** (2026-11-13): sm_120 k1w / k3w launch choices, backward GEMM calls per shape
- **4** (2026-11-19): training forward keeps p' only (g' recomputed from x_n in the backward: -36 MiB a TriMul at L 384), D64
  hidden-128 inference k1w64 one-buffer form (two CTAs an SM) with its epilogue pipelined per 16-row block, the 64 x 64 plane-GEMM tile
  at hidden 128, L 128 / 256 (inference planes bitwise unchanged; training: p' bitwise, g' within bf16 noise)
- **5** (2026-11-19, 2): inference at D 64 / 128 with in-kernel statistics fills the SM: k3s (50176 B, was 50688: one CTA an SM) and
  k3w BN 64 for D 128 (two 50176 B CTAs) run two an SM, k1t hidden 128 keeps its statistics in registers (32768 B, three an SM); bitwise
  outputs, re-measure only
- **6** (2026-12-16): inference at the odd multiples of 64: the plane contraction takes the 64 x 64 tile of `contract_tuned.cu`, which divides them (L 576 / 704 were cuBLAS, 32 x 32 WMMA kernels at 576; L 192 / 320 / 448 had tiles with a dead half): length cliff at 576 1.2-1.9 -> <= 1.07

### `cuda:b200_sm100`

- **1** (2026-11-16): the B200 sm_100a TriMul (kernels/integrations/trimul_b200, from b200/ladder-final)
- **2** (2026-11-17): the LayerNorm-folded projections (b1s / b1g Wp'; D256+ inference Wp' / Wg') rounded once from the stored (fp32
  master) weights, not their bf16 casts: the D64 / D128 YELLOW weight gradients come back inside tolerance
- **3** (2026-11-17, B200 vs H100 round): inference graphs read the eager weight forms (no forms launch per replay); the row-dropout
  scale in one kernel; RoseTTAFold3's length factor formed in the forms launch (D64 / D128, one sample); D256+: k3w with 8 epilogue
  warps, a tile-grouped schedule, packed f32x2 epilogue arithmetic and a one-MUFU (tanh) gate; D256 k1w computes its own LayerNorm
  statistics (no k1w_stats pass)
- **4** (2026-11-17): D64 / D128 k3g -- accumulators double buffered and the training xn save through staging tiles at D64 (no x reload), LN_out on warps 8-11 at hidden == pair; b7m x / dy tiles double buffered
- **5** (2026-11-17): programmatic dependent launches (PDL) -- k3g after the contraction at one tile per CTA (set-up, x / weight loads, LN_in overlap the GEMM; its epilogue on two warp groups), forms / k1w / b1s / b7m / grad_reduce / drop_scale in training; D64 eval L128 20.4 -> 18.4 us
- **6** (2026-11-17): D256-512 training -- the six weight casts and the packed [W1; Wg] in one launch (wide_forms), the ten parameter gradients in one launch (wide_grad_pack; was ten copies + four elementwise launches), the gate backward on 888 blocks with 1024-thread column sums (was 2220 blocks and a 7-17 us column sum), S1 / S2 zeroed by one memset; D256 training L128 0.251 -> 0.177 ms, D384 0.334 -> 0.261, bidirectional D256 0.316 -> 0.241; inference D256-512: wide_ln_stats -> k3w as programmatic dependents (D384 eval L128 0.0552 -> 0.0532 ms, bidirectional D256 0.0531 -> 0.0511); D64 / D128 training: grad_reduce on 16 warps (D64 L128 69.8 -> 67.7 us); the L512 x 64-plane / L640 x 128-plane contractions through measured cuBLASLt configurations (LT_B200: D64 L512 training 0.2950 -> 0.2910 ms)
- **7** (2026-11-17): D64 one-direction training -- the unified B1 (b1s.cu b1u_kernel: front epilogue and LN_out backward in one CTA, dPr in shared memory; no L2 ring, ring flags or cooperative launch; tri / (xn | dy) rings 4 / 3 deep, Wg halved in shared memory for the gate tanh): D64 L384 training 0.1845 -> 0.1702 ms, L512 0.2895 -> 0.2582, L640 0.4434 -> 0.4056
- **8** (2026-11-17): inference at small L -- the contraction by ctr.cu (tcgen05, one programmatic-dependent launch for both directions, triggering k3g at entry; bitwise cuBLAS) in the measured cells (bidirectional L128 D64 26.5 -> 22.4 us, D128 32.6 -> 28.6, D256 51.0 -> 49.0, D64 L256 44.9 -> 43.0; one direction D128 L128 26.5 -> 24.4); k3g keeps a whole Wp resident instead of re-streaming it per tile (D64 hidden 128 L256 eval 42.8 -> 40.9 us); k1w_stats -> k1w as programmatic dependents at D384 / D512 (k1w loads x and its weights before the wait)
- **9** (2026-11-17, training pass 2): D64 hidden 128 / bidirectional D64 training on the unified B1 at H = 128 (b1s.cu b1v_kernel: A^T on 128 TMEM lanes, dnr in a two-slot ring of 64-channel halves; was the ring b1s): L384 0.2572 -> 0.2305 ms; the contraction backward of D64 / D128 training in one tcgen05 launch at L <= 256 (b7m.cu cgb_kernel; bidirectional D64 L256 0.1547 -> 0.1446); b1u db_o from shared memory and early PDL triggers in b1u / b1v / cgb (RF3 D64 L256 0.1096 -> 0.1036)
- **11** (2026-11-17, training part 3; 10 is the inference agent's): D128 one-direction training at L128 on the unified B1 at C = 128 (b1g.cu b1w_kernel: front epilogue and LN_out backward in one CTA, dnr in G's TMEM columns; no ring, flags or cooperative launch) with coalesced partial stores: D128 L128 0.1097 -> 0.097 ms; the row-dropout scale made by the forms launch from the reference draw (one launch fewer a training call); b1u / b7m partial stores coalesced
- **20** (2026-11-17, r3-trimul inference pass 6): D64 inference at L128 / L256 on M = 64 tcgen05 tiles (k1h.cu, k3h.cu; b200_infer.M64_CELLS: L128 22.4 -> 20.4 us, L256 43.2 -> 42.1)
- **30** (2026-11-17, training part 4; 20+ are the inference agent's): the D64 / D128 training forward's contraction by ctr.cu in its measured cells (bidirectional L128 D64 72.8 -> 68.8 us, D128 141.0 -> 136.4; one direction L128 at 128 contracted channels), b7m's LN_in backward in the MMA fragment layout with the dgi / dbi column sums reduced once per CTA (D64 L256 training 0.0975 -> 0.0933-0.0954 ms, L512 0.2572 -> 0.2408, hidden 128 L256 0.1343 -> 0.1321)
- **40** (2026-11-17): merge of training 30 and inference 20
- **41** (2026-11-17, training part 5): b1u / b1v loaders issue each tile's TMA loads from four lanes (D64 hidden 128 L128 training 0.0687 -> 0.0667 ms, D64 L256 0.0954 -> 0.0934)
- **43** (2026-11-17, training part 6): the dropout draw made inside the forms launch (Philox, torch.rand's bits; the rand launch removed), the graph RNG prologue's two fills as one programmatic launch, b7m's extra CTAs on free SMs sum the B1 partials at L128 (same bits; D64 L128 training 0.0564 -> 0.0552 ms, hidden 128 0.0687 -> 0.0675)
- **44** (2026-11-17, r3-trimul inference pass 8): k1w two weight-issuing warps and the packed front at D >= 256, resident front weights at D <= 128 (the same bits)
- **45** (2026-11-18, training part 7): the graph RNG prologue writer is the one B200 fill_ override shared with TriangleAttention (kernels/_graph_rng_sm100; before, the family registering last served only its own graphs: TriMul D64 L128 training 0.0588 -> 0.0561 ms in a process holding both; the same bits)
- **47** (2026-11-18, training part 10): b7m flushes its dW1 partial by TMA stores (the copy-out ran on the LSUs against the LN_in backward; bitwise: D64 L128 training 0.0560 -> 0.0552 ms, L256 0.0949 -> 0.0923) and, at 128 contracted channels (NCH 4), splits the last tile's LN_in backward rows over warps 12-15 and the idle warps 0-3 (dgi / dbi summed in a new fixed order, 2e-7 relative; hidden 128 L128 0.0702 -> 0.0679, bidirectional D64 L128 0.0701 -> 0.0680)
- **49** (2026-11-18, training part 11): b7m loads each dA chunk (two 64-token halves) as one TMA box (B7M_DA1; bitwise, D64 L128 one direction 0.0528-0.0537 -> 0.0516-0.0517 ms, here level)
- **50** (2026-11-18, merge of 49 training part 11 and inference pass 12)
- **50** (2026-11-18, r3-trimul pass 12, inference): D >= 256 from L384 on, k3w computes the LN_out statistics from its own t stages (four statistics warps, pivot-shifted sums + Chan merge; no wide_ln_stats launch; error vs fp64 equal to the ln_stats chain, deterministic); L <= 256 unchanged; k3w reads its per-channel epilogue vectors with ld.shared (was generic LD; same bits, training too)
- **52** (2026-11-18, r3-trimul pass 13, inference): D >= 256 at L128 (one token tile a CTA) -- k3w computes the LN_out statistics itself on the tile-grouped schedule (no wide_ln_stats launch; bidirectional D256 L128 50.1 -> 47.4 us, D384 55.7 -> 54.5), k1w a third weight issuer (warp 0 after its x stream; the same bits); training bits unchanged
- **54** (2026-11-18, r3-trimul pass 14, inference): the LN_in-folded k1w front (raw x into TMEM by tcgen05.cp, statistics in parallel, one K16 correction MMA per chunk; b200_infer.fold_cell: D128 with the k3w output, D256 / D384) and the D128 output on k3w (K3W_D128_CELLS)
- **56** (2026-11-18, r3-trimul pass 15, inference): D64 output on k3hf (both LayerNorms folded at M = 64, MMAs on raw x / t as they land, double-buffered accumulators and t; L128-1024), D64 front on the LN_in-folded k1w at L256 / L384 one direction, k3w multiplies x before its griddepcontrol.wait with ctr triggering it after its own wait (L128: D128, D >= 256), ctr for one direction D256-512 / bidirectional D384 L128; training bits unchanged
- **57** (2026-11-18, S90 trimul-train, training): D256-512 training: the dropout draw and its scale in the wide forms launch (bitwise the torch draw), the three column sums in one launch (colsum3), gate_bwd as a row per warp (no atomics / zeroing) and lnout_bwd with 16 channel rows per block (reordered fp32 sums: ln / bias gradients and bf16 dx within the standard, bitwise run to run); inference bits unchanged
- **58** (2026-11-18, S90 trimul-inf, inference): the front writes its channel-major planes as 128-byte rows ([64 ch][64 tok] SW128 boxes, a warp pair per box) for D <= 256 instead of 64-byte rows: D64 L1024 front 102.7 -> 79.0 us, L2048 548 -> 328 us; same bits
- **60** (2026-11-18, S90 trimul-inf part 2, inference): k3hf (D64 hidden-64 output) runs three CTAs an SM with one 128-column accumulator buffer (k3hf_kernel<C, H, 3>): same bits, D64 L384-2048 -2.5 to -4.4 %
- **61** (2026-11-18, S90 trimul-train part 2, training): D256-512 backward: ln_apply, the dWp GEMM and the dW1 GEMM on a side stream beside the input-gradient chain, k1wb requests the next da box as soon as the current one is read (same kernels / values, bitwise the same outputs; module graph -1 .. -3 % at D256 L256-L512, level at L128)
- **64** (2026-11-18, S90 trimul-inf part 4, inference): k3hf's epilogue adds the residual as one packed bf16x2 add (add.rn.bf16x2 on the two bf16 words; fewer instructions per element): D64 L1024 kernel 96.6 -> 93.6 us, fp64 errors unchanged
- **66** (2026-11-18, S90 trimul-inf part 6, inference, combined with training 65 = S90 trimul-train part 3: k3g keeps three x tiles in flight in training): k3g (D128 output) adds the residual as one packed bf16x2 add and keeps four tri-tile half slots (the next tile's t lands during this tile's LayerNorm): D128 L768-1536 kernel -5 to -10 %
- **68** (2026-11-18, S90 trimul-inf part 7, inference): k3w (D256-512 output) adds the residual as one packed bf16x2 add: D256 L1024 kernel 578 -> 560 us, D384 L768 519 -> 487, D512 L512 355 -> 349
- **70** (2026-11-18, S90 trimul-inf part 9, inference): k3w's four per-channel fold vectors are read as 128-bit broadcasts (half the shared-memory wavefronts): D512 L512 341-352 -> 324 us, D256 / D384 level
- **72** (2026-11-18, S90 trimul-inf part 11, inference): k1w (D128-D512 inference fronts) loads the packed weights as 3-D boxes of two K-blocks (32 KB per TMA op instead of 16 KB: the per-SM TMA op rate, not the lane count, bounds the weight stream): module D128-D512 L128-L512 -4 to -9 %, same bits
- **73** (2026-11-18, S90 trimul-train part 4, training): D256-512 training at L >= 384: the LN_out statistics computed inside k3w (the inference OST warps) and saved for the backward: no wide_ln_stats launch (k3w D256 L512 209 + 28 -> 220 us); the statistics differ in the last bits (pivot-shifted sums), outputs within the standard, bitwise run to run
- **74** (2026-11-18, S90 trimul-inf part 12, inference): k1w (D128-D512 inference fronts) loads the packed weights as 3-D boxes of two K-blocks (32 KB TMA ops, shift / mask ring indexing): module D128-D512 L128-L512 -4 to -9 %, same bits
- **75** (2026-11-18, S90 trimul-train part 5, training): one-direction b7g source groups by length (L384 21, L512 20, L768+ 22; L512 train step -2 %; the dW1 group partials regroup, bits of dW1 differ from 73 (deterministic, accuracy class unchanged))
- **77** (2026-11-19, n1-trimul): see TriangleMultiplication (ctr cells at L256)
- **78** (2026-11-18, n2-trimul, inference): see TriangleMultiplication

- (2026-12-23, o5frozen): `TriangleMultiplication` H100 single-direction D128 backward without weight-side results when no parameter requires grad
  (`kernels/trimul_inproj/cuda/h100_single.backward_frozen`, `*_nowg` B1 / B7 members); dx bit-equal, no judged case takes it: no `version` /
  `backend_versions` change.

- (2026-12-23, o7triattn): `TriangleAttention` H100 up64 backward (6-row query groups with double-buffered Q/dO, fresh dbias slabs summed by one kernel,
  backward reuses the forward's bf16 weight packs); input gradients bit-equal, parameter gradients differ in fp32 summation order only: no `version` /
  `backend_versions` change (optional: bump `cuda:h100_sm90` if the judged odd64 train tokens should be re-measured).

- (2026-12-23, o8cycle): `TriangleAttention` H100 training backward at multiples of 128 (fresh dbias slabs, one slab-sum kernel, shared weight packs, L2 eviction hints on the query side while the
  slabs fit L2); input gradients bit-equal, parameter gradients differ in fp32 summation order only: no `version` / `backend_versions` change (optional: bump `cuda:h100_sm90`).

- (2026-12-24, s1rfd, default OFF, experimental): `TriangleMultiplication` H100 any-L (ROWPAD) inference at D384 / hidden 256 with a 16- or 32-token ragged tail
  chunk (L % 64 in {16, 32}, L % 16 == 0, one sample; RFD4 tight extents 208 / 272 / 336): tail-packed work items. The ragged last chunk of every pair row
  used to cost a whole 64-token tile (K1 two-row tiles, K3 warpgroup items); now 4 (or 2) rows x the tail tokens share one tile
  (`kernels/trimul_inproj/cuda/h100_b200style_tailpack.py`; K1 `h100_b200style_direct.front(tail=True)`, K3 `h100_b200style_static.output_kernel(tail=True)`).
  Switches (registered, off): `FJE_TRIMUL_TAILPACK` (1 = K3 packed items, 2 = + wave-balanced K3 schedule) and `FJE_TRIMUL_TAILPACK_K1`. Planes and y are bit-identical to
  the unpacked route (same products, same order); new kernels `mw_b200style_k1_direct[_bal]_tp`, `mw_b200style_k3_static[_bal]_tp`. The plain (384, 256) row-padded K1 / K3 that the RFD4 route also loads (`mw_b200style_k1_direct[_bal]`, K3 `mma_n`) were JIT-only before: now planned too. Real RFD4 trunk (14 layers,
  graph, alternating A/B, 9 warm reps): 1.048 / 1.047 / 1.035 at 208 / 272 / 336 (K1 + K3 packed, balanced K3), below the 1.05 keep line: not default, no
  `version` / `backend_versions` change, no judged case affected.

- (2026-12-24, x2tp): the tail-packed ROWPAD K1 / K3 (above) is now the DEFAULT of the RFD4 route only: the RFD4 adapter's module flag `skip_masked_rows`
  makes `h100_b200style.trimul` (inference, no grad; one direction, pair 384, hidden 256 only) set the direction bit `TAIL`; `_run_rowpad` / `rowpad_k3` then default `FJE_TRIMUL_TAILPACK` to 2 and
  `FJE_TRIMUL_TAILPACK_K1` to 1 (`TAIL_DEFAULT`). The switches still win when set (`0` = opt out). Every other caller (no flag, `h100_inference.rowpad_k3`) keeps default
  off. Bit-identical (y maxdiff 0), graph-replay safe, no `version` / `backend_versions` bump (the judged TriMul / Pairformer cases never set the flag: route unchanged).
  The four tail kernels are in the prebuild plan (`_rfd4_h100`): `mw_b200style_k1_direct[_bal]_tp`, `mw_b200style_k3_static[_bal]_tp`. Tests: `tests/gpu/test_trimul_tailpack.py`.
- (2026-12-24, v1rfd, default OFF, experimental, measured: no keep): `TriangleMultiplication` H100 any-L (ROWPAD) inference at D384 / hidden 256, one sample --
  two additive variants of the K3 / K1 on the RFD4 tight extents 208 / 272 / 336.
  `FJE_TRIMUL_ANYL_K3` = the software-pipelined k3pipe (previous item's epilogue under the next item's gate MMAs) on the ROWPAD work items
  (`kernels/trimul_inproj/cuda/h100_b200style_k3pipe_rowpad.py`, a text patch of `k3pipe.cu`; plain, with `FJE_TRIMUL_TAILPACK=1` tail-packed items, with `=2`
  wave-balanced units; the tail's descriptors / statistics reads are compile-time per item kind -- a runtime `tl` branch there cost 25 % of the trunk). y bit-identical to the
  unpipelined route in all three forms (`tests/gpu/test_trimul_anyl_pipe.py`, L 65 / 144 / 160 / 200 / 208 / 272 / 336).
  `FJE_TRIMUL_ANYL_K1` = the unified-ring K1 (`h100_b200style_k1_uring.front`, FOLD64 gate: planes differ in the last bits, trunk maxdiff ~1 bf16 ulp class) on the padded-plane geometry.
  RFD4 trunk (14 layers, graph, alternating, 9 warm reps) vs the current best (tail-packed balanced K3 + tail-packed K1): pipelined K3 1.004 / 0.996 (272; plain / tail / tail+bal),
  uring K1 0.971 / 0.986 / 1.006 (208 / 272 / 336; its 64-token tail chunk wastes what the ring saves; tail-packing the ring is the open piece, ceiling ~2.5 % of the trunk).
  cuBLASLt contraction (planes 256, bit-equal candidates only): 208 / 272 level (<= 1.009), 336 outgoing 1.079 (166, 2, 5) / incoming 1.060 (32, 6, 5): not added to `LT_CONFIGS`
  (0.7 % of the trunk). No `version` / `backend_versions` change, no judged case affected.
