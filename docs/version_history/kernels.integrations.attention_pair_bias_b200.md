# kernels/integrations/attention_pair_bias_b200.py

Measurement notes and version labels moved out of the code comments (verbatim). `vNN` is the B200 backend version that brought the
change; `rNNN` are registry rows of the measurer; "round 3 / part N" are B200 optimisation rounds.

## B200 inference (bf16 / fp32)
- **(2026-11-17)** `_kernel_leaves`: B200 (2026-11-17): as Hopper, prep_dp rounds
- **(2026-11-17)** `_STREAMS`: B200 step stages on side streams (FOLDJET_ENGINE_APB_B200_STREAMS=0: every stage on the caller's stream, in program order). On by default:
  measured under the speed tokens' graph timing (2026-11-17, same build, streams on / off): master eval 16 x 128 L 128 24.5 / 26.5 us,
  L 512 46.9 / 49.0 us; master train 16 x 512 L 128 91.9 / 100.3 us, L 512 307 / 326 us.
- **(2026-11-17)** `_PAIR_AFTER_LN`: B200 bf16 inference: the pair pass starts when LayerNorm(single) has ended (FOLDJET_ENGINE_APB_B200_PAIR_AFTER_LN=0: with the step). The pass
  takes every SM at once; LayerNorm launched beside it ran starved (2.0 -> 2.8-5.6 us) and the GEMM after it later still. With LayerNorm
  alone first (~2 us), the GEMM and the pass start together. Measured (2026-11-17, master eval, graph timing, two A / B rounds, with the
  step -> after LN): 16 x 128 L 128 / 256 / 768 27.1 / 34.7 / 67.3 -> 24.4 / 32.6 / 63.5-65.0 us, 12 x 128 L 512 47.0 -> 43.1, 8 x 384 L 128 /
  256 / 1024 30.5 / 42.8 / 170.4 -> 26.6 / 39.0 / 165.9, 16 x 512 L 128 / 384 32.6 / 66.0 -> 30.5 / 63.4; no case slower. (The fp32 FMA pass
  loses the same way round: 8 x 384 L 512 147.9 -> 169.8 us, so fp32 keeps its order.)
- **v20** (2026-11-17) `_INF_PDL`: B200 bf16 inference (v20, 2026-11-17): the core after the q | k | v | g GEMM (and its key-split combine after it) launched as programmatic
  dependents (attn_inf -DPDLW=1, ksplit_combine through pdl_go). FOLDJET_ENGINE_APB_B200_INF_PDL=0: plain launches.
- **(2026-11-17)** `_fwd_reserve`: Measured (2026-11-17, master eval, graph timing, reserve 0 / 8 / 16 / 32): 16 x 128 L 384 / 512 / 640 40.5 / 46.9 / 57.2 -> 39.3 /
  44.9 / 55.3 us at 8 (16: 38.8 / 45.1 / 57.3; 32: 39.4 / 44.9 / 57.3), 12 x 128 38.7 / 44.9 / 55.3 -> 36.7 / 42.9 / 55.2; level at
  L 768 (65.4 -> 65.1), slower from L 1024 at 16 / 32 (89.9 -> 92.0 / 98.0); nothing at L 128 / 256 (24 / 48 / 74 SMs: the same medians) and
  nothing in the training forward (its GEMM is not the tail there). The fp32 pass (8 x 384) only loses: 145.8 -> 145.8 / 147.9 / 158.2.
- **v21** (2026-11-17) `_PF2`: B200 bf16 inference, d_pair 128 (v21, 2026-11-17): the pair pass as ``pair_bias_fwd2`` (apb_pair_fwd_rows_sm100.cuh: the shared pass with
  each warp's 16 rows loaded by its own lane / mbarrier) -- "stages:blocks per SM" (0: the occupancy); None: the shared pass.
  FOLDJET_ENGINE_APB_B200_PF2 forces (0: off).
- **v21** (2026-11-17) `_pf2`: Measured (2026-11-17, master eval step, shared -> pair_bias_fwd2 2:0, the same bits): 24 x 128 L 384 / 512 / 768 41.0 / 51.2 / 73.7
  -> 40.9 / 49.2 / 71.6 us, 12 x 128 L 512 / 768 45.1 / 62.8 -> 43.0 / 61.4, 16 x 128 (d 512) L 640 / 768 57.2 / 65.5 -> 55.3 / 63.5, the
  rest level; training L 768 12 x 128 194.4 -> 190.5, 24 x 128 254.0 -> 251.9, L 128 +-2 us (training: from L 384).
- **v22** `_pf2`: v22: the same pass with the pair loads under an L2 evict_first policy (the same bits)
- **v22** (2026-11-17) `_PF2_EVF_MIN_L`: v22 (2026-11-17): from this L the pair tiles of ``pair_bias_fwd2`` load with an L2 evict_first policy (stages code 12). After the measurer's
  flush (a 256 MB zero fill, the L2 full of dirty lines) every line the pass brings in first writes a dirty one back; lines marked
  evict_first are chosen as victims before them, so the read-once stream mostly evicts itself. Standalone (16 x 128 L 640 / 1024, after the
  write flush): 30.8 / 61.5 -> 28.7 / 57.4 us (the loads alone 28.7 / 58.4 -> 24.6 / 50.1); after a read flush (clean L2) every form reads
  28.7 / 54-55 us; 24 heads level (the mma / stores bound it). Step A / B (master eval, 2:0 -> 12:0, trimmed means): r41 L 768 / 1024 63.6 /
  90.5 -> 61.4 / 86.7, r146 L 768 61.4 -> 57.3, r147 L 512 / 768 50.7 / 69.6 -> 49.2 / 67.7, L 384 level to +1 us (r41 / r147): from L 512.
  Inference only: the training forward (A / B L 512 level, L 768 -1 to -9 us) read 3 more cases above 0.667 in the measurer (r146 L 640 / 768,
  r222 L 768, +5 to +9 us), so it keeps the plain loads.
- **(2026-11-17, round 3 part 4)** `_pair_tc`: Whether the bf16 pair -> bias pass runs on tcgen05 (FOLDJET_ENGINE_APB_B200_PAIR_TC=0 / 1 forces). Measured (2026-11-17, master eval step,
  graph timing, the shared pass -> tcgen05): d_pair 256 L 512 / 768 59.3 / 94.1 -> 59.9 / 94.7 us, L 1024 / 1536 / 2048 139.7 / 274.3 / 458.6
  -> 135.6 / 252.4 / 410.5; d_pair 384 (8 heads) L 384 / 512 / 640 / 768 55.2 / 72.1 / 98.2 / 126.8 -> 55.9 / 71.7 / 92.7 / 113.2, (16 heads)
  L 256 / 384 / 512 42.9 / 59.4 / 79.8 -> 43.5 / 57.8 / 72.2; d_pair 512 L 256 / 384 / 512 / 768 45.0 / 69.5 / 88.0 / 159.7 -> 45.6 / 67.6 /
  84.4 / 141.8. The training forward (``train``: the pass also writes the row statistics and the unmasked bias) keeps d_pair 256 from
  L 512 (master train step 205.7 -> 202.8 us).
  
  Re-measured (2026-11-17, round 3 part 4, Wf read before the first tiles' loads, shared -> tcgen05): eval d_pair 128 never wins
  (16 x 128 L 128 / 512 / 768 24.5 / 44.8 / 65.5 -> 26.4 / 46.9 / 68.1 us); d_pair 256 L 512 / 768 / 1024 59.4 / 95.4 / 141.3 -> 59.2 / 94.2 / 134.9;
  d_pair 384 x 16 heads L 128 / 256 / 384 28.6 / 42.8 / 61.2 -> 30.5 / 40.8 / 55.8, x 8 heads L 256 / 384 38.9 / 57.2 -> 40.7 / 57.0; d_pair
  512 L 128 / 256 / 384 30.8 / 46.9 / 67.5 -> 30.6 / 42.8 / 61.4. Training (wide rows): d_pair 256 L 128 / 256 / 384 79.8 / 108.4 / 151.3 ->
  81.8 / 106.3 / 147.5; 384 x 16 heads L 256 139.3 -> 137.0, x 8 heads L 256 / 384 108.3 / 147.8 -> 108.4 / 147.3; 512 L 128 / 256 96.1 / 143.4
  -> 96.1 / 139.1.
- **(2026-11-17)** `_inference_b200`: ``inference`` on B200 (2026-11-17): the same kernels and values, on two streams. The side stream makes the weight pack (a capture
- **v21** inference pf2 branch: v21: the B200 form of the d_pair 128 pass (per-warp tile loads)
- **v27** non-front path: v27: small_core on this path at L 128 / 256 (d_pair 256 / 384 / 512; an extra bias is folded into the planes already)
- **v26 / v20** non-front core: v26: the mma.sync core (128-key chunks from L 384)
  v20: the core (and its key-split combine) as programmatic dependents
- **(2026-11-17, part 6)** `_FRONT` (inf_front): B200 bf16 inference (2026-11-17, part 6): LayerNorm(single), the q | k | v | g GEMM and the pair pass in ONE launch (``inf_front``,
  apb_rows_sm100.cu), then the core and to_out: 3 launches per batch row instead of 5. FOLDJET_ENGINE_APB_B200_FRONT=0 / 1 forces off / on (where
  the kernel serves: d_pair 128 / 256, L % 128 == 0); FOLDJET_ENGINE_APB_B200_FRONT_PB: its pair blocks (0: the kernel's rule).
- **v24** (2026-11-18) `_front_pb`: inf_front's ``pblocks``. v24 (2026-11-18): at L 256 (d_pair 128, D 384) the overlapped roles in one wave (``inf_fronto_k``, 6 pair
  tiles per pair-only block): standalone after an L2 flush (CUPTI) 12 x 128 12.8 -> 10.6 us, 16 x 128 14.0 -> 13.3, 24 x 128 14.4 -> 11.7;
  D 512 (16 x 128 d 512) 15.7 -> 16.5 and L 128 6.2 -> 7.7: the default split there. Step (master eval L 256, interleaved replays): 12 x 128
  28.5 -> 26.7, 24 x 128 30.6 -> 27.7, 16 x 128 28.7 -> 29.5 us (not at 16 heads). L 384 (12 / 24 heads, D 384): KA 6 / 8 level,
  10 / 13 / 16 1.5-7 us slower.
- **v20** (2026-11-17) / **v24** (2026-11-18) `_front`: v20 (2026-11-17): d_pair 256 at L 128 too (master eval, 400 interleaved replays, trimmed means: 16 x 256 + gate constant 28.67 ->
  26.62 us, 16 x 256 level 26.63 -> 26.62; at L 256 it loses 2-4 us)
  v24 (2026-11-18): with the overlapped roles (``_front_pb``) also at L 384 for 12 / 24 heads at D 384 (master eval, interleaved replays:
  12 x 128 36.9 -> 35.2, 24 x 128 40.2 -> 37.0 us; 16 heads level, D 512 +4, L 512 / 640 level to +6: not there)
- **v23 / v26** (2026-11-18) `_SMALL`: v23 (2026-11-18): at L 128 / 256 the core as ``small_core`` (apb_rows_sm100.cu: a CTA per head and query block, mma.sync, launched as
  the front's programmatic dependent) instead of attn_inf (tcgen05, 16 work items). 1: the rule below; 2: to_out fused wherever small_core
  runs; 0: attn_inf + cuBLAS to_out.
  v26 (2026-11-18): the fused form (core + to_out in one launch: a cluster of the heads of a 16-query block exchanges the gated o by
  st.async into each peer's shared memory; 24 heads: 2 heads per CTA, a cluster of 12) at d_pair 128, L 128 (``_small_fused``).
- **v26** `_SCQB`: v26: queries per CTA of the fused form (16 / 32 / 64): the o exchange per CTA is (H - heads per CTA) slots of that many rows
- `_small_core` (r42 / r43; v26): measured (master eval, interleaved graph replays, attn_inf -> small_core then cuBLAS to_out): L 256 16 x 128 30.72 -> 29.49 us, 12 x 128
  28.69 -> 27.25, 24 x 128 30.60 -> 29.97, 16 x 128 (d 512) 32.37 -> 30.73; d_pair 256 L 128 26.63 -> 24.59 (r42 / r43); d_pair 128 L 128
  core-only level to one timer step slower (12 x 128 20.47 -> 22.53); v26: d_pair 128 L 128 fused (``_small_fused``)
- **v26** `_small_fused`: v26 (master eval, interleaved graph replays, L2 flushed, trimmed means; attn_inf + cuBLAS to_out -> fused, 16 queries per CTA):
  L 128 12 x 128 20.5 -> 18.4 / 18.4 -> 16.4, 16 x 128 (d 512) 22.5 -> 18.5 / 19.7, 24 x 128 20.5 -> 19.5, 16 x 128 level (18.5);
  32 queries per CTA: about half of that; 64 (v23's form, 64 KB of o per CTA): level to +1.2. L 256: +2 to +10 us (the core-only form
  stays); d_pair 256 L 128 (r42 / r43): level.
- **v26** (2026-11-18) `_SMALL_LONG`: v26 (2026-11-18): at L 384 / 512 / 640 the core as ``small_core`` in 128-key chunks (running maximum), no key split and no combine launch,
- **v27** (2026-11-18) `_SMALL_NF`: v27 (2026-11-18): the non-front inference path (d_pair 256 / 384 / 512, where inf_front does not serve) at L 128 / 256: 2 the fused
  small_core (core + to_out) at L 128, 1 the core-only small_core at L 256, 0 attn_inf + cuBLAS to_out. FOLDJET_ENGINE_APB_B200_SMALL_NF overrides.
- **(2026-11-17, part 6)** `_b200_tf32_core`: (2026-11-17, part 6) the attributes the class now reads: its device, and no -DQPAIR TF32 build (that one has no -DKPERM key order)
- **(2026-11-17)** `_tc32`: fp32 inference on B200: the pair pass on the TF32 tensor cores (``pair_bias32_tc``) where it is the faster one (measured alone, L 128 /
  512, 2026-11-17: 16 x 128 86 -> 47 us, 16 x 512 244 -> 135 us, 24 x 128 148 -> 51 us at L 512; at L 128 its fixed part makes it level or
  slower, and 8 heads' fp32 pass is short: 8 x 384 106 -> 125 us at L 512).
- **(2026-11-17, part 6)** `_PF32`: B200 fp32 inference (2026-11-17, part 6): the pair pass on tcgen05 kind::tf32 (``sm100.apb_pair_fwd32``). FOLDJET_ENGINE_APB_B200_PF32=0 / 1
  forces off / on (L % 128 == 0, d_pair % 64 == 0).
- **(2026-11-17)** `_pf32`: measured (2026-11-17, A / B, fp32 eval step, FMA or mma.sync TF32 pass -> tcgen05): 8 x 384 L 256 / 384 / 512 / 768 64.5 / 98.3 / 145.4 /
  264.2 -> 55.3 / 83.9 / 120.8 / 206.8 us; at L 512 every layout: 16 x 128 84.0 -> 73.7, 12 x 128 79.9 -> 71.7, 24 x 128 92.2 -> 75.8,
  16 x 256 116.7 -> 96.3, 16 x 384 167.9 -> 118.9, 16 x 512 172.0 -> 143.4
- **(2026-11-17)** `_inference32_b200`: B = 1 (2026-11-17): the packs and the pair pass (+ ``planes_fix``: extra_pair_bias, the pad to ``lp``) on the side stream beside LN and
  the GEMMs, as ``_inference_b200``.

## B200 training
- **(2026-11-17)** `_DXA_FIRST`: B200 training backward: dxa = dqkvg W (the head of the tail dxa -> ln_bwd -> finalize) is issued before dW q|k|v|g (a side stream).
  Measured (2026-11-17, master train, graph timing, after / before): 12 x 128 L 128 / 512 71.5 / 137.0 -> 69.4 / 133.1 us, 16 x 128 L 128 /
  512 / 768 75.6 / 143.1 / 227.0 -> 71.6 / 139.1 / 218.9, 16 x 256 L 384 / 512 153.2 / 204.6 -> 149.4 / 200.7. FOLDJET_ENGINE_APB_B200_DXA_FIRST=0: after.
- **v23** (2026-11-18) `_DQB_SMALL`: v23 (2026-11-18): at L 128 the backward dQ + dbias pass as ``dqb_small`` (apb_rows_sm100.cu: a CTA per head and 32 query rows, mma.sync, no
  dQ combine: NH L / 32 CTAs instead of attn_dqb's NH work items). FOLDJET_ENGINE_APB_B200_DQB_SMALL=0: attn_dqb.
- **v23** `_dqb_small` call: v23: the query rows split over NH L / 32 CTAs (the same quantities)
- **v27** (2026-11-18) `_SBWD`: v27 (2026-11-18): the training attention backward at L 128 / 256 in ONE launch (``small_core_bwd``: gate_bwd + attn_dkv + dqb + qkv_bwd;
  a CTA per head and SBWD query / key rows). 0: the separate stages. FOLDJET_ENGINE_APB_B200_SBWD overrides.
- **v27** `_FSPLIT`: v27: finalize_red split into its three parts, each launched on the stream that makes its inputs (dWf part after the pair backward on
  side 1, the copies after the dW GEMMs on side 0, the row columns after ln_bwd on main). FOLDJET_ENGINE_APB_B200_FSPLIT=0: one launch at the end.
  Measured (master train, A / B, the same bits): 16 heads L 128 -0.5 .. -1.9 us, L 256 -0.6 .. -3.0, L 384 -0.2 .. -1.6, L 768 level;
  12 heads L 128 +1.5, L 768 +4.1: 16 heads up to L 512 only.
- **v29** `_FS12` / `_FS24_L` / `_FR_MAXH`: v29: the parts form at 12 heads up to L _FS12 (0: never) and at 24 heads at the lengths _FS24_L (16 heads: L <= 512 as above);
  _FR_MAXH: the most heads finalize_red serves. A / B (master train r147 24 x 128, one launch -> parts): L 256 79.9 -> 76.1 us (with the
  pair backward reserve 16), L 384 114.7 -> 111.5, L 512 149.7 -> 148.5 (measurer: 149.5 -> 153.7, not taken), L 640 201.4 -> 197.6, L 768
  248.7 -> 247.0, L 128 53.3 -> 54.5 (not taken); r146 12 x 128 L 256 69.8 -> 70.9 (not at 12 heads).
- **(2026-11-17, part 5)** `_P5`: B200 training, d_pair 128 tail (2026-11-17, part 5; measured per head count, ``_apb/ab.py`` interleaved graph replays):
  acc_reduce + finalize in one launch (``finalize_red``) at <= 16 heads (24 heads: its 24-head column sums per thread lost 2-10 us);
  the gate backward with every lane busy (``gate_bwd2``) at 12 heads (24: no gain); bias^T made in the forward beside the core
  (``bias_transpose64``, 64-block persistent grid) at <= 16 heads or L <= 256 (24 heads L 768: 10 us slower than the backward's own
  transpose beside dWo). FOLDJET_ENGINE_APB_B200_P5=0: the part 4 forms everywhere.
- **(2026-11-17, part 6)** `_BIASNT`: B200 training backward (2026-11-17, part 6): attn_dkv reads the bias as stored (``-DBIASNT=1``) where neither the forward nor the
  backward should transpose it. FOLDJET_ENGINE_APB_B200_BIASNT=0: never (the backward transposes); =all: everywhere (no forward transpose).
- **(2026-11-17)** `_pbtc_reserve`: card's memory rate rather than by its SM count. Measured (2026-11-17, master train, graph timing, reserve 8 / 32 / 56): 16 x 128 L 384 /
  512 / 768 120.5 / 139.2 / 223.2 -> 110.4 / 135.5 / 227.1 / (56) 114.4 / 145.2 / 244.9 us; 12 x 128 100.3 / 130.8 / 198.4 -> 98.1 /
  131.0 / 206.8; 24 x 128 118.6 / 155.5 / 266.2 -> 118.7 / 163.6 / 281.9. FOLDJET_ENGINE_APB_B200_PBTC_RESERVE forces.
- **v20** (2026-11-17) `_pbtc_reserve` L 128: v20 (2026-11-17, master train L 128, reserve 32 -> 64 / 96, trimmed means): 12 x 128 61.5 -> 61.4 / 59.4 us, 16 x 128 (d 512) 71.7 ->
  69.6 / 69.6, 16 x 128 65.5 -> 63.5 / 63.4, 24 x 128 70.1 -> - / 67.6; at L 256 both lose 2-4 us
- **v27** `_pbtc_reserve` L 128: v27 (with small_core_bwd, master train, 96 -> 80): r147 -2.1, r148 -1.8 us, r146 / r222 level
- **v27** `_pbtc_reserve` L 256: v27 (with small_core_bwd, 32 -> 48): r146 -3.1, r147 -2.5, r148 -2.2, r222 -6.0 us; 56 / 64 / 72 less
- **v29** `_pbtc_reserve` 24 heads: v29 (24 heads, finalize parts; r147 reserve 8 / 16 / 24 / 32 / 40: 79.9 -> 76.1 / 76.7 / 76.7 / 76.6 us)
- **v20** (2026-11-17) `_PDL`: B200 bf16 training (v20, 2026-11-17): the main stream's own kernels launched as programmatic dependents of the kernel before them (PDL:
  attn_fwd2 / attn_dkv -DPDLW=1, the row passes gate_rows / gate_bwd / qkv_bwd / ln_bwd / finalize_red through the extension's pdl_go; each
  opens with griddepcontrol.wait, so the values are the same). Measured (master train, graph replays interleaved, off -> on): L 128 12 x 128
  63.5 -> 61.4 us, 16 x 256 77.8 -> 73.7, 16 x 384 90.1 -> 86.0; L 256 24 x 128 88.1 -> 84.0, 16 x 256 104.4 -> 98.4; L 512 / 768 level to
  2-8 us slower (12 x 128: 125.0 -> 127.0, 190.5 -> 198.7): L <= 256 only. FOLDJET_ENGINE_APB_B200_PDL=0 / 1 forces off / on.
- **(2026-11-17)** `_bwd_reserve`: Measured (2026-11-17, master training, graph timing, reserve 0 / 8 / 20): d_pair 128 x 12 heads L 256 / 512 / 768 92.1 / 141.1 /
  212.9 -> 86.0 / 134.8 / 209.0 us at 8 (20: 85.7 / 134.9 / 215.0); a wide pair's backward is the whole step from L 512 on and loses what
  it gives up (d_pair 256 L 512 / 768 204.8 / 362.5 -> 207.2 / 370.5 us), so it reserves only up to L 256 (112.4 -> 110.5 us).
- **v25** (2026-11-18) `_NOCOPY`: v25 (2026-11-18): B200 bf16 / master training of 16 x 32 heads at d_single 512 (W == d_single: no head padding): the dW q | k | v | g GEMM
  rows and dWo ARE the parameter gradients -- ``backward_nc`` returns the two GEMM outputs, the autograd function hands out views of them, and
  finalize_red_nc (no copy blocks; it reads neither GEMM output) runs on the main stream beside the GEMMs. The same values (bitwise).
  Measured (master train r148, graph replays interleaved, trimmed means, off -> on): L 128 63.6 / 63.5 -> 61.3 / 61.0 us, L 256 84.0 / 81.5 ->
  83.4 / 83.5, L 384 110.4 / 108.6 -> 107.3 / 108.4, L 512 135.1 -> 133.0, L 768 218.4 -> 215.6; the other unpadded layouts (12 x 32, 24 x 16
  at 384: 5 MB less to copy) level to +1.6 us -- not routed. FOLDJET_ENGINE_APB_B200_NOCOPY=0: the copying finalize everywhere.
- **v25** nocopy finalize: v25: finalize reads only acc: it runs beside dWo / dW q|k|v|g, whose outputs are the gradients themselves
- **v25** `_nocopy`: v25: B200, 16 x 32 at 512 (no head padding)
- **v26** `_TRF`: v26: the bf16 training forward at L 128 (d_pair 128) as ONE launch for the core, the gate and to_out (``small_core_train``,
  apb_rows_sm100.cu: the fused small_core form with attn_fwd2's scaling, also writing O / LSE / og for the backward); the value is the
  queries per CTA (16 / 32), 0: attn_fwd2 -> gate_rows -> cuBLAS to_out. FOLDJET_ENGINE_APB_B200_TRF overrides.
- **v26** `_train_fused`: v26 (master train L 128, interleaved replays, trimmed means, attn_fwd2 + gate_rows + to_out -> fused 16 / 32 queries per CTA): 12 x 128
  53.6 -> 51.3 / 51.3, 24 x 128 60.3 -> 59.4 / 59.4, 16 x 128 (d 512) 60.4 -> 57.4 / 57.4, 16 x 128 58.6 -> 54.2 / 54.8; gradients within
  6e-3 (relative to the max) of the attn_fwd2 path
- **v26** forward fused call: v26: core + gate + to_out in one launch (O, LSE, og saved as attn_fwd2 / gate_rows write them)
- **v26** attention backward: The v26 attention backward up to dqkvg on the main stream (gate_bwd, attn_dkv, attn_dqb / dqb_small, qkv_bwd; dWo and the bias
- **v28** (2026-11-18) `_GEMM_FIRST`: v28 (2026-11-18): the q | k | v | g GEMM captured before the side stream's pair pass (graph node order), so its CTAs take SMs first
  instead of queueing behind the pair pass's persistent grid (timeline r148 L 256: the GEMM 14.8 -> 20.9 us behind the pass; first: 8.4 ->
  12.0, the pass 9.1 -> 11.7 us beside it). A / B (master train, interleaved replays, trimmed means, the same bits): L 256 r147 83.2 -> 80.4,
  r222 75.2 -> 74.7, r148 / r146 level; L 384 / 512 r148 106.0 / 133.6 -> 104.5 / 132.5, r222 103.9 -> 102.6, r146 level; L 768 r146 198.6
  -> 193.6, r148 223.5 -> 218.3, r222 216.2 -> 213.8, r147 +3.4; L 640 level; L 128 +1.3 to +2.7 (not routed). Wide pairs (d_pair 256-512,
  the tcgen05 / wide pass) lose: r223 / r225 / r226 / r47 L 256 / 384 +3 to +14 us -- d_pair 128 only. FOLDJET_ENGINE_APB_B200_GEMM_FIRST = 0 / 1
  forces.
- **v28** `_PREP_MB`: v28: prep_ln's minimum blocks per SM at D 512 (__launch_bounds__(256, 5)): without it the D 512 launch took 64 registers a thread, 4
  blocks per SM, and the 16 x 32 pack + LayerNorm (689 blocks) ran in two waves after the flush -- 6.2 -> 4.4 us (r148, timeline). A / B
  (master train r148, the same bits): L 128 / 256 / 384 / 512 55.4 / 78.5 / 108.8 / 135.5 -> 53.4 / 75.9 / 106.0 / 133.6 us. D 384 (48
  registers, 5 blocks per SM already) keeps the plain build. FOLDJET_ENGINE_APB_B200_PREP_MB=0: off.
- **v28** prep_mb: v28: one wave at D 512
- **v28** `_PF2_TMIN`: v28: the training forward runs pair_bias_fwd2 (v21's 8-lane-issue form, the same bits) from L 256 at 16 heads, else from L 384. A / B (with
  the GEMM first): L 256 r148 75.9 -> 73.9, r222 74.4 -> 74.0; 12 / 24 heads +1.4 / +0.8 (kept from 384). FOLDJET_ENGINE_APB_B200_PF2_TMIN forces.
- **(2026-11-17)** `_forward_b200`: ``forward`` on B200 (2026-11-17): the same kernels and values on two streams, as ``_inference_b200``: the weight pack and each row's
- **(2026-11-17)** `_backward_b200`: ``backward`` on B200 (2026-11-17): the same kernels and values, the independent stages on three streams per batch row --
- **v20** forward pdl: v20: the main stream's own kernels as programmatic dependents
- **v20** backward pdl: v20: the main stream's own kernels as programmatic dependents
- **v28 / v21** forward: v28: the q | k | v | g GEMM captured before the side pair pass (its CTAs take SMs first)
  a wide pair: (row stats, unmasked bias) for its backward
  L 128: +-2 us, one timer step either way
  v21: the B200 form of the d_pair 128 pass (the same bits)
- **v27** small_core_bwd: v27: gate_bwd + dkv + dqb + qkv_bwd in one launch; the pair backward and dxa / dW start together after it
- **v27** finalize parts: v27: finalize_red's parts where their inputs are made (the same blocks: the same bits)
