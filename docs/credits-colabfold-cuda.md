# Credits: colabfold-cuda

Kernels and techniques of FoldJet Engine that come from, or were guided by, https://github.com/sokrypton/colabfold-cuda (branch
`opus-55-opt-h100`, Beerware, Sergey Ovchinnikov; licence text in [`licenses/colabfold-cuda-LICENSE.txt`](../licenses/colabfold-cuda-LICENSE.txt),
notice in [`licenses/THIRD_PARTY_NOTICES.md`](../licenses/THIRD_PARTY_NOTICES.md)). Only exact, accuracy-standard-preserving pieces are
taken: nothing gated by colabfold-cuda's `--approx` levels, no FP8 / e4m3, no bit-trimming of weights or activations.

colabfold-cuda's code is written largely by agent sessions under the `sokrypton` account; its commits carry `Co-authored-by:` trailers
for human contributors. The accounts below are read from `git log` of the colabfold-cuda files named in each row.

| engine file | colabfold-cuda source (commit) | what was taken | colabfold-cuda contributors of that source |
|---|---|---|---|
| `src/foldjet_engine/kernels/_pdl.cuh`, `_pdl.py`; PDL hunks of `conditioned_transition/cuda/token_dit_rows.cu`, `gemm_swiglu_sm90.cu` | `dev/opus/TECHNIQUES.md` sec. 2.2 @ 147b299c2480468cd6f58784368d408c1cdc2853 | the technique only ("issue everything independent before `griddepcontrol.wait`": weight stages, tables, residual rows load under the previous kernel's tail). No device code copied: the helper follows this project's own `fjepdl` (`pdl.cuh`, written for colabfold-cuda's AF3 port by this project) | `sokrypton` (TECHNIQUES.md), see its `git log` |
| `src/foldjet_engine/kernels/trimul_inproj/cuda/h100_sources/b200style/k1self.cu`, `k3self.cu` | `af3/src/tin90.cuh` (`tin90K`, `toutg90K`) @ 147b299c2480468cd6f58784368d408c1cdc2853 | the schedule idea only: independent warpgroups without a producer or shared tiles, resident weights, planes staged in the buffer the tile came in and stored by TMA; the incoming direction's planes written in the outgoing layout (cf contracts both directions in that layout), at L 320, 1152, 1216, 1408, 1472. No device code copied (built on this project's `tmn_kernels.cuh`) | `sokrypton`, see `git log` of the file |

Code and ideas taken from **sokrypton/colabfold-cuda** (https://github.com/sokrypton/colabfold-cuda, branch `opus-55-opt-h100`;
Beerware, Sergey Ovchinnikov; the notice is in `licenses/colabfold-cuda-LICENSE.txt`). One entry per ported kernel: the upstream
file and symbols, the upstream commit, the contributor accounts of that file's history (`git log --format='%an <%ae>' <commit> -- <file>`
and the `Co-authored-by` trailers of its commits, as in colabfold-cuda's own `CREDITS.md` convention), and the engine file that holds it.
Append only; keep the commit hash, it is what the next upstream diff starts from.

## token DiT GEMM tile forms (bf16)

- upstream: `af3/src/denoisegemm90.cuh` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- `f16ZeroY1WgK`, `f16ZeroY192x96K`,
  `f16Tile192_3WgWsPersistK`, helpers and wgmma atoms
- engine: `src/foldjet_engine/kernels/conditioned_transition/cuda/denoisegemm_bf16_cf.cuh` (device bodies, bf16, f32 accumulate, HACC
  arms removed, bias epilogue added; every changed line is marked `[fje]`), glue `gemm_bf16_persist_sm90.cu` / `gemm_bf16_persist.py`
- contributors of the upstream file's history: sokrypton <so3@mit.edu> (110 commits), bio-rat <etudeofmemories8698@gmail.com> (2);
  `Co-authored-by` trailers: Stanislav S Moroz (s2-m), BIO-RAT, Danial Gharaie, Zhen Cao, Alex Naka, Travis Pinney, and the AI
  agents named in the trailers (Claude, Fable, Gemini, ChatGPT); the colabfold-cuda comments credit further ideas inline (kept in the copied bodies)

New rows are added at the end by each port, with the colabfold-cuda commit hash the code was taken at.

## token DiT attention kernels: C7512 removal (idea only, no code copied)

- upstream: `dev/opus/TECHNIQUES.md` sections 1 and 2.1 @ 147b299c2480468cd6f58784368d408c1cdc2853 -- the audit recipe (`grep C7512` in the
  ptxas log: wgmma serialised for lack of registers, with spills) and the pattern "remove wgmma serialisation by making the live set fit"
- engine: `src/foldjet_engine/kernels/augmented_attention/cuda/attn_{fwd,fwd_rq,dkv,dq,dqb}.cu` -- no upstream device code is used; the live
  set is made to fit by a producer-warpgroup / consumer register split (`setmaxnreg`, build define `RSPLIT`), the same device technique the
  engine's own `anthropic_v5` rows use

## `pair_block` tail + transition (agent a3)

- engine file: `src/foldjet_engine/kernels/pair_block/cuda/tail_transition_sm90.cu`
- cf file / symbol: `af3/src/gout90.cuh`, `goutTrans3F16K` (design only: no cf device text copied; the accumulation / SwiGLU forms
  of cf's kernel are f16 and are not used), cf commit 147b299c2480468cd6f58784368d408c1cdc2853
- what was taken: the work split of three warpgroups (one producer, consumers of 64 rows sharing one four-to-six slot weight ring), the
  look-ahead of the next hidden chunk's [a | b] chain under this chunk's SwiGLU, releasing the pair tile before the transition starts
- contributors of `gout90.cuh` (`git log`, cf @ 147b299c): sokrypton (66 commits), Zhen Cao (1); `Co-authored-by` trailers: BIO-RAT,
  Danial Gharaie, Alex Naka, Stanislav S Moroz, Travis Pinney, CZ / zhencao2006 / Zhen Cao, Sanjyot Shenoy, R (ramithuh); agent tags
  Claude Opus 5.5 / 4.7 / 4.6, Claude Fable 5.2, Gemini
- device code is OUR OWN: the engine's `tri_tail_sm90<true>` and `transition_fwd_fused` statements in the schedule of our cf-side
  `af3/src/fje/fuse_pair_d3.cuh` (`tailTrans3oK<1, 2, false>`)

## `pair_block` tail + front (agent c23)

- engine file: `src/foldjet_engine/kernels/pair_block/cuda/tail_front_sm90.cu`
- cf file / symbol: `af3/src/goutggin90.cuh`, `goutgGin90K` (idea only: no cf device text copied; cf's f16 / FP8 forms are not used),
  cf commit 147b299c2480468cd6f58784368d408c1cdc2853
- what was taken: the starting-node tail and the ending-node front in one kernel, so the ending node's transposed pair read disappears
- device code is OUR OWN: the engine's `tri_tail_sm90<true>` and `tri_front_sm90<3>` statements in the schedule of our cf-side
  `af3/src/fje/fuse_pair_kernels.cuh` (`tailFrontK`)

## Transition at 64 channels: weights resident in shared memory (idea only, no code copied)

- upstream: `af3/src/trans90.cuh` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- `trans64_90K` (all 96 KB of the 64-channel transition's weights
  loaded once per CTA, three warpgroups of 64 rows)
- engine: `src/foldjet_engine/kernels/transition/cuda/wide/kernels/transition_fwd_d64_res.cu` (forward) -- written from the engine's own D = 64
  kernel; no upstream device code is used
- contributors of the upstream file's history: sokrypton (20 commits); `Co-authored-by` trailers: the AI agents named there (Claude)

## Transition backward at 128 channels: specialised warpgroups (idea only, no code copied)

- upstream: `af3/src/trans90.cuh`, `af3/src/goutggin90.cuh` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- persistent CTAs with resident operands,
  warpgroups with separate jobs and a `setmaxnreg` register split
- engine: `src/foldjet_engine/kernels/transition/cuda/transition_fused_bwd_wgspec_sm90a_kernel.cu` -- written from the engine's own D = 128
  backward; no upstream device code is used

## atom DiT row kernels with the atoms as the wgmma N (idea only, no code copied)

- upstream: `af3/src/atomffn90t.cuh` (the transposed atom FFN: weights as the A operand, atoms as N, gate / value products behind the previous
  squeeze) and `af3/src/atomffn90ln.cuh` (`atomQkv90LnK`: one warpgroup per projection, the weights resident in a persistent CTA)
  @ 147b299c2480468cd6f58784368d408c1cdc2853
- engine: `src/foldjet_engine/kernels/augmented_attention/cuda/sm90_atom/{post90t,pre90t,tr_bwd90t,post_bwd90t,pre_bwd90t}.cu`, `row90t.cuh`, `wg90t.cuh`, `bwd90t.cuh` -- written for this
  engine's weight packs, model options (UP / NOOUT / PARS / RMS / KQLN), saved tensors and bf16 roundings; no upstream device code is used
- contributors of the upstream files' history: sokrypton <so3@mit.edu> (17 + 31 commits), bio-rat <etudeofmemories8698@gmail.com> (2);
  `Co-authored-by` trailers: BIO-RAT, Stanislav S Moroz (s2-m), Zhen Cao, Danial Gharaie, and the AI agents named in the trailers (Claude,
  ChatGPT, Gemini)

## token DiT attention backward, dQ + dbias (ideas only, no code copied)

- upstream: `dev/opus/TECHNIQUES.md` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- persistent CTAs fed by a producer ring that never drains,
  staging a product in shared memory and storing it by TMA in whole rows, phase pricing before optimising, the one-wave tile choice on 132 SMs
- engine: `src/foldjet_engine/kernels/augmented_attention/cuda/attn_dqb.cu`, `dqb_chunks` in `augmented_attention/cuda/__init__.py`

## token DiT dK / dV pass: persistent CTAs, overlapped products, staged TMA stores (ideas only, no code copied)

- upstream: `dev/opus/TECHNIQUES.md` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- one-wave persistent CTAs with a producer ring (2.7),
  ALU work and loads hidden under in-flight wgmma (2.4), the product staged in shared memory and stored by TMA (2.11), pricing a kernel's
  phases with skip switches (1)
- engine: `src/foldjet_engine/kernels/augmented_attention/cuda/attn_dkv.cu` -- no upstream device code is used

## OuterProductMean inference, the fused fp32-accumulating kernel (device code copied)

- upstream: `af3/src/opm16fused90.cuh`: `opm16FusedK` with its barrier / TMA / wgmma helpers, @ 147b299c2480468cd6f58784368d408c1cdc2853
- engine: `src/foldjet_engine/kernels/integrations/csrc/opm_fused_cf.cuh` (route 5 of `opm_fused_infer`; the shapes it serves: `opm_train.CF_DEPTHS`)
- changed (marked `[fje]` in the file): bf16 operands without the power-of-two pre-scale, this engine's operand layout read by a 3-D TMA box, the pair
  divisor from mask bit rows, an optional residual, a separate output. Not taken: `opm16Fused3WgK`, whose first product accumulates in fp16
  (approximation-gated upstream)
- contributors of the upstream file's history: see the next entry

## MSA pair-weighted averaging tail + MSA transition in one kernel (schedule only, no device text copied)

- upstream: `af3/src/trans90.cuh`: `msaOutTrans64K` @ 147b299c2480468cd6f58784368d408c1cdc2853
- engine: `src/foldjet_engine/kernels/pair_weighted_averaging/cuda/out_transition_sm90.cu`
- what was taken: the tile (64 alignment rows of one token, three independent warpgroups, all weights resident), the msa between the two updates kept
  on chip, the next tile's contraction output issued as soon as the gated product is formed. The numerics are this engine's (bf16 rows, its LayerNorm and
  sigmoid; upstream's `tanh.approx` sigmoid and fp32 msa are not used)
- contributors of the two upstream files' history: sokrypton <so3@mit.edu>; `Co-authored-by` trailers: Zhen Cao (zhencao2006), Stanislav S Moroz (s2-m),
  BIO-RAT (bio-rat), Alex Naka (ANaka), and Claude

## TriangleAttention inference core, 4 pair rows x 3 query tiles (H100, device code)

- upstream: `af3/src/flash90.cuh` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- `streamRows16_4x3K` (its exact, `--approx 0` branch), `loadKv4` / `tma3`
  and the other helpers it uses, `PVAcc<false>`, `mmaS_SS`, `mmaOL`, `fillTailBal`, `tailBalItem`
- engine: `src/foldjet_engine/kernels/triangle_attention/cuda/h100_sources/triattn_stream_cf.cuh` (device body; changed parts are marked `[fje]`), glue
  `triattn_stream_cf_sm90.cu`, loader and route `h100_t64.core_stream` / `stream_serves`
- changed: fp32 P V sums in the 4x3 form (upstream: fp16 sums, V / 256, a rerun after an overflow), separate q / k / v buffers, bias / scale operand,
  bf16 output, batches, dead key tiles skipped from the key mask, bias read in either orientation.  Not taken: the fold exponential and every other
  `--approx` branch, e4m3 operands, environment switches
- the wide form (template flag `WIDE`, engine code): the gate as one more ring stage behind the key tiles and u = sigmoid(g) o in the epilogue, tasks grouped by heads
- contributors of the upstream file's history: sokrypton <so3@mit.edu> (171 commits); `Co-authored-by` trailers: Stanislav S Moroz (s2-m), BIO-RAT,
  Alex Naka, Travis Pinney, Danial Gharaie, Zhen Cao, Sanjyot Shenoy, SanggeunParrk, Ramith Hettiarachchi, and the AI agents named in the trailers
  (Claude, ChatGPT, Gemini)

## TriangleAttention inference core for short pairs, resident bias (H100, device code)

- upstream: `af3/src/flash90.cuh` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- `flash90K` as `shortBias200` instantiates it (its exact, `--approx 0` branch,
  `stepPipe` with the early stage release), its layout `RBLay`, `mmaS`; the helpers are those of the 4 x 3 core above
- engine: `src/foldjet_engine/kernels/triangle_attention/cuda/h100_sources/triattn_short_cf.cuh` (device body; changed parts are marked `[fje]`), glue
  `triattn_short_cf_sm90.cu`, loader and route `h100_t64.core_short` / `stream_serves`
- changed: 1 - 4 whole key tiles (upstream: 4, with a short last one), an item shape of 4 rows x 1 query tile besides 2 x 2, separate q / k / v buffers, bias / scale
  operand, bf16 output, batches, dead key tiles skipped from the key mask, bias read in either orientation.  Not taken: every `--approx` branch, e4m3 operands,
  environment switches
- the gated form (template flag `GATED`): upstream's own layout with the gate behind the queries in their slot; the sigmoid and its roundings are the engine's
- contributors: as for the 4 x 3 core (the same file)

## PairformerBlock boundary kernels (device code)

- upstream @ 147b299c2480468cd6f58784368d408c1cdc2853: `af3/src/tout90.cuh` (`toutGin90K`), `af3/src/goutggin90.cuh` (`goutgGin90K`), `af3/src/gout90.cuh`
  (`goutTrans3F16K`, `ldTile128`, `stTile128`, `downFirst`, `chainRS64`), `af3/src/trans90.cuh` (`tr90` helpers), `af3/src/zstream.cuh` (`zs`)
- engine: `src/foldjet_engine/kernels/pair_block/cuda/{trimul_tail_front,tail_front,tail_transition}_sm90_cf.cu`, `cf_helpers.cuh`; the weight
  folds (`foldLnK`, `foldZeroSumRowsK`, the Transition's weight ring) are restated in `pair_block/cuda/__init__.py`
- the plain 16-bit forms, specialised by hand: nothing gated by `--approx`, no FP8, no bit trimming, and every wgmma accumulates in fp32. Where cf
  accumulates in fp16 the engine differs: the attention bias is an fp32 product, and the Transition's hidden products are fp32 in two consumer
  warpgroups (cf: three). Each file's header lists its changes
- OPT-IN, off by default (`pair_block.cuda.HACC`, environment `FOLDJET_ENGINE_CF_HACC`): `tail_transition_sm90_cf_hacc.cu`, cf's fp16-accumulated
  arms of `goutTrans3F16K` as they are upstream: the hidden products in fp16 on three consumer warpgroups (`chainRS64h`, cf level 0, 1), also the
  gate, out-projection and Ws products in fp16 with cf's non-finite check (`HACC_W2`, `mmaRS128h`, `zs::nonfinite2`, 2), and with `AB128`
  (`packF16RingFoldAbK`'s ring, 3). cf's rerun after an overflow is not ported (the flag is only reported). HACC 1 runs only from
  `HACC_MIN_LENGTH` (default 384, environment `FOLDJET_ENGINE_CF_HACC_MIN_LENGTH`); below it the fp32 form runs
- OPT-IN, off by default (`pair_block.cuda.HACC_TG` / `HACC_GG`, environment `FOLDJET_ENGINE_CF_HACC_TG` / `_GG`):
  `trimul_tail_front_sm90_cf_hacc.cu` and `tail_front_sm90_cf_hacc.cu`, cf's level-2 `TG_HACC` (`toutGin90K`) and `GG_HACC` (`goutgGin90K`)
  arms: the gate, out-projection, q / k / v and bias products accumulated in fp16 (m64n128k16.f16, m64n8k16.f16). The shared fp16 chains are in
  `cf_hacc_helpers.cuh` (`chainRS64h`, `chainRS128h`, `chainRSh`, `chainRS8h`, `nonfinite2`)
- contributors of the upstream files' history: sokrypton (tout90 73, goutggin90 62, gout90 66, trans90 20 commits), Zhen Cao (gout90 1);
  `Co-authored-by` trailers: BIO-RAT, Travis Pinney, Alex Naka, Stanislav S Moroz, Danial Gharaie, CZ / zhencao2006 / Zhen Cao, Sanjyot Shenoy,
  Ramith Hettiarachchi, SanggeunParrk, and the AI agents named in the trailers (Claude, Fable, ChatGPT, Gemini)

## TriangleAttention cores: work-item decode without integer division (H100, batch 6)

- upstream: `af3/src/flash90.cuh` @ 560f103a72d552ab5fd9cfd0aa9da2a266d7ce83 (#1213: `fillItemDiv`, the reciprocal `itemAt` of `streamRows16_4x3K`):
  floor(x / d) = umulhi(x + 1, floor((2^32 - 1) / d)) with host-checked domains, the rotation mode moved to the host
- engine: `triangle_attention/cuda/h100_sources/triattn_stream_cf.cuh` (`fillItemDiv`, `udiv`, `itemAt`; glue `triattn_stream_cf_sm90.cu`) restated on this
  file's own item order and tail map; `triattn_sm90.cu` (the training forward core's task `decode`, `TA_UDIV`) and `triattn_bwd_sm90.cu` (the task decodes of
  the dK / dV and dQ kernels, reciprocals taken at kernel start), the technique only. Bit-identical outputs
- contributors: sokrypton <so3@mit.edu> (commit), `Co-authored-by` DANIAL (Danial Gharaie, Danialgharaie); the commit names ChatGPT for #1213

## TriangleAttention training forward core: next-bias prefetch during PV (idea only, no code copied)

- upstream: `af3/src/tok90.cuh` @ 4b8dd07ffc322652c18e340441eca5d3dbca00a5 (#1226: right after the PV wgmma is issued, wait for the next bias tile and read
  its first packed words; widen them after the product)
- engine: `triangle_attention/cuda/h100_sources/triattn_sm90.cu` (`bias_pre`, `TA_BPRE`): the next sub-step's first 4 of 8 bias ldmatrix loads are issued
  behind this sub-step's PV; the G phase widens them. Bit-identical outputs
- contributors: sokrypton <so3@mit.edu> (commit)

## token DiT short-M GEMM forms (#870 SHORT132, bf16, device code)

- upstream: `af3/src/toma_short90.cuh` @ 3dc910bf (added in 177076c428aa8b6e39758b25ad0e303468ab7c1a, PR #870 by BIO-RAT) -- `f16Short64xBMK` (the
  transposed 64 weight rows x 48 / 24 token rows form) and `f16ShortQkv64K` (64 x 192 / 96), their exact f32-accumulate arms only, and the
  wgmma n24 / n48 atoms
- engine: `src/foldjet_engine/kernels/conditioned_transition/cuda/denoisegemm_bf16_cf.cuh` (`bf16Short64xBMK`, `bf16ShortQkv64K`; changed lines
  marked `[fje]`), glue variants 3 / 4 of `gemm_bf16_persist_sm90.cu`, route `dit_gemm_route._SHORT` / `short_mm` (inference and the training forward)
- changed: bf16 operands; the HACC (fp16-accumulate) arms, the overflow checks and the `warm` load removed; natural weight order (cf permutes the
  weight rows, PERM32) with a one-bf16-per-accumulator staging epilogue (transposed form) or `store8` with the bias epilogue (64 x 192 form).
  Not taken: the e4m3 forms of the same file, the up-SwiGLU forms (gated by `--approx 2` upstream), and the transposed form for the squeeze
  (K 1536), which is slower than cuBLAS in bf16
- contributors of the upstream file's history: sokrypton <so3@mit.edu> (1 commit); `Co-authored-by` trailers of 177076c4: bio-rat
  <etudeofmemories8698@gmail.com>, hat8

## Token attention backward: dQ and dK / dV as a programmatic dependent pair (H100, concept only)

- upstream idea: `af3/src/tok90.cuh` @ 9c4de55c (sokrypton/colabfold-cuda opus-55-opt-h100; commit by Arthur Zalevsky, #819 #1217): everything a kernel
  does not need from the kernel before it (there: the hoisted bias tiles of several ring slots) is issued before `griddepcontrol.wait`
- engine: `attn_dqb.cu` / `attn_dq.cu` `-DPDLT=1` let the next grid launch at their start; `attn_dkv.cu -DPDLW=1` (launched with the programmatic
  attribute) reads only what the dQ pass's predecessors wrote and writes nothing the dQ pass touches, so its one wait is before it exits; the
  launchers `augmented_attention.cuda.backward` / `apb_backward` and `integrations/token_dit_train.py` (`ATTN_PDL`). No device code is copied.
- measured and not taken (scheduling-only forms of 9c4de55c / 4b8dd07f #1226 in `attn_fwd.cu`; patch kept outside the tree): the next bias tile
  read under the P V product (spills: the forward keeps q in registers at 104 registers), per-warpgroup q barriers (neutral), K / V not waiting for
  the parked q (2-3 % slower), the forward as a programmatic dependent with pre-wait bias tiles (neutral after cuBLAS)

## TriangleAttention cf cores: approximate exponentials, opt-in for measurement (H100, device code; agent e1)

- upstream: `af3/src/flash90.cuh` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- `ex2h2Fma`, `ex2h2Fast`, `ex2h2Fast3`, `ex2h2Mid`, `ex2h2Quad8`, `useExpFma`,
  `evalExpH2` (EXP_FMA 1 / 2 / 3 / 6 / 14 / 16: `AF3_FL90_EXPFMA`, `AF3_FL_S16_EF` / `S8_EF` / `D16_EF` / `AF3_LONG_EF`), `ex2h2Fold192s` (#192s, P4 and P6),
  `ex2h2Fold279` (#279), the fold intercepts of `foldB192s` / `foldB279` (EXP_FMA 24 / 25 / 28), the peak shift by 6 and the fold's integer peak
- engine: `src/foldjet_engine/kernels/triangle_attention/cuda/h100_sources/triattn_cf_expf.cuh`, used by `triattn_stream_cf.cuh` / `triattn_short_cf.cuh` under the
  build define `CF_EXPF` (loader switch `FJE_TRIATTN_CF_EXPF`, default 0 = the exact cores, unchanged); not served by default
- changed: the logits are not pre-scaled in the engine, so the argument is one fused multiply-add S c + nm and the fold runs at c = 0 with the integer peak in nm
  (one more HFMA2 a pair than upstream; no |c| <= 1000 limit and no rerun); fp32 P V sums with every form (upstream pairs EF 24 / 28 with fp16 sums in the stream
  kernels)
- contributors: as for the 4 x 3 core (the same file)

## Atom attention approximate forms, OPT-IN (H100, numeric forms; batch-5 measurement)

- upstream: `af3/src/atom.cuh` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- `atomAttentionMMA1WH2` (half pair logits, `ex2.approx.f16x2`) and
  `atomwg::atomAttentionWg90K<HQK, LB, ORD0, PVH>` (`--approx 2`: Q K^T accumulated in f16 from the f16 bias, half max / subtract / exp, P V
  accumulated in f16, the `LF_FL_PVOVF` exponent test), `ex2h2` / `hmax2` / `hsub2`
- engine: `src/foldjet_engine/kernels/augmented_attention/cuda/sm100_atom_local/lattn90_cfa.cu` (`h_attn_fwd_cfa_<MODE>`, `h_pair_bias_h`), the
  `QKV_F16` define of `sm90_atom/pre90.cu` / `pre90t.cu` (row90.cuh, row90t.cuh), route `FOLDJET_CF_ATOM_APPROX` in
  `kernels/integrations/local_dit_h100.py`; default off, not in the prebuild plan
- taken: the numeric forms only; the kernel frame is the engine's `h_attn_fwd` (mma.sync). Changed: the overflow of the f16 P V is redone in f32 inside
  the warp (cf: a host-side rerun of the seed group with `PV_HACC_OFF`), a fully masked row is guarded as in `h_attn_fwd`, the gate stays in post90t,
  bf16 output, LSE written. Not taken: E8 / e4m3 forms, the u8 gate, environment switches of cf
- contributors of the upstream file's history: sokrypton <so3@mit.edu> (36 commits), bio-rat (2), Claude (1); `Co-authored-by` trailers: sokrypton,
  BIO-RAT, Stanislav S Moroz, Danial Gharaie, and the AI agents named in the trailers (Claude, Fable, ChatGPT)

## OuterProductMean inference, the fp16-accumulating 3-warpgroup kernel (EXPERIMENTAL, opt-in, device code copied)

- upstream: `af3/src/opm16fused90.cuh`: `opm16Fused3WgK` (`opm16Fused3WgBody<false>`, its `Lay3`, `mmaN256_f16`), its approximation gate
  (`canRun3Wg`: `--approx >= 1`) and the operand scale of `trunk.cuh` (shift = ceil(log2(S / 32)) split between L and R), @ 147b299c2480468cd6f58784368d408c1cdc2853
- engine: `src/foldjet_engine/kernels/integrations/csrc/opm_fused_cf3wg.cuh` (`opm_fused_infer_f16acc`; the wide prologue writes the scaled fp16 operands under
  the build define `FJE_OPM_F16ACC`), switched on only by `FOLDJET_ENGINE_OPM_F16ACC=1`; off, nothing of it is built or run
- changed (marked `[fje]`): this engine's [i][c][s] left operand by a 3-D TMA box, the pair divisor from the mask bit rows, this engine's normalisation
  order, a bf16 update + bf16 residual, a separate output; the overflow word is a caller-given int32 cleared by the prologue; upstream's whole-pass rerun (PV_HACC_OFF) is replaced by a
  guard kernel on the same stream, `opm16FusedK<true>` (opm_fused_cf.cuh, PDL), a no-op unless the word is set, then the fp32-sum recompute of the call
  on the same fp16 operands, so it is captured in CUDA graphs (`FOLDJET_ENGINE_OPM_F16ACC_GUARD`, default on); taken only at depth >= 1024 and
  length >= 384 (`FOLDJET_ENGINE_OPM_F16ACC_MIN_S` / `_MIN_N`), where it is faster than the main route
- contributors of the upstream file's history: see the entry of `opm16FusedK` above

## One-pass LayerNorm variance clamped at zero (fix, idea only)

- upstream: `af3/src/{common,pairtrack,trunk,...}.cuh` LayerNorm kernels @ da15199c (colabfold-cuda main, "Bug fixes from faster: wrong results ...":
  `rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f)`)
- engine: the one-pass statistics of the Triton LayerNorm kernels `adaln/triton/{inference,training,ln_strided}.py`,
  `layernorm/triton/transpose.py`, `layernorm_linear/triton/{stats,te_style}.py` (`tl.maximum(var, 0.0)`); test `tests/gpu/test_ln_onepass_variance.py`.
  The engine's CUDA LayerNorms (and the colabfold-cuda copies in `pair_block/cuda/*_cf.cu`) are two-pass or already clamped
- `Co-authored-by` trailers of da15199c: Zhen Cao (zhencao2006), Kieran Didi (kierandidi), Carson Andorf (andorfc), David Hyunyoo Jang (daylight-00)

## TriangleAttention training forward cores (BF16 + base-2 LSE) & training PDL / warp-uniform split (H100)

- upstream: `af3/src/flash90.cuh` (`flash90K` / `shortBias200` and `streamRows16_4x3K`, exact `--approx 0` schedules) and `dev/opus/TECHNIQUES.md`
  sections 2.1–2.2 (Hopper PDL `griddepcontrol.wait`/`launch_dependents`, warp-uniform `setmaxnreg` warpgroup split, disjoint `S`/`P` register
  overlap) @ 147b299c2480468cd6f58784368d408c1cdc2853
- engine: `src/foldjet_engine/kernels/triangle_attention/cuda/h100_sources/triattn_train_cf.cuh`, `triattn_train_cf_sm90.cu`, routing in
  `h100_sm90.py` (`TRAIN_CF_CORE`, `TRAIN_CF_MAX_L = 256`), plus Hopper PDL and warp-uniform `wg` spill elimination in `triattn_bwd_sm90.cu`
  and `triattn_mod_sm90.cu`
- changed: native BF16 `Q`/`K`/`V`/`sbias` operands with exact FP32 score and `[O | l]` WGMMA accumulation (`m64n64k16.f32.bf16.bf16` and
  `m64n40k16.f32.bf16.bf16`), base-2 FP32 LSE output `[B, N, H, S]` matching `triattn_bwd_sm90.cu`, Hopper PDL auto-gated to `L <= 128`
  (with env overrides `FJE_TRIATTN_{TRAIN_CF,BWD,MOD}_PDL`), and `FRESH_DBIAS` overwrite fix in `triattn_bwd_qw_sm90`/`triattn_bwd_q8_sm90`.
  No `--approx` or FP8 paths taken
- contributors: as for the `flash90.cuh` and `TECHNIQUES.md` entries above
