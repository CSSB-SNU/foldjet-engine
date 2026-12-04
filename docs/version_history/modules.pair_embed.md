# Version history: `foldjet_engine.modules.pair_embed`

Moved out of the source comments of `src/foldjet_engine/modules/pair_embed.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`.

## PairEmbedAdaLN

### version

- **1**: current value (no dated entry recorded).

### cuda:a100_sm80 / cuda:5090_sm120

- **(no number)** (2026-11-10): the sm_80 build of the H100 kernels.
- **(no number)** (2026-11-12): its sm_120a build.
- cuda:a100_sm80 **2**, cuda:5090_sm120 **1**: current values (no dated entry recorded).

### cuda:b200_sm100

- **1** (2026-11-16): the sm_100a build of the A100 source (kernels/pair_embed_adaln/cuda/sm100).
- **2** (2026-11-17, round 3): lean preparation (bin limits made once, the bool mask viewed, the inference table cached per weight
  version: 4 fewer kernels a call); reduce_parts of the tcgen05 table gradient with 16 partials in flight.
- **3** (2026-11-17, round 3 second part): B200 kernels of its own (pe_adaln_sm100.cuh): forward / row backward reading int64 indices and
  fp32 / bf16 gamma / beta as they are, the weight gradient in the weight's layout; inference from the LayerNorm statistics tables of the
  weights (fwd_s: no per-pair reduction; the tables made once per weight version).
- **20** (2026-11-17, round 3 restart): inference fwd_s at 2 CTAs per SM (was 4; the same bits): S1 L128 / 256 / 384 fp32 eval
  18.3 / 34.7 / 51.1 -> 16.3 / 28.6 / 49.1 us.

### triton:b200_sm100

- **20** (2026-11-17, round 3 restart): the backward row kernel with 1 / 2 / 4 rows a program by B * n (was 8: 16 - 48 programs at S1;
  its partials in another fixed order): fp32 training L128 / 256 / 384 S1 511 / 1003 / 1560 -> 162 / 332 / 604 us.

## PairEmbedGeom

### version

- **1**: current value (no dated entry recorded).

### all cuda keys

- **(no number)** (2026-11-10): the sm_80 build of the H100 kernels.
- **(no number)** (2026-11-12): its sm_120a build.

### cuda:h100_sm90

- **2** (2026-11-23, thin-margins): inference by the one-launch encoder forward of pair_embed_geom_sm80.cu built for sm_90a (no per-call
  preparation kernels): S1 L 128 / 256 / 384 with the LayerNorm 36.2 / 62.1 / 106.0 us -> 24.7 / 47.4 / 83.9 (Triton 36.6 / 61.9 /
  104.8); the same outputs as the Triton kernel; training unchanged.

### cuda:a100_sm80

- **3** (2026-11-23, thin-margins): inference by the one-launch encoder forward of the sm_80 build (as the decoder pair: no per-call
  preparation kernels): S1 L128 / 256 with the LayerNorm 45.1 / 86.0 us -> 32.8 / 70.9 (Triton 46.1 / 88.1); the same outputs (accuracy
  GREEN at L128 / 256); training unchanged.

### cuda:5090_sm120

- **2** (2026-11-13): the RTX 5090's own table gradient (pg120_bwd), the fused LayerNorm + table gradient, the one-launch inference
  forward (pg120_fwd_blk).

### cuda:b200_sm100

- **1** (2026-11-16): the sm_100a build of the A100 source (kernels/pair_embed_geom/cuda/sm100).
- **2** (2026-11-17, round 3): inference on the bf16 table cached per weight version (one launch, no table kernel); training with the lean
  preparation (bin limits made once, bool masks viewed, the table and its gradient one kernel each: 14 -> 7 kernels a step) and
  reduce_parts with 16 partials in flight.
- **3** (2026-11-17, round 3 second part): encoder forward / LayerNorm backward of its own (pe_geom_sm100.cuh, pe_ln_sm100.cuh: persistent
  warps, int64 indices, register-capped build at 6 CTAs per SM above 128^2 pairs); training table by pg120_table behind the forward (PDL);
  the table gradient's reduce inside its launch (cooperative grid barrier; same adds: same bits).
- **20** (2026-11-17, round 3 restart): above 128^2 pairs the encoder forward reads the bf16 table from shared memory (pe_geom_sm100.cuh
  fwd_smt: one CTA of 16 warps per SM, the table by four bulk copies while the first chunk is binned, 32-pair chunks, 16 lanes a pair; the
  same adds in the same order: bitwise the L1 forward); S1 L256 eval 38.8 -> 30.6 us, L384 with LayerNorm 73.6 -> 61.3 (also the LayerNorm
  backward at <= 128^2 pairs on 8 lanes a pair, as PairEmbedCA 20: L128 training equal).

## PairEmbedCA

### version

- **1**: current value (no dated entry recorded).

### all cuda keys

- **(no number)** (2026-11-10): the sm_80 build of the H100 kernels.
- **(no number)** (2026-11-12): its sm_120a build.

### cuda:h100_sm90

- **2** (2026-11-22): the bin limits made once per device, not by a linspace kernel a call (bit-identical outputs; L 256 ln_eps inference
  0.963 -> 1.012 of the Triton backend).
- **3** (2026-11-23, thin-margins): inference by the one-launch decoder forward of pair_embed_geom_sm80.cu built for sm_90a (a table
  kernel + one forward from the module's own inputs; no per-call preparation kernels): S1 L 128 / 256 / 384 with the LayerNorm
  16.6 / 26.6 / 41.7 us -> 11.3 / 19.7 / 32.3 (Triton 17.8 / 26.5 / 41.7); the same outputs as the Triton kernel; training unchanged.

### cuda:a100_sm80

- **3** (2026-11-22, ladder): inference by the one-launch decoder forward of the sm_80 build (a table kernel + pg80_fwd_ca_pk: 8 lanes a
  pair, packed bf16x2 sum and LayerNorm; no per-call preparation kernels): L 128 / 256 / 384 with the LayerNorm 10.9 / 25.7 / 48.4 us
  against the Triton kernel 15.0 / 30.3 / 57.9 (was 20.7 / 37.9 / 61.4); the same outputs as the Triton kernel; training unchanged.

### cuda:5090_sm120

- **2** (2026-11-13): the RTX 5090's own table gradient (pg120_bwd), the fused LayerNorm + table gradient, the one-launch inference
  forward (pg120_fwd_ca_blk).

### cuda:b200_sm100

- **1** (2026-11-16): the sm_100a build of the A100 source (kernels/pair_embed_geom/cuda/sm100).
- **2** (2026-11-17): inference by the B200 decoder-pair forward (pe_ca_sm100.cuh, persistent warps, 8 lanes a pair, packed bf16x2 /
  fp32x2 LayerNorm) at every size: the 16 refused cases served.
- **3** (2026-11-17, round 3): as PairEmbedGeom 2 (cached inference table: one launch; lean training preparation; reduce_parts).
- **4** (2026-11-17, round 3 second part): training forward with codes on the decoder design (int64 indices), the table by pg120_table
  behind it (PDL), LayerNorm backward pe_ln_sm100.cuh, the table gradient's reduce inside its launch (as PairEmbedGeom 3).
- **20** (2026-11-17, round 3 restart): the LayerNorm backward at <= 128^2 pairs with 8 lanes a pair (was 16; its sums in another fixed
  order): S1 L128 training with the LayerNorm 32.6 -> 30.6 us.
