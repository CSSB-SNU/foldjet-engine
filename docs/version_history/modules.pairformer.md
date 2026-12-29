# Version history: `foldjet_engine.modules.pairformer`

Moved out of the source comments of `src/foldjet_engine/modules/pairformer.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`. The block itself has no kernel: its versions follow its sub-modules (it runs when every child does).

## PairformerBlock

### version

- **1**: current value (no dated entry recorded).

### all cuda keys

- **(no number)** (2026-11-11): the A100 sub-modules' inference weight forms read by captures.

### anthropic

- **2** (2026-11-13): its sub-modules' anthropic paths (TriAttn folded block + cu129 core prebuilts, Transition folded residual).

### anthropic:a100_sm80

- **3** (2026-11-13): the A100 kit stack (its TriMul / TriAttn sub-modules on the kits' sm_80 native rows).

### cuda (A100) / cuda:a100_sm80

- **3** (2026-11-11): B > 1 without autograd runs batched (the cuda AttentionPairBias takes B > 1: no refusal-driven per-sample path).
- **4** (2026-11-12): its AttentionPairBias's generic sm_80 pair-bias backward faster (the same values).
- **5**: TriAttn rf core.
- **6**: TriMul D64 k3s.
- **6** (2026-11-13, recorded with cuda:h100_sm90 8): its AttentionPairBias inference skips the core's key tiles past each row's last
  attended key and the pair-bias tiles whose keys are all masked (bitwise the same).
- **7**: APB key-tile skip (mask-skip-attn).
- **8**: its TriMul's bounded contraction.
- **9** (2026-11-14): its TriMul's k1tw / transposed-plane fronts.
- **10** (2026-11-19): its TriangleAttention training (forward_train key_mask=None; every train call raised before).

### cuda (H100) / cuda:h100_sm90

- **13** (2026-12-29): its TriangleAttention cores as TriangleAttention 17 (colabfold-cuda #1213 decode, bias prefetch; bitwise the same). Opt-in, default off: `FOLDJET_ENGINE_CF_HACC` (cf HACC arms of the boundary kernels, HACC 1 gated at L >= 384) and `FJE_TRIATTN_CF_EXPF` (cf exponential forms).

- **11** (2026-12-28, d3): inference at d_pair 128: three boundaries run on colabfold-cuda's kernels -- incoming TriMul tail + starting front (`toutGin90K`),
  starting tail + ending front (`goutgGin90K`, fp32 bias), ending tail + pair Transition (`goutTrans3F16K`, hidden products in fp32). Block 1.4-5.5 % faster at
  L 128-1024; no longer bitwise the unfused block (fp64 rms lower). The kernels of the next entries serve LayerNorm eps other than 1e-5.
- **11** (2026-12-28, d1): inference: the TriangleAttention cores of TriangleAttention 16 (d_pair 128; block 7 % faster at L 128, 4-9 % at L 256-768).
- **11** (2026-12-28): inference at d_pair 128: the starting-node tail + ending-node front, and the ending-node tail + pair Transition, each
  in one kernel (`kernels/pair_block`), bitwise the modules' composition. Training and inference follow the new TriangleMultiplication,
  TriangleAttention, Transition and OuterProductMean kernels.
- **2** (2026-11-11): B > 1 without autograd runs batched (the cuda AttentionPairBias takes B > 1: no refusal-driven per-sample path).
- **3** (2026-11-12): its TriMul / TriangleAttention training dropout scale by the H100 Philox kernel, TriMul small-L tiles.
- **4** (2026-11-13): its TriMul / Transition inference cast fp32-master weights once per parameter version.
- **5** (2026-11-13): its TriangleAttention at d_pair 128 x 4 heads projects the gate in the inference tail (fp32), d_pair 256 x 8 heads
  keeps the wide front's CTA groups in step.
- **6** (2026-11-13): its TriangleAttention: d_pair 256 x 8 heads LayerNorm folded into the wide front's pack, d_pair 128 ending-node tail
  reads o transposed (bitwise the same), AF3 d_pair 64 one-kernel front up to L2048.
- **7** (2026-11-13): its TriangleAttention inference skips the dead trailing key tiles of a padded mask (bitwise the same).
- **8** (2026-11-13): its AttentionPairBias inference skips the core's key tiles past each row's last attended key and the pair-bias tiles
  whose keys are all masked (bitwise the same).
- **9** (2026-11-14): its TriangleAttention fp16 core counts the live key tiles from the mask (no glue launches) and, at d_pair 64 x 4
  heads, short-L schedule changes (see TriangleAttention cuda:h100_sm90 7).

### cuda:5090_sm120

- **1** (2026-11-12): the sub-modules' sm_120a builds.
- **2** (2026-11-13): their main-merge changes on sm_120a.
- **3** (2026-11-13): its TriMul sm_120 launch choices.
- **5** (2026-12-16): its TriMul contraction at the odd multiples of 64 (TriangleMultiplication cuda:5090_sm120 6).
- **6** (2026-12-16): its AttentionPairBias at the odd multiples of 64 (AttentionPairBias cuda:5090_sm120 6).
- **7** (2026-12-16): its AttentionPairBias in fp32 at the odd multiples of 64 (AttentionPairBias cuda:5090_sm120 7).

### cuda:b200_sm100

- **1** (2026-11-16): the sub-modules' B200 (sm_100a) routes.
- **2** (2026-11-17): the children changed in the optimization round (TriMul 2, TriAttn 4, Transition 2, LayerNorm 2).

## Pairformer

### anthropic / anthropic:a100_sm80

- **2** / **3** (2026-11-13): the blocks' anthropic paths (see PairformerBlock).

- (2026-12-23, o4mos): `PairformerBlock.pair_track(pair, mask)`: the pair track alone (triangle updates and pair transition) of a block that has a
  single track. The pair track never reads the single track, so a distogram readout (FoldJet Mosaic / BoltzDesign1) skips the single attention and
  single transition of all 64 blocks and gets the same pair bits. No module `version` / `backend_versions` change (nothing computed differently).

- (2026-12-24, r1bd1): `PairformerBlock.stack_pad_length(pair)`: the common padded token extent of a STACK of D64 pair-only blocks (the template stack) when the TriMul's
  padded length and the triangle attention's multiple of 128 agree (240 -> 256, 200 -> 256; 256 / 270 / 128 -> None). A caller (FoldJet `engine.graph.run_stack`) pads the stacked
  pair ONCE (zero pair, False mask) and cuts after the last block: the blocks then take the unpadded route at that length, the same kernels at the same shapes as the per-update padded
  calls, real region bit-identical (forward and the pair's gradient, `tests/gpu/test_pairformer_stack_pad.py`). BoltzDesign1 229 tokens (extent 240, FINE + ROWPAD_D128): the 4 + 4 pad
  clones of [4, 240, 240, 64] per step and their cut / backward copies are gone (79 -> about 40 direct-copy kernels, about 2.2 ms of 123.6 ms kernel time). No `version` / `backend_versions` change.
