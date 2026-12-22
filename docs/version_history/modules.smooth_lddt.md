# Version history: `foldjet_engine.modules.smooth_lddt`

Moved out of the source comments of `src/foldjet_engine/modules/smooth_lddt.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`.

## SmoothLddtLoss

### version

- **2**: current value (no dated entry recorded).

### all cuda:* / triton:* keys

- **(no number)** (2026-11-10): A100 split tile launches (KS column parts).
- **(no number)** (2026-11-12): the sm_120a cubin.
- **every cuda:* +1, every triton:* 1 -> 2** (2026-11-22): the gradient takes the sign of the EXACT d_pred - d_gt for the pairs next to
  the kink of |.| (the fp32 sign is wrong for ~1 pair in 1e6; fp32-train grad:x_pred at N 5120 / 7168 was off by 1.3e-3 against fp64,
  now ~1e-7).

### cuda:b200_sm100

- **1** (2026-11-16): the B200 takes the split tile launches (KS column parts, the A100's fill) at every length.
- **2** (2026-11-17): slddt_prep4 (four threads a row) for prep grids of at most 4 CTAs per SM (N <= 3072 at B1).
- **3** (2026-11-22): +1 for the exact-sign gradient above.

### optional per-sample weight (2026-12-22)

- cuda (every arch) +1 and triton (every arch) +1: `forward(..., weight=None)` with `weight` [A, B] returns `sum w (1 - lDDT) / max(sum w, 1)`
  (a masked-in sample set; PXDesign masks the noise levels below 4 A). The kernels are unchanged: the per-(augment, batch) sums they return
  are weighted in the wrapper. `weight=None` is the plain mean as before. The pytorch reference takes the same argument.
