# kernels/trimul_inproj/cuda/h100_b200style.py

## K1_DIRECT_256

- (2026-11-13): K1 at L1024 0.99 -> 0.90 ms, L1536 2.14 -> 1.90, L2048 3.75 -> 3.34; planes within 1 bf16 ulp of before.

## no-mask inference (direct K1 on an all-true token mask)

- (2026-10-31): no-mask calls vs Anthropic: D384 L128 1.07 -> 0.84x, D256 L384 1.01 -> 0.97x.

## inference-only widths 448 / 320 (Mol-1)

- (2026-12-14): pair = hidden = 448 / 320, one direction, inference: direct K1 (`K1_DIRECT_INFER`) and the static K3 with a narrower last
  column block (`h100_b200style_static.narrow_last_block`, 448 = 256 + 192, 320 = 192 + 128); existing builds unchanged (prebuild plan:
  only new artifacts on sm90a, no change on sm80 / sm120a / sm100a). K1: n128 blocks with per-slot ring release (`TMN_K1_EARLY_REL`).
  Module vs pytorch (CUDA graph, L256-2048): 448 5.6-9.9x, 320 7.5-12.7x.
- (2026-12-14): training at 448 / 320: forward with saves (direct K1, `k3d384_tmasave.cu` with the narrower last column block), backward
  through the generic port chain (`K1_BWD_INFER` k1wb, aux gate / LN_in / apply in `_unit(ODD_WIDTHS)`, dxn cuBLASLt heuristics at 448).
  Step vs pytorch (CUDA graph): 448 3.9-8.4x, 320 4.7-10.4x (L256-768). Existing builds unchanged (only new keys on sm90a).

## 64-token buckets (len64)

- (2026-12-15): inference takes L % 64 == 0 (was 128; training stays at 128); ``rowpad_serves`` also serves direction 0 and D512 at an L % 128 != 0 that is not a multiple of 64 (any-L row
  form; at L % 128 == 64 the token-flat kernels run unless ``ROWPAD_ODD64``).

- (2026-12-15, len64): the D64 / hidden-128 contraction (pair 64, hidden 128) takes the single-direction table ``LT_UNI`` (planes 128) with the D128 route, not the default pick: its L832 incoming contraction ran 1.7x slower than the measured configuration.

- (2026-12-23, e3tm): unpadded row-padded training with frozen weights: casts / LN fold / packed [w1; wg] once per parameter version, shared token and
  pair masks per (L, Lp), contraction pad strips not zeroed, dead-pad-token row kernels, dxn GEMM over the live key tokens (``FROZEN_FORMS``,
  ``PAD_SKIP``, ``DXN_LIVE``); R = L rounded up to a multiple of 8 (``ROWS8``: the contraction GEMMs of R = 196 ran on cutlass_80 align-2 kernels, 179 us for
  the three, 89 us at R = 200). y bit-identical; dx within the accuracy of the previous route against float64.

## shared pair mask / saved-statistics split (frozen unpadded)

- (2026-12-23, g1ef2): the frozen unpadded route builds its pair-mask plane once per capture and brow count (``shared_form``, env ``FJ_TM_SHARED_KEEP``), and the backward splits the saved LN statistics by one transposed copy (``xs.t().contiguous()``) instead of two strided copies. Outputs bit-identical.
