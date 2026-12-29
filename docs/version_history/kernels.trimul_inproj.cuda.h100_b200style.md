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

## frozen backward glue (2026-12-24, n1ef2)

- (2026-12-24, n1ef2): the frozen skip backward (design: ``unpad`` + ``PAD_SKIP``, no weight gradient) makes its dt GEMM (``wp.T @ dpr.T``) through ``cublasGemmStridedBatchedEx`` without a cuBLAS workspace (``_mm_nows``; the same nvjet 168x128 / 176x128 product, stream-K scheduler variant, no memset node and its 4-5 us launch gap before it) and zeroes s1 / s2 with one memset instead of two fill kernels (``FROZEN_GLUE``, env name ``FJ_TM_FROZEN_GLUE``, default on). y and dx bit-identical (``test_frozen_glue_is_bit_identical``). H100, module (L = 200, fwd + bwd, CUDA graph, alternating, 20 reps): 516.6 -> 513.1 us outgoing, 516.5 -> 512.8 incoming (0.7 %); real ef2inv step (3 designs per process, 4 alternating process pairs, designs 1-2 of each): 110.45 -> 110.05 ms/step (median, min-max 110.39-112.07 vs 109.99-110.37).

## frozen backward row kernels (2026-12-24, x4ef2)

- (2026-12-24, x4ef2): the frozen skip backward (``unpad`` + ``PAD_SKIP``, no weight gradient) runs its gate / LN_out / LN_in rows through ``h100_b200style_unpad_mlp`` (``FJ_TM_MEMBWD``, default on;
  ``0`` = the skip unit): bit-identical y / dx, ef2inv step 122.12 -> 117.86 ms (1.036x). See that module's note.
