# Version history: `foldjet_engine.modules.norm`

Moved out of the source comments of `src/foldjet_engine/modules/norm.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`.

## LayerNorm

### triton (2026-12-29)

- **2** (all cards without a key of their own; per-card triton keys +1): the Triton LayerNorm statistics (`layernorm_linear/triton/stats`, `te_style`, `adaln/triton` inference / training / ln_strided, `layernorm/triton/transpose`) sum x minus the first tile's mean (variance clamped at 0), single-tile rows exact two-pass (colabfold-cuda da15199c; GREEN vs fp64 on large-mean rows that were NaN or wrong; bits change on every row). H100 launch tables re-pretuned.

### version

- **1**: current value (no dated entry recorded).

### all backends

- **(no number)** (2026-11-10): kits; H100 odd-width rows kernels.
- **(no number)** (2026-11-11): A100 staged odd-width forward.

### anthropic

- **2**: current value (no dated entry recorded).

### cuda:h100_sm90

- **3** (2026-11-20): the odd-width row backward (ln_rows.cu) -- CTA tail of the affine partials in one barrier pair a pass for rows of
  17+ values a lane, one col_reduce launch; outputs bit-identical.
- **4** (2026-11-22): fp32 odd-width rows (651 / 831 / 267 ...) from 4096 rows: the backward through a shared-memory cp.async ring
  (ln_stage_bwd_kernel), 2.5-3x faster at 651; dx equal up to fp32 rounding, dw / db unchanged.
- **5** (2026-11-23): the lean direct3 forward (fewest instructions, interleaved reductions, guard-free CTAs; also multi-chunk rows, with
  statistics for training), 1024-thread dw/db reduce up to 192 partial rows; accuracy vs fp64 unchanged.

### cuda:a100_sm80

- **3** (2026-11-14): the forward kernels take the weight / bias dtype at compile time and issue every load of a row and of its
  parameters up front (a predicated convert had made each parameter load wait for the one before); fp32 d 768 and bf16 d 2560 load their
  parameters early (also on the RTX 5090, cuda:5090_sm120 3).
- **4** (2026-11-23): the sm80 row backward -- the bf16 rows of 3-4 chunks a lane (d 384 / 512 / 768) without register spills, rows
  walked last to first (L2 reuse of the forward), a quarter-size kernel for a call of one row group a warp, next-batch load prefetch; dx
  bit-identical, dw / db equal up to fp32 summation order (also cuda:5090_sm120 4).

### cuda:5090_sm120

- **2** (2026-11-13): the staged odd-width forward from 16 rows on, fp32 d 768 rows with early parameters and two row groups a warp.
- **3** (2026-11-14): as cuda:a100_sm80 3; the 5090 takes the scalar kernel below 4096 rows (not the staged one), a row-per-CTA kernel
  for odd widths up to 2048 rows, and one row group a warp for bf16 d 384 / 768 (outputs equal up to fp32 rounding).
- **4** (2026-11-23): as cuda:a100_sm80 4.

### triton:5090_sm120

- **1** (default): stays at 1: the 2026-11-19 5090 table commits only ADD launch-config keys for shapes absent from the requirements rows
  (no token result changes).

### cuda:b200_sm100

- **1** (2026-11-16): routed to the general / pipe / rows kernels' sm_100 builds (kernels/layernorm/cuda/b200.py).
- **2** (2026-11-17): bf16 D 64 / 128 / 256 (eval + train) and D 384 (eval) on the sub-warp row kernels of the B200 port branch
  (kernels/layernorm/cuda/sm100, sm_100a only); bf16 D 64 training no longer refused.
- **3** (2026-11-17): bf16 odd widths (267 / 651) on the skewed-row kernels (sm100/ln_skew_sm100.cuh: aligned 16-byte vectors in
  registers, one row phase a CTA; training from 16 384 rows, inference from 65 536), fp32 d 768 on the sub-warp row kernels (was the
  general kernels with two column-pass launches).
- **4** (2026-11-17): the skewed-row kernels take fp32 rows and the 451 / 831 / 833 token streams (training), load their first tile
  before the affine table copy, 651 forward prefetches its next tile; bf16 d 2560 training on the row kernels as one row a five-warp CTA
  (four rows a thread in the backward).
- **20** (2026-11-17, round 6): fp32 d 64 / 128 / 256 / 384 / 512 training on the row kernels (non-persistent four-warp forward, two rows
  a thread on four-warp backward CTAs; fp32 d 64 training no longer refused), bf16 backward launches re-tuned, bf16 d 384 / 512 inference
  on the lean one-warp forward (fwd_lean).
- **21** (2026-11-18, round 7): the sm100 row / skewed-row kernels launch as programmatic dependents (backward: x before the wait, the
  statistics and dy after it; the column pass a dependent of the backward; forwards under 8 MB): training steps one 2 us timer step
  shorter in many small cells.
- **22** (2026-11-18, round 8): fp32 768 training under 4096 rows runs the fused backward (column CTAs in thread-block clusters sum dw /
  db beside the dx CTAs, DSMEM fold; no column-pass launch): [384 / 640 / 768, 768] 14.1-16.2 -> 12.1-14.1 us.
- **23** (2026-11-23): the lean one-warp forward loads the affine parameters right behind the row loads (not after the reductions: that
  latency sat on every CTA's critical path) and takes bf16 D 64 / 128 / 256 from 65 536 rows at four rows a thread: bf16 D 64 / 128
  inference now level with or ahead of Triton (the CUDA route no longer refuses them).
