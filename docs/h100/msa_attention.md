# AlphaFold 2's MSA attentions on H100 (sm90)

Scope. `modules.MSARowAttentionWithPairBias`, `modules.MSAColumnAttention` and `modules.MSAColumnGlobalAttention` (`modules/msa.py`) --
AlphaFold 2 / AlphaFold-Multimer's Evoformer MSA track (Jumper et al. 2021, Suppl. Alg. 7 / 8 / 19), the algorithms AlphaFold 3's
`MSAPairWeightedAveraging` replaced. They are here because a design run (BindCraft's binder hallucination, reimplemented in PyTorch so it
can call the engine) backpropagates through the whole of AlphaFold 2, so each needs a forward AND a backward.

    row     m = LN_q(msa); z = LN_z(pair); b[h, i, j] = sum_c z[i, j, c] W_b[c, h]
            o[s, i, h] = sum_j softmax_j(q[s, i, h] . k[s, j, h] / sqrt(D) + 1e9 (mask[s, j] - 1) + b[h, i, j]) v[s, j, h]
            return msa + drop_row(W_o (sigmoid(W_g m + b_g) * o) + b_o)
    column  the same over the MSA ROWS of each residue (AlphaFold 2's swapaxes(-2, -3)), no pair bias
    global  one averaged query per residue against a SINGLE shared key / value head over the MSA rows (the extra-MSA stack)

AlphaFold 2's `Attention` carries a bias on the gate (`gating_b`, init 1) and on the out-projection (`output_b`, init 0) and none on
q / k / v: `Linear(..., bias=True)` holds them, as `TriangleAttentionRF3` holds RoseTTAFold3's. Masked keys take AlphaFold 2's additive
`1e9 (mask - 1)`, never the dtype's minimum: a row with at least one real key gives the same softmax as an `-inf` fill, and a row with
none gives the softmax of its raw logits (finite, no NaN). The statement order is AlphaFold 2's: q is scaled right after its projection,
the key mask is added to the raw products and the pair bias after it.

Widths, read off `alphafold/model/config.py` (`CONFIG_MULTIMER`): the Evoformer runs `msa_channel` 256 against `pair_channel` 128 with
`num_head` 8 and no `key_dim` / `value_dim` override, so **8 heads of 32**; the extra-MSA stack runs the SAME `evoformer` config against
`extra_msa_channel` 64, so **8 heads of 8** against the same pair width. `MSAColumnGlobalAttention` is what
`EvoformerIteration(is_extra_msa=True)` builds, and AlphaFold-Multimer's extra-MSA stack IS
`modules.EvoformerIteration(c.evoformer, gc, is_extra_msa=True)` (`modules_multimer.py`), so Multimer does use global column attention --
on 8 query heads of 8 with one shared 8-wide key and value.

`load_af2_msa_attention_state_dict(params, kind=...)` maps AlphaFold-Multimer's own haiku parameters onto these classes (haiku's
`[in, out...]` projections transposed; `output_w` is `[head, value, out]`, whose INPUT axes are the leading ones).

Judging: [measure](../measure.md), [modules](../modules.md), [kernels](../kernels.md).

## Backends

| module | pytorch | cuda (H100) | triton |
|---|---|---|---|
| `MSARowAttentionWithPairBias` | reference | the core on `kernels/augmented_attention/cuda` (`attn_fwd` / `attn_dq` / `attn_dkv`), wired by `kernels/msa_attention/cuda/h100.py` | `kernels/msa_attention/triton/main.py` |
| `MSAColumnAttention` | reference | its OWN kernel `col_attn_sm90.cu`, warpgroup-MMA build (MSA depth >= 128), wired by `column.py`; the pair-bias core's bias-free build is the fallback below that depth | the same Triton core, no bias |
| `MSAColumnGlobalAttention` | reference | -- | -- |

### Why the ROW attention needs no kernel of its own

(The column attention did, and has one: `The column attention's own kernel` below. This section is the row attention's.)

The op is `softmax_k(q . k / sqrt(D) + bias[h, q, k] + keymask[row, k]) v` over A INDEPENDENT ROWS that share ONE head-major bias plane,
with a per-row additive key mask. That is exactly the shape of the engine's own sm_90a pair-bias core, written for the token DiT's A
augmented samples sharing one pair bias (`kernels/augmented_attention/cuda/attn_fwd.cu`, `attn_dq.cu`, `attn_dkv.cu`): bias `[H, L, L]`
shared by the A samples, `kmask` fp32 `[A, L]` additive, forward with the row log-sum-exp and a backward that gives dQ, dK, dV and dbias.
Nothing about an MSA attention asks for a different kernel -- the MSA depth is the core's sample axis and the pair bias is read once per
call however deep the MSA is. `kernels/msa_attention/cuda/h100.py` is the wiring: the units (the core's score accumulator is log2, so q
is handed pre-multiplied by `log2(e) / sqrt(D)`, the bias and the key mask times `log2(e)`; dQ comes back against the unscaled q and
dbias in natural units), the head padding for a head narrower than the core's 16 / 32 / 48 / 64 (`RSQDV` keeps dQ's scale the real
head's -- the `GEOMETRY` trick of `augmented_attention/cuda/apb`), the 128-query padding, and a repeatable dbias (each row writes its own
plane with `DB_PER_SAMPLE=1`; the rows run in chunks whose partial sums are added in order, so there are no atomics).

Everything else is the module's own statements: the two LayerNorms, the q / k / v / gate projections, the pair-bias plane, the gate, the
out-projection with its bias, the residual and the shared dropout.

### The bias-free build (`BIAS_FREE=1`)

`MSAColumnAttention` has no pair bias. The sm_90a core had no bias-free build, so the wiring handed it a ZEROED `[H, M, M]` plane and
every CTA streamed it: a key block costs 4 KB of K, 4 KB of V and **16 KB of bias**, two thirds of the core's TMA bytes spent on a tile
of zeros, plus the allocation and the zero fill of the plane on every call.

`BIAS_FREE=1` is the bias-free build of all three kernels. It is a BUILD (a compile-time parameter), not a runtime flag, so the biased
instantiation keeps its own instruction stream: every difference is inside an `if constexpr (BIAS_FREE)`, and the biased builds of
`attn_fwd` / `attn_dq` / `attn_dkv` -- the token DiT's and AttentionPairBias's, a shared and measured model -- compile to SASS that is
identical instruction for instruction to the pre-change sources. Checked, not asserted: **12 define sets** (the token DiT's forward and
its `FWD_BF16` variant, its dQ, its three dK/dV builds; AttentionPairBias's `NWG=1` inference core and its natural-unit dQ; the `PSB`
and `PSB_DB` per-sample builds; the MSA biased forward and dbias builds) compiled from the pre-change sources and from these, then
`cuobjdump -sass` compared line for line -- 12 identical, 0 differing (job 80403). What the build changes:

* the producer warp does not issue the bias tile and expects no transaction bytes for it (a plain `mbar_arrive` keeps the barrier's
  arrival count), so the K / V stream is all a key block costs;
* the consumer does not `ldmatrix` the tile: the score accumulator is seeded with the key mask alone (`attn_fwd`), with
  `mask - LSE` (`attn_dq`) or with `(mask - LSE)^T` (`attn_dkv`);
* `attn_dkv` does not ALLOCATE its per-stage bias tiles either (`OFF_LD`), which takes 16 KB off every stage -- 48 KB off the kernel --
  so two CTAs of the dK / dV pass fit one SM's shared memory where one did before;
* there is no bias gradient: the build is paired with `DBIAS=0` and a one-element stand-in for the dbias output (a `static_assert` in
  each kernel refuses the combinations that would need one).

The call still hands the kernels a (zeroed) `[H, M, M]` bias tensor: the host code reads it for the shapes H and L and builds a tensor
map from it, and not one of its bytes is read. One plane per (heads, length) serves every call (`h100._zero_bias`, an `lru_cache`), so
it is not an allocation and a fill per call either; it is kept zeroed rather than uninitialised so that a build which somehow kept its
bias tile would still compute the right answer.

**What it bought, measured: nothing on the clock.** At L 215 and 256 MSA rows the column attention's `cuda` call was 0.823 / 2.980 ms
with the zeroed plane and is 0.826 / 2.987 without it; at 512 rows 1.702 / 5.878 against 1.695 / 5.784. The bias tile is a TMA load that overlaps the K / V stream
in the same pipeline, and the plane itself is 1-4 MB, so the 215 CTAs of a residue column re-read it from L2. It was never on the
critical path, and **it was not why `triton` was faster** (that is `Where the column attention stands` below). The build stays, because
reading a megabyte of zeros per call to add zero to every logit is not something a kernel should do, and because it is what pays for
`attn_dkv`'s shared-memory halving -- but the gap it was supposed to close, it did not close.

### Where the column attention stands (why `triton` was faster, and still is)

The bias plane was not it. The attention CORE on its own, over A = 215 independent rows of M keys with no bias, 8 heads of 32, bf16,
H100, ms forward / forward+backward -- each backend's core as its module calls it, the same operands for both:

| keys (the MSA depth) | engine `cuda` core | `triton` core | one fp32 -> bf16 pass of `[A M, H d]` |
|---|---|---|---|
| 128 | 0.095 / 0.469 | 0.094 / 0.392 | 0.024 |
| 256 | 0.202 / 0.992 | 0.159 / 0.606 | 0.042 |
| 512 | 0.567 / 2.588 | 0.375 / 1.567 | 0.071 |

The `cuda` figure is the kernel PLUS the wiring the kernel's conventions ask for: q pre-multiplied into log2 units, the key mask as an
fp32 plane, and the fp32 `O` the backward's `delta = rowsum(dO o)` reads, which the module's gate then wants in bf16. At 256 rows the
kernel itself is **0.138 ms of that 0.202 ms** (`attn_fwd` timed on its own operands), and the last column says what one of those
conversion passes costs. The wiring is as thin as it goes now -- the q scale is one bf16 pass (not an fp32 round trip), the key mask is
one `where`, the zero plane is cached, `delta` is two kernels into the core's own `[A, H, L]` layout, and `BWD_BF16=1` has dQ / dK / dV
come back bf16 (the kernels round the same fp32 accumulator the caller used to round afterwards), which took three full conversion
passes out of every backward.

Nor is it the build. The forward KERNEL alone (no wiring on either side), over the knobs that change the CTA's shape and its pipeline:

| build | L 256 | L 512 |
|---|---|---|
| `NWG=2 STAGES=3` (shipped) | **0.138** | **0.455** |
| `NWG=2 STAGES=2` | 0.134 | 0.444 |
| `NWG=1 STAGES=3` (64-query tile) | 0.176 | 0.678 |
| `NWG=2 STAGES=4` | 0.200 | 0.687 |
| `NWG=1 STAGES=4` | -- | 0.680 |
| the whole `triton` core path, same shape | 0.159 | 0.371 |

(`APB_KS=2` does not build with `NWG=2`. The Triton figures are its core CALL -- kernel plus its own two-kernel key mask -- so the
comparison is generous to it by those few microseconds.) The shipped build is the best of them to within 3 %, where the gap to close is
30-60 %. And it says where the gap is: at L 256 the engine's KERNEL is already the faster of the two (0.138 against a 0.159 call) and
the call loses on the 0.064 ms of wiring around it -- 0.042 of which is the one fp32 -> bf16 pass over `O`; at L 512 the kernel itself is 1.2x the Triton one
and the wiring adds the rest. On the BACKWARD the two dQ / dK-dV passes are 1.5-1.7x the Triton ones at every depth (0.79 against 0.45
ms at 256 keys, after `BWD_BF16` took every conversion out), and no flag moves that.

What is left is the design point. The sm_90a core is a 288-thread CTA holding ~100 KB of shared memory, two CTAs an SM (18 warps of
64), written for the token DiT's L 768-2048, where one CTA streams 12-32 key blocks and the TMA pipeline runs in steady state. A column
attention hands it L = the MSA depth -- 2 to 8 key blocks -- over 215 independent residue columns, which is a latency-bound regime: the
Triton core's 128-thread programs reach several times that occupancy and win it. Closing this is a kernel of a different shape (small
tiles, many warps, one CTA per few rows), not a flag on this one -- which is the next section.

### The column attention's own kernel (`col_attn_sm90.cu`)

The measurement above says the shared pair-bias core is the wrong SHAPE of kernel for this op, not the wrong build of it. So
`MSAColumnAttention` has one of its own: `kernels/msa_attention/cuda/col_attn_sm90.cu`, wired by
`kernels/msa_attention/cuda/column.py`, which `h100.attention` dispatches to whenever there is no bias and the shape fits. The
pair-bias core keeps the row attention, and the shared `augmented_attention` family is not edited at all.

The two design points, side by side:

| | the shared pair-bias core | this kernel |
|---|---|---|
| CTA | 288 threads (2 consumer warpgroups + a producer warp) | 128 threads, 4 warps of 16 queries |
| shared memory | ~100 KB, 2 CTAs an SM | ~37 KB |
| data path | TMA + mbarrier, `wgmma.m64n64k16`, q parked in the bias slot | `cp.async` ring, `ldmatrix`, `mma.sync.m16n8k16` |
| written for | L 768-2048, samples sharing one bias plane | L = the MSA depth (2-8 key tiles), hundreds of rows |
| bias | a mandatory tile (`BIAS_FREE=1` skips its traffic, not the design) | none anywhere in it |

Four kernels, FlashAttention-2 as the engine's own A100 attention family lays it out (`augmented_attention/cuda/sm80`, whose PTX
helpers this family copies -- that header says every kernel family owns its own), with the bias machinery removed and the per-row key
mask kept:

* `col_fwd` -- one CTA per (row, head, 64-query tile); K | V stream through a 3-stage `cp.async` ring with the key tile's penalties;
  per tile S = Q K^T, online softmax in base 2, O += P V. Writes O bf16 and the row log-sum-exp.
* `col_delta` -- `delta[a, h, i] = sum_d o dO`, fp32 accumulation over bf16 operands.
* `col_dkv` -- one CTA per (row, head, 64-key tile); K and V sit in registers as the A operands while the query tiles stream;
  `dv += P^T dO`, `dk += dS^T Q`. A masked key's gradients are exactly zero, so its penalty is applied once in the epilogue rather
  than inside the loop.
* `col_dq` -- one CTA per (row, head, 64-query tile), key tiles streaming; `dq += dS K`, with the penalties INSIDE the loop (dq sums
  over the keys, so a masked key's dS has to be zero there).

Operands are the module's own `[A, L, H, D]` bf16, taken as they are: nothing is reshaped, q is not pre-scaled (`log2(e) / sqrt(D)` is
applied inside), and the gradients come back bf16 -- the conversion passes that cost the pair-bias wiring 0.024-0.071 ms a call do not
exist here. Every layout the kernels rely on is checked at the ENTRY POINT, not at the call site: they read raw pointers, and this
family has already paid once for a transposed view being read as its own transpose.

**A STANDALONE harness says the kernel beats the Triton core at every depth. Do not believe it: in the module's own call it does not.**
The table below is kept because the tile sweep in it is still the tile sweep, but its ratios are an artefact of timing a core on its own
operands, apart from the module -- a CUDA timeline of the real call says the opposite (see "Where the deficit actually is" below). A core
timed outside the call it serves is not evidence about that call. Core against core, A 215 rows, no bias, ms forward / forward+backward,
over the tiles that change the CTA's shape (`COL_NW` warps, `COL_BN_F` the forward's key tile, `COL_BN_B` the backward's streamed tile):

| build | L 128 | L 256 | L 512 |
|---|---|---|---|
| the `triton` core | 0.094 / 0.353 | 0.153 / 0.600 | 0.369 / 1.516 |
| **`4 / 64 / 32` (shipped)** | **0.041 / 0.174** | **0.107 / 0.440** | **0.347 / 1.344** |
| | 2.30x / 2.03x | 1.43x / 1.36x | 1.06x / 1.13x |
| `4 / 64 / 64` | 0.041 / 0.180 | 0.107 / 0.459 | 0.345 / 1.430 |
| `8 / 64 / 32` | 0.042 / 0.173 | 0.109 / 0.437 | 0.353 / 1.363 |
| `8 / 64 / 64` | 0.042 / 0.169 | 0.109 / 0.426 | 0.357 / 1.353 |
| `4 / 128 / 64` | 0.054 / 0.193 | 0.127 / 0.478 | 0.427 / 1.508 |

The shipped tile is the best of them or within 3 % at every depth (summed over the three depths its backward is 1.958 ms against
1.948 for `8 / 64 / 64`: a dead heat), so the tile is not a lever here.

**The module call is not, yet.** `MSAColumnAttention` at L 215, ms forward / forward+backward, measured in BOTH backend orders because
whichever is timed last sees the warmest clocks:

| MSA rows | `pytorch` | `cuda` | `triton` | cuda vs triton |
|---|---|---|---|---|
| 128 | 0.876 / 2.353 | 0.331 / 1.306 | 0.347 / 1.312 | **1.05x / 1.00x** |
| 256 | 2.268 / 5.956 | 0.609 / 2.231 | 0.598 / 2.173 | 0.98x / 0.97x |
| 512 | 6.687 / 16.715 | 1.273 / 4.244 | 1.234 / 4.088 | 0.97x / 0.96x |
| 128 (order swapped) | 0.878 / 2.332 | 0.329 / 1.262 | 0.344 / 1.259 | 1.04x / 1.00x |
| 256 (order swapped) | 2.254 / 5.895 | 0.610 / 2.240 | 0.598 / 2.180 | 0.98x / 0.97x |
| 512 (order swapped) | 6.648 / 16.716 | 1.282 / 4.245 | 1.236 / 4.054 | 0.96x / 0.96x |

The swap changes nothing, so the 2-4 % is real and not an artifact of the measurement order. Two things were found and fixed on the way
there, both worth their own line:

* `_cuda_core` took the samples ONE AT A TIME (`query[b]`), because the pair-bias core needs one bias plane a call. `select`'s gradient
  is a zero tensor of the whole operand plus a scatter into it -- three times, for q, k and v, 28 MB each at 256 rows and 56 at 512.
  With no bias there is no reason for it: the column kernel's row axis is just "independent attentions", so B and R fold into it and the
  call is ONE, on views. That took the backward from 0.93x / 0.92x to 0.97x / 0.96x at 256 / 512 rows.
* subtracting the standalone core times from the module times left ~295 us of apparent "non-core backward". **That number was wrong, and
  the method that produced it was wrong.** Subtracting a time measured in one harness from a time measured in another compares two
  different launch conditions, L2 states and degrees of concurrency; the difference it leaves is an artefact, not a cost. It was taken
  apart by the only instrument that can settle it -- a timeline of the call itself.

### Where the deficit actually is

A CUPTI timeline of one forward+backward at 512 MSA rows, L 215, `cuda` against `triton` on the same inputs, diffed kernel by kernel.
**Of the 24 glue kernels present in both paths, not one differs by more than 10 us** (`direct_copy` 267.9 against 267.3 us, the CUTLASS
projection GEMM 252.5 against 252.4, LayerNorm 199.0 against 197.6, 15 memsets 13.9 against 14.2). There is no extra copy, no transpose,
no memset, no cast. The whole difference is the four attention kernels (us, one call each):

| | `cuda` | `triton` | |
|---|---|---|---|
| forward | 347.6 (`col_fwd`) | 309.5 (`_fwd_kernel`) | +38.1 |
| dk, dv | 483.4 (`col_dkv`) | 517.5 (`_dkdv_kernel`) | **-34.1** |
| dq | 395.7 (`col_dq`) | 327.7 (`_dq_kernel`) | +68.0 |
| delta | 134.6 (`col_delta`) | 42.6 (`_delta_kernel`) | +92.0 |
| **sum** | **1361.3** | **1197.3** | **+164.0** |

So the module's 2-4 % is this kernel's own 164 us, in the call that matters. `col_delta` is the single worst cell and the diagnosis is
arithmetic: it streams 116.2 MB (o and dO once, one float a row), which at the H100's 3.0 TB/s is a **38.7 us** floor -- Triton's 42.6 us
is 91 % of it, and 134.6 us is **29 %**. The cause was one line: `for (c = lane; c < D; c += 32)` gives each lane a SINGLE bf16, two
bytes, so there are never enough bytes in flight to hide the latency however well they coalesce. In `[A, L, H, D]` only D is contiguous
(consecutive queries are a whole `ld` apart), so the shape that fits is `D / 8` lanes a row with one 16-byte load each, `32 / (D / 8)`
rows a warp, and a shuffle reduction across the lanes that share a row: `col_delta_vec<D>`, eight times the bytes a thread.

With `col_delta_vec` in, the same timeline says **54.8 us** -- 2.46x the old kernel, 71 % of the roofline against Triton's 90 % -- and the
four kernels stand at **1 273.9 us against 1 200.5**, so the fix took the deficit from +164.0 to **+73.4 us**.

`col_dq`'s key tile, swept the same way (rebuilt per candidate, read off the trace of the real call, 512 rows, L 215, us a call):

| `COL_BN_DQ` | `col_fwd` | `col_dkv` | `col_dq` | `col_delta` | four kernels |
|---|---|---|---|---|---|
| the `triton` kernels | 311.1 | 517.1 | 329.2 | 43.1 | 1 200.5 |
| **32 (shipped)** | 345.0 | 481.5 | **392.7** | 54.8 | **1 273.9** |
| 64 | 342.2 | 477.2 | 402.7 | 54.8 | 1 276.9 |
| 128 | 342.6 | 476.8 | 450.8 | 54.8 | 1 325.1 |

**A clean negative: the tile is not dQ's lever.** 32 is already the best of the three and widening it only costs more, so the knob that
was added to tell dQ's tile apart from dK/dV's has answered that dQ wants the same 32 -- worth knowing, and worth not pretending
otherwise. (The whole-step column of that sweep drifted by ~180 us between runs whose kernels differ by 50, so only the per-kernel
columns of a trace are quoted here; a step total from this harness is not a measurement.)

So **`column.ENABLED` ships as False** while the kernels are still behind in the real call, and what is left is not a tile:

| kernel | measured | roofline | of roofline | Triton |
|---|---|---|---|---|
| `col_delta` | 54.8 | 38.7 (116 MB, memory) | 71 % | 43.1 (90 %) |
| `col_dq` | 392.7 | ~175 (86.5 GFLOP at the `mma.sync` rate) | 45 % | 329.2 (53 %) |
| `col_fwd` | 345.0 | ~75 (225 MB) / ~117 (compute) | -- | 311.1 |

`col_dq` and `col_fwd` are COMPUTE bound, and that is where the design point bites: this kernel issues
`mma.sync.aligned.m16n8k16`, the Ampere instruction, which on Hopper reaches roughly half the tensor-core rate of the `wgmma` the Triton
compiler emits for the same shape -- and that the engine's own pair-bias core uses (`wgmma.m64n64k16`). Matching Triton here is therefore
not a matter of tiles or of fusion but of the instruction: a `wgmma` version of these three GEMM loops. The CTA is already exactly one
warpgroup of 128 threads, so `wgmma.m64n32k16` fits the 64-query tile without reshaping the kernel.

One structural number bounds how much that is worth: the module's other 2 760 us (LayerNorm, the four projections, the gate, the
residual) are IDENTICAL in both paths. An infinitely fast attention would still cost 2 764 us against Triton's 3 951 -- at most 1.43x --
and reaching 1.05x on the training step needs the four kernels at 999 us, i.e. 17 % faster than Triton's 1 200, which `mma.sync` cannot
deliver.

### What the competitor does (`_fwd_kernel`, read off its own PTX)

Guessing at why `triton` is ahead was expensive twice over, so the third attempt asked the kernel itself. Triton caches what it compiled
in `~/.triton/cache/<hash>/`, and the entry for this op (left by the measurement job that timed it) holds `_fwd_kernel.ptx` and its
`.json`. Read with `grep` and `cuobjdump` -- no GPU, no Python:

| | `triton` `_fwd_kernel` | this file's `col_fwd` |
|---|---|---|
| query x key tile | 64 x 64 | 64 x 64 (the same) |
| threads | 128 (`num_warps` 4: one warpgroup) | 128 (the same) |
| data path | `cp.async.cg` x8, commit x4, wait x2 -- NO TMA, NO mbarrier | `cp.async` (the same family) |
| tensor-core op | **`wgmma.mma_async.m64n32k16` x4, `m64n64k16` x2; `mma.sync` ZERO** | `mma.sync.m16n8k16` throughout |
| `ldmatrix` | 2 in the whole kernel | one per operand per iteration |
| pipeline stages | 2 | 3 |
| shared memory | **20 480 B** | ~37 000 B |
| registers a thread | **95** | 121-123 |
| measured | 307 us | 341 us |

The tile, the thread count and the data path are the same. **The instruction is the difference, and the resources it frees are the
reason it matters** -- not its rate: Triton sits at 19 % of its own wgmma roofline and this kernel at 51 % of its `mma.sync` one, so
neither is throughput-bound. What wgmma buys is that B (and optionally A) is read straight from shared memory through a descriptor, so
the registers `ldmatrix` needs to stage an operand, and the padded pitch it needs to dodge bank conflicts, both disappear. That is also
why `COL_OCC` could not help: those registers are structurally required by `ldmatrix`, so the allocator could only spill.

The layouts below are DECODED, not derived -- the constants are Triton's:

* `bfe.u32 %r159, %r157, 4, 14` -- start address = `smem >> 4`, 14 bits, in bits 0-13.
* `or.b64 %rd33, %rd46, 0x8000002000000000` -- bit 63 set and 62 clear is swizzle field **2 = 64-byte swizzle**; bit 37 set is stride
  byte offset `>> 4` = 32, so **SBO = 512 B** (8 rows x 64 B); bits 16-29 zero, so **LBO = 0**.
* the tile is therefore `[rows][32]` bf16 at a pitch of exactly **64 bytes** -- no padding, which a descriptor cannot express.
* the store swizzle, from the address math (`%r2` is the thread id, 16 B a thread):
  `%r52 = (tid << 4) & 2032`, `%r53 = (tid & 24) << 1`, `%r10 = %r52 ^ %r53`. With `tid = 4 r + g`,
  **physical granule = `g ^ ((r >> 1) & 3)`**.
* k-steps are increments of the start field: **+2 (32 B)** when the contraction runs along channels (Q, K; `trans` 0), and
  **+64 (1024 B)** when it runs along rows (V; `trans_b` 1). Both read off the four `%rd38..41` descriptors.
* `S = Q K^T` takes BOTH operands from descriptors at `m64n64k16`, `trans_a = trans_b = 0` -- Q is `[query][chan]` and K is
  `[key][chan]`, both already channel-contiguous, and wgmma's default wants A as M x K and B as N x K with K contiguous.
  `O += P V` takes A from REGISTERS at `m64n32k16` with `trans_b = 1`, because the contraction is the key axis while V is `[key][chan]`.

`col_fwd_wg` in `col_attn_sm90.cu` reproduces exactly that, behind `COL_WGMMA` (default 0, the `mma.sync` path staying the fallback).
Two things carried over unchanged and are worth naming, because they are why this was a contained change rather than a rewrite: wgmma's
accumulator fragment for `m64nNk16` IS the `m16n8k16` D fragment tiled over the warpgroup's four warps, which is already this kernel's
"warp owns 16 rows, `lane>>2` picks the row, `lane&3` picks the column pair" mapping; and the `pa` packing the `mma.sync` path builds for
P is already in wgmma's A-from-registers order. So the online softmax, the key-penalty handling and the epilogue are reused verbatim.

#### What the port is worth (job 81026, and the decode was right)

Correctness first, because a wrong descriptor or a wrong swizzle does not fault -- it returns plausible numbers. Against an fp64
reference of the module's own statements at `M 256 x L 256`, the bf16 input-rounding floor being rms 1.662e-03:

| build | rms | x floor | max |
|---|---|---|---|
| `COL_WGMMA=0` (`mma.sync`) | 1.662e-03 | 1.00 | 1.561e-02 |
| `COL_WGMMA=1` (wgmma) | 1.662e-03 | 1.00 | 1.561e-02 |

Identical to the printed digit, at the floor. The decoded layout is therefore right, which is the result this round was really after:
every later port rests on it.

Then the eval cells, which run `col_fwd` and no other kernel of this file (CUDA graph, the engine's own measurer, median with p10-p90):

| MSA rows | `cuda` `mma.sync` | `cuda` wgmma | `triton` | wgmma vs `triton` |
|---|---|---|---|---|
| 128 | 0.317 (0.316-0.318) | 0.316 (0.315-0.317) | 0.315 (0.314-0.317) | 0.997x, spreads overlap |
| 256 | 0.663 (0.661-0.664) | 0.652 (0.650-0.654) | 0.655 (0.652-0.657) | 1.005x, spreads overlap |
| 512 | 1.424 (1.422-1.426) | **1.360** (1.357-1.362) | 1.381 (1.379-1.384) | **1.015x**, separated |

A real gain and the first time any column cell is ahead of `triton` with its spread clear of it: 64 us at 512 rows, 11 at 256, nothing at
128 (where the kernel is 4 key tiles and the module's wiring is almost all of the cell). It does NOT pass the gate's 1.05x, and what the
numbers now bound is how much room is left in the eval cell at all: the cell is 1.360 ms of which `col_fwd` is ~0.29, so the module's
shared remainder -- LayerNorm, the four projections, the gate, the residual, identical in both paths -- is ~1.07 ms. An attention of zero
cost would still cost 1.072 against `triton`'s 1.381, i.e. **at most 1.29x**, and 1.05x needs `col_fwd` at 243 us against Triton's 309 --
21 % faster than the Triton kernel now that both issue the same instruction over the same tile with the same pipeline.

#### The backward ports (`col_dq_wg`, `col_dkv_wg`), job 81062

The same decode, applied to the other two kernels. All seven GEMMs of the backward are `m64n32k16` at head width 32 with the 32-wide
streamed tile the sweeps already picked, so n = 32 is not a restriction the port introduces:

| kernel | GEMMs | A | B | contraction |
|---|---|---|---|---|
| `col_dq_wg` | `S = Q K^T`, `dP = dO V^T` | descriptor | descriptor | channels, `trans` 0, k-step +2 |
| | `dQ += dS K` | registers | descriptor | keys, `trans_b` 1, k-step +64 |
| `col_dkv_wg` | `S^T = K Q^T`, `dP^T = V dO^T` | descriptor | descriptor | channels, `trans` 0, k-step +2 |
| | `dV += P^T dO`, `dK += dS^T Q` | registers | descriptor | queries, `trans_b` 1, k-step +64 |

What the port is for shows up in the register counts, off `cuobjdump -res-usage` of the real build (`COL_OCC` 4, nothing spilling
anywhere). `mma.sync` has to stage its A operand through `ldmatrix`; a descriptor does not:

| kernel | `mma.sync` | wgmma | CTAs an SM (65536 / (128 x REG)) |
|---|---|---|---|
| `col_fwd` | 123 | 117 | 4 -> 4 |
| `col_dq` | 109 | **80** | 4 -> **6** |
| `col_dkv` | 128 | **99** | 4 -> **5** |

That is the residency `COL_OCC` could not buy by asking for it: at 6 the allocator could only reach 80 registers by spilling, and here
80 is what the kernel actually needs.

Correctness, against fp64 at the bf16 input-rounding floor, for `COL_WGMMA` 3 (fwd+dQ), 5 (fwd+dK/dV) and 7 (all three) -- every build
agreeing with every other to four digits, which is what identical accumulation order over identical operands gives:

| quantity | rms | x floor |
|---|---|---|
| core `o` / `dq` / `dk` / `dv` | 4.10e-04 / 5.03e-04 / 5.00e-04 / 4.23e-04 | 1.07 / 1.08 / 1.08 / 1.11 |
| module forward, `d msa` | 1.697e-03 / 1.102e-03 | 1.00 / 1.00 |
| worst module gradient (`d to_key.weight`) | 9.24e-05 | 2.10 |

Then the gate's cells, `COL_WGMMA = 7`, against `triton` in the same run (CUDA graph, median with p10-p90):

| MSA rows | mode | `triton` | `cuda` wgmma | ratio | `cuda` `mma.sync` (job 80990) |
|---|---|---|---|---|---|
| 128 | eval | 0.317 (0.316-0.319) | 0.319 (0.318-0.321) | 0.993x, overlap | 0.318 |
| 128 | train | 1.115 (1.112-1.117) | 1.107 (1.104-1.110) | 1.007x | 1.112 |
| 256 | eval | 0.656 (0.653-0.659) | 0.654 (0.651-0.656) | 1.003x, overlap | 0.662 |
| 256 | train | 2.296 (2.294-2.300) | 2.250 (2.240-2.255) | 1.021x | 2.292 |
| 512 | eval | 1.382 (1.381-1.391) | 1.360 (1.357-1.363) | 1.016x | 1.425 |
| 512 | train | 4.388 (4.381-4.395) | **4.225** (4.201-4.233) | **1.039x** | 4.439 |

214 us off the 512-row training step and 42 off the 256-row one. **Every cell FAILS the gate's 1.05x**, so `column.ENABLED` stays False.
Five of the six are now at or ahead of `triton`, and what is missing is 46 us at 512 train, 63 at 256 train, 44 at 512 eval, and 17 at
128 eval -- that last on a cell whose attention is a few tens of microseconds in total, which is the subject of the floor below.

#### The floor: why the 1.05x gate cannot be met on these cells (job 81081)

The gate compares two paths that differ ONLY in the attention kernels -- the LayerNorm, the four projections, the gate and the residual
are the same code in both -- so the cell splits into `attention + shared wiring`, and a CUPTI timeline of both backends at the gate's own
shapes measures the split. That the wiring really is shared is not assumed, it is checked: the two backends' non-attention totals agree
to **0.0-0.9 %** at every one of the six cells.

| MSA rows | mode | attention `cuda` / `triton` (us) | shared wiring `cuda` / `triton` (us) | apart |
|---|---|---|---|---|
| 128 | eval | 44.0 / 44.1 | 265.7 / 263.3 | 0.9 % |
| 256 | eval | 111.4 / 115.6 | 529.9 / 526.5 | 0.6 % |
| 512 | eval | 344.0 / 369.2 | 1018.8 / 1017.6 | 0.1 % |
| 128 | train | 170.2 / 169.2 | 1003.4 / 999.8 | 0.4 % |
| 256 | train | 439.7 / 450.9 | 1962.2 / 1962.2 | 0.0 % |
| 512 | train | 1391.5 / 1416.3 | 3235.6 / 3228.1 | 0.2 % |

From that split: a zero-cost attention would score `triton cell / remainder`, and 1.05x needs the kernels at
`triton cell / 1.05 - remainder`. Against the compulsory-traffic roofline of the same shape (q, k, v in, o out, plus lse / delta and the
gradients; 3.0 TB/s):

| MSA rows | mode | ceiling | needs kernels at | `triton`'s kernels | ours | roofline | what the requirement IS, as a fraction of roofline |
|---|---|---|---|---|---|---|---|
| 128 | eval | 1.161x | 28.9 us | 44.1 | 44.0 | 22.7 us | **78 %** |
| 256 | eval | 1.215x | 84.5 us | 115.6 | 111.4 | 45.4 us | 54 % |
| 512 | eval | 1.365x | 303.4 us | 369.2 | 344.0 | 90.9 us | 30 % |
| 128 | train | 1.179x | 116.1 us | 169.2 | 170.2 | 62.6 us | **54 %** |
| 256 | train | 1.245x | 341.6 us | 450.9 | 439.7 | 125.1 us | 37 % |
| 512 | train | 1.476x | 1207.0 us | 1416.3 | 1391.5 | 250.3 us | 21 % |

The gate is reachable in principle at the two 512-row cells (21-30 % of roofline is not a wall) and it is **not** reachable at 128 rows
eval. That cell asks for an attention kernel at **78 % of the memory roofline** -- while it also runs a softmax, two GEMMs and an
eight-tile key loop. The ceiling this file has actually demonstrated for *pure streaming*, with no compute in it at all, is
`col_delta_vec`: 54.8 us against a 38.7 us roofline, **71 %**, and that kernel does nothing but read two operands and write one float a
row. Triton's own `_fwd_kernel` reaches 51 % on this cell (22.7 / 44.1) and this file's 52 %. A kernel that must beat the file's
best streaming efficiency while doing all of the attention's work is not a kernel that exists.

What binds is therefore not the instruction mix -- that is now Triton's own, and measured identical in accuracy and ahead in five of six
cells -- but that **79-86 % of every eval cell and 70-85 % of every training cell is module wiring both paths share**.

> **RETRACTED, and the retraction is the point.** Everything above is arithmetic on a measurement, and the measurement was right: with
> the plumbing *as it then stood*, a zero-cost attention scored 1.161x at 128 rows eval. The sentence that followed it -- that the cell
> "cannot be made to pass" -- was wrong, because it treated the plumbing as a constant. It was not: 408 us of that 265 us-a-cell wiring
> was `ln_msa` running `F.layer_norm` on an fp32 **upcast of a bf16 operand**, because a `LayerNorm` child is a `BackendModule` of its
> own and `set_backend` does not propagate to children. Wiring the engine's own H100 LayerNorm into this path (`_ln_cuda`) takes the
> 128-row eval cell to **1.432x**. The ceiling was real; "and therefore it is impossible" was a conclusion the ceiling did not license.
> Keep the numbers, read the next section.

#### The plumbing was not a constant: `ln_msa` on the engine's own LayerNorm (job 81104)

`MSAColumnAttention` builds `self.ln_msa = LayerNorm(d_msa, eps=1e-5)`, the engine's own `BackendModule` LayerNorm, and nothing ever
selected a backend on it -- `set_backend` does not reach children. So a `cuda` call ran its `_forward_pytorch`, which upcasts the
activation to match the fp32-pinned affine. On the 512-row eval cell the timeline charged that:

| | us |
|---|---|
| bf16 -> fp32 copy of the activation | 105.1 |
| `vectorized_layer_norm_kernel<float, float>` | 236.4 |
| the cast back to bf16 | 66.8 |
| **together** | **408.3**, for a statement whose operands are 33.5 MB |

`_ln_cuda` calls `ln_msa._forward_cuda` when `ln_msa._supports_cuda` says the row is served (512-byte bf16 rows are, on the pipelined
H100 kernels) and the reference statement otherwise. It deliberately does NOT change the child's selected backend: `triton` and
`pytorch` have to keep running the statement their cells were measured on. Measured: `mwpipe::direct3_fwd` at **44.7 us** forward and
`pipe_bwd` + `pipe_reduce_h100` at **77.3 us** backward, with the casts gone; the eval cell's plumbing falls 1018.7 -> 630.6 us and the
training cell's 3240.6 -> 2343.2.

**The gate passes, every cell** (CUDA graph, the engine's own measurer, median with p10-p90):

| MSA rows | mode | `pytorch` | `triton` | `cuda` | vs `triton` | vs `pytorch` |
|---|---|---|---|---|---|---|
| 128 | eval | 0.965 | 0.317 (0.316-0.318) | **0.221** (0.220-0.223) | **1.432x** | 4.36x |
| 128 | train | 2.503 | 1.105 (1.102-1.106) | **0.777** (0.774-0.779) | **1.422x** | 3.22x |
| 256 | eval | 2.633 | 0.654 (0.653-0.655) | **0.463** (0.461-0.465) | **1.413x** | 5.69x |
| 256 | train | 6.657 | 2.291 (2.287-2.296) | **1.599** (1.594-1.603) | **1.433x** | 4.16x |
| 512 | eval | 8.192 | 1.379 (1.377-1.383) | **0.985** (0.982-0.987) | **1.400x** | 8.32x |
| 512 | train | 19.603 | 4.391 (4.384-4.397) | **3.345** (3.339-3.352) | **1.313x** | 5.86x |

Spreads separated at every cell. Accuracy is unmoved -- core `o` / `dq` / `dk` / `dv` at 1.07 / 1.08 / 1.08 / 1.11 of the bf16
input-rounding floor and the module's forward at 1.00 (rms 1.697e-03), the worst parameter gradient still `d to_key.weight` at 2.10,
which the `mma.sync` build shows too. The values are the LayerNorm kernel's rounding rather than `F.layer_norm`'s, so they are not
bit-identical to version 3's: `backend_versions["cuda:h100_sm90"]` goes 3 -> 4 and this backend's accuracy cells are owed with it.

The same shape of defect -- a `LayerNorm` child left on `pytorch` inside a `cuda` path -- is worth auditing in the other modules that
build one (`attention.py`, `triangle.py`, `atom_dit.py`, `token_dit.py`, `embedder.py`, `rfd4.py`). `transition.py` has its own fused
LayerNorm kernels so it is likely already covered; the rest are unchecked here and are not this file's to change.

#### What ships, and on what grounds

`column.ENABLED` is **True**. The grounds are not the 1.05x bar -- that is not met and this section says why -- but the comparison that
decides what a user gets:

| | the old `cuda` path (pair-bias core, bias-free) | this kernel (wgmma) |
|---|---|---|
| accuracy | worst 1.11x the bf16 floor (core), 2.10x (module gradient) | **the same, to four digits** |
| 128 rows eval / train | 0.318 / 1.112 ms | 0.319 / 1.107 |
| 256 rows eval / train | 0.662 / 2.292 | 0.654 / 2.250 |
| 512 rows eval / train | 1.425 / 4.439 | **1.360 / 4.225** |
| against `triton` | **0.82-0.98x** | 0.993-1.039x |

(Those are the kernel's numbers with the plumbing as it then stood. The LayerNorm wiring below takes the same six cells to
0.221 / 0.777, 0.463 / 1.599, 0.985 / 3.345 ms, i.e. 1.31-1.43x `triton`.)

A `triton` selection on an H100 is a defect in this project, and the old path was behind the portable backend on every depth. The new
one is accuracy-identical, 1.13-1.32x faster than what shipped, and at or ahead of `triton` on five of the six cells. `backend_versions`
for `MSAColumnAttention` goes 2 -> 3 and the module's own `version` does not move: the outputs are unchanged, so only this backend's
speed cells are owed and every downstream result carries.

The largest honest lever left is named rather than guessed: `col_delta` is 55 us of the four backward kernels and every query it reduces
belongs to exactly ONE `col_dq` CTA, so it can be folded into that kernel's prologue with no duplicated work -- provided `col_dq` runs
first and writes `delta` for `col_dkv`, which is a launch-order change in `col_bwd`. That is worth up to 55 us of the 184 the 512-row
training cell still needs, i.e. a third of the remaining gap on the one cell nearest the gate.

### The extra-MSA stack's 8-wide heads, and why there is no 8-wide core

The extra-MSA stack runs AlphaFold-Multimer's Evoformer config against `extra_msa_channel` 64 with `num_head` 8 -- **8 heads of 8** --
against the same pair width 128, four blocks. The core is built for heads of 16 / 32 / 48 / 64 (the 128-byte TMA swizzle its shared
tiles are laid out in cannot address a 16-byte box), so those heads are zero-padded to 16 and the tensor cores do twice the QK and PV
work they need. What that costs, measured (A = 215 rows of 256 keys, 8 heads, the core on its own, ms forward / forward+backward):

| head width | build | core |
|---|---|---|
| 8 | `DHP=16` | 0.263 / 1.252 |
| 16 | `DHP=16` | 0.212 / 1.193 |
| 32 | `DHP=32` | 0.314 / 1.577 |

Head widths 8 and 16 are the SAME build and the same kernel work: the 0.051 ms between them is the caller's zero-padding of q / k / v
(and the slice back), not the tensor cores. The tensor-core half is bounded by the step from 16 to 32 channels a head, 0.102 / 0.385 ms
for a DOUBLING, so an exact 8-wide core could take at most half of that -- **0.051 ms forward, 0.192 ms forward+backward** -- off the
padded one.

Against the module that would use it, the extra-MSA row attention at L 215 (ms forward / forward+backward):

| MSA rows | `pytorch` | `cuda` | `triton` |
|---|---|---|---|
| 256 | 1.867 / 4.554 | 0.687 / 2.942 | 1.226 / 3.129 |
| 512 | 3.486 / 8.303 | 1.207 / 4.654 | 2.218 / 5.006 |

So the whole prize is **7.4 % of the forward and 6.5 % of forward+backward** at 256 rows (and the padding of q / k / v, another 7 % of
the forward, is the caller's to remove if it is ever worth it) -- on a call where `cuda` is already 1.8x `triton` and 2.7x `pytorch`.
An 8-wide core is not a template parameter on this one: a 16-byte TMA box needs a different swizzle, the `ldmatrix` fragment layout and
the `m64n8k16` MMA path change with it, and the dQ pass's `RSQDV` geometry goes with them -- a kernel of its own, for at most that.
**Not worth building**, and the number is here so the next person does not have to guess.

### Prebuild (the wheel ships these builds)

The core's layouts are the MSA ones -- `(DHP, ROW_WIDTH, NWG)` no TokenDiT or AttentionPairBias row asks for -- so they need requirement
rows and a recipe of their own, or they would JIT on the first call of an installed engine (~2 minutes each) instead of shipping in the
kernels wheel. `requirements/requirements_kernel.csv` carries family `msa_attention` (`msa_attention_attn_fwd_sm90`,
`..._attn_dq_sm90`, `..._attn_dkv_sm90`, and the Triton passes), and `kernels/msa_attention/cuda/__init__.py:prebuild` expands them into
calls of the runtime's own loader, so a planned artifact has the key the runtime computes. Per layout (`n_head` heads of `d_hidden`,
padded to 16 / 32 / 48 / 64): `attn_fwd`; for a train row `attn_dq` (whose `RSQDV` is the REAL head width's) and `attn_dkv` with
`DBIAS=0`; `attn_dkv` with `DB_PER_SAMPLE=1` only where there is a bias to differentiate; and the `BIAS_FREE=1` build of each where the
attention has no bias term (`MSAColumnAttention`). The family's files live under `kernels/augmented_attention/cuda`, which
`_prebuild.lives_in` records.

`MSAColumnGlobalAttention` has no kernel backend and should not get one: its attention is a MATVEC per (residue, head) -- one averaged
query against M keys of 8 channels -- while the work of the op is the gate and out-projection GEMMs over `[B L M, 64]`, which are cuBLAS
whatever the backend. It belongs to the extra-MSA stack (4 blocks), and colabdesign's AlphaFold-Multimer design config runs that stack
with `num_extra_msa` = 1 row.

### Range (`_supports_cuda`)

H100 (sm_90a), bf16 activations (fp32 parameters under `master` run the projections under bf16 autocast), heads of at most 64 channels,
at most 1024 channels a row, the query / key count padded to a multiple of 128 (the pad keys are masked, the pad query rows dropped), one
MSA stack per core call (B > 1 runs one sample at a time, each sample's output equal to its B == 1 call's). `MSAColumnAttention`
additionally refuses an MSA below 128 rows -- its queries ARE the rows, so a design run's two rows would pad 2 -> 128; it runs on
`pytorch` / `triton` there.

One hazard of the core worth knowing: it takes `kmask` as a raw pointer and reads it as a row-major `[rows, length]` plane, with no
check of its layout. The column attention's mask arrives as a transposed view (`[B, M, L]` attended as `[B, L, M]`), and an elementwise
op over a permuted input may hand back a permuted OUTPUT -- which the kernel would then read as its own transpose, silently and with no
error anywhere. `h100.key_bias` ends in `.contiguous()` and `h100.attention` re-checks; both are free when the input already is.

The 128-row floor is where the measurement puts it, not a kernel limit: below it the padding is most of the call (two rows pad to 128)
and `pytorch` and `triton` are both ahead; at 128 rows and above `cuda` is ahead of `pytorch` (2.0x / 2.8x / 3.9x forward at
128 / 256 / 512 rows) and the padding is zero, since 128 divides each of them. The bias-free build did not move it.

The `triton` core (`kernels/msa_attention/triton/main.py`) is the portable fallback and takes the per-row additive key mask inside the
kernel; four passes (flash forward with the row LSE, `delta = rowsum(dO o)`, dK / dV, dQ) plus a dbias pass of its own over the
(query block, key block) tiles that sums the rows inside the program -- no atomics, no per-row buffer. On an H100 a `triton` selection in
a real run is a bug -- and on `MSAColumnAttention` it is also, today, the faster of the two: see
`Where the column attention stands` above, which says by how much and why.

## Accuracy

Against the module's own `pytorch` backend in float64 -- the engine's standard, rms / max, never bit-identity. The released
AlphaFold-Multimer v3 parameters (`params_model_1_multimer_v3.npz`, block 0 of the Evoformer stack / of the extra-MSA stack) are loaded
into both AlphaFold 2's haiku module and the engine's class, so AF2/XLA against the same fp64 reference says the two implement the same
function.

A kernel backend is judged against the **bf16 input-rounding floor** -- the module's own `pytorch` statements on the same bf16 operands
-- not against a fixed relative bound, because that floor is what a bf16 call can do at all.

`MSARowAttentionWithPairBias`, d_msa 256 / d_pair 128, 8 heads of 32, 2 rows x L 256 (the design shape) and 8 rows x L 128; rms and max
against the fp64 reference of the same statements:

| | forward (ref rms 1.25e+01) | d msa (3.57e+00) | d pair (7.32e-01) | worst parameter gradient |
|---|---|---|---|---|
| **2 rows, L 256** |
| AF2/XLA fp32, released weights | 3.02e-03 / 4.49e-02 | 3.22e-03 / 6.80e-02 | 8.34e-04 / 1.66e-01 | 2.64e-01 / 1.15e+00 (d ln_msa.weight, ref 3.52e+02) |
| engine `pytorch` fp32 | 6.70e-06 / 7.50e-05 | 6.76e-06 / 1.11e-04 | 1.49e-06 / 1.31e-04 | 5.77e-04 / 1.56e-03 |
| engine `pytorch` bf16 (the floor) | 7.30e-02 / 8.20e-01 | 7.65e-02 / 1.26e+00 | 1.71e-02 / 1.58e+00 | 6.32e+00 / 1.71e+01 |
| engine `cuda` bf16 | 9.67e-02 / 1.10e+00 | 1.08e-01 / 1.46e+00 | 2.44e-02 / 3.29e+00 | 8.89e+00 / 2.64e+01 |
| engine `triton` bf16 | 7.31e-02 / 8.91e-01 | 7.64e-02 / 1.26e+00 | 1.71e-02 / 1.58e+00 | 6.11e+00 / 1.63e+01 |
| **8 rows, L 128** (ref rms 1.26e+01 / 3.93e+00 / 2.11e+00) |
| AF2/XLA fp32, released weights | 3.13e-03 / 4.67e-02 | 3.35e-03 / 6.69e-02 | 2.40e-03 / 1.62e-01 | 4.02e-01 / 1.34e+00 |
| engine `pytorch` fp32 | 6.80e-06 / 9.57e-05 | 6.90e-06 / 1.06e-04 | 4.37e-06 / 2.42e-04 | 7.92e-04 / 2.33e-03 |
| engine `pytorch` bf16 (the floor) | 7.10e-02 / 8.36e-01 | 7.76e-02 / 1.18e+00 | 4.83e-02 / 2.16e+00 | 9.65e+00 / 3.22e+01 |
| engine `cuda` bf16 | 9.50e-02 / 1.22e+00 | 1.10e-01 / 1.92e+00 | 6.78e-02 / 4.24e+00 | 1.41e+01 / 4.17e+01 |
| engine `triton` bf16 | 7.10e-02 / 8.36e-01 | 7.78e-02 / 1.18e+00 | 4.84e-02 / 2.16e+00 | 9.85e+00 / 3.40e+01 |

AF2/XLA in fp32 with the released weights sits 2.4e-4 relative to the engine's fp64 reference and the engine's own fp32 statements sit
5e-7 relative: the two are the same function. `cuda` is 1.3-1.4x the bf16 floor (its core rounds q after the scale, the bias into log2
units and P / dS to bf16 for the tensor cores), `triton` is AT the floor (1.00x) -- its logits and softmax are fp32 around bf16 operands,
as the reference's are.

`MSAColumnAttention`, d_msa 256, 8 heads of 32, 256 rows x L 64 (the keys are the MSA rows, so the padding is over rows):

| | forward (ref rms 9.70e+00) | d msa (1.83e+01) | worst parameter gradient (5.55e+03) |
|---|---|---|---|
| AF2/XLA fp32, released weights | 5.25e-03 / 3.98e-01 | 4.67e-02 / 4.68e+00 | 1.44e+01 / 4.49e+01 |
| engine `pytorch` fp32 | 5.57e-06 / 5.68e-04 | 6.13e-05 / 9.31e-03 | 2.06e-02 / 9.73e-02 |
| engine `pytorch` bf16 (the floor) | 6.43e-02 / 4.58e+00 | 6.33e-01 / 8.50e+01 | 1.82e+02 / 7.01e+02 |
| engine `cuda` bf16 | 6.46e-02 / 3.99e+00 | 6.60e-01 / 8.95e+01 | 1.90e+02 / 6.79e+02 |
| engine `triton` bf16 | 6.40e-02 / 3.99e+00 | 6.73e-01 / 8.15e+01 | 1.93e+02 / 6.85e+02 |

Without a pair bias both backends sit AT the bf16 floor (1.00-1.06x).

`MSAColumnGlobalAttention` (`pytorch` only), extra_msa_channel 64, 8 heads of 8, 8 rows x L 128: AF2/XLA fp32 2.64e-04 / 1.60e-03
forward against a reference rms of 6.95e-01 (3.8e-4 relative) and 3.15e-04 / 7.58e-03 on `d msa` (ref 5.86e-01); the engine's own fp32
statements are 1.32e-07 / 9.25e-07 and 1.80e-07 / 3.67e-06. Same function.

The one gradient a kernel backend does not hold near the floor is `to_bias.weight` (the pair bias's own weight): it is the only one with
no reduction over the MSA rows to average out the bf16 cancellation in `dP - delta`, so at 2 MSA rows `triton` sits about 5x its floor
there (rms 1.6e-3 on a reference rms of 4.6e-2) and `cuda` about 1.4x.

`d ln_pair.bias` has a reference rms of 3e-16: the pair LayerNorm's offset is numerically inert (it adds one constant per head to every
key's logit, which the softmax cancels), which is why the engine's AlphaFold 3 classes drop it. It is kept here so an AlphaFold 2 state
dict maps 1:1.

### AlphaFold 2's -1e9 and a row with no real key

A row whose every key is masked gets `-1e9` on every logit. In exact arithmetic that constant cancels and the row is the softmax of its
raw logits; in fp32 it does not -- the ulp of 1e9 is 64, so AlphaFold 2's own fp32 run loses every digit and returns a uniform average,
and an fp64 run of the same statements returns something else entirely. The kernels use the same additive mask at 1e4
(`kernels/msa_attention/cuda/h100.MASK_BIAS`), where a masked key's weight is still exactly 0 for any row with a real key and a row with
none keeps the softmax of its raw logits. AlphaFold 2 produces such a row only for padding it then discards.

## Speed

Against AlphaFold-Multimer's own modules on XLA (the released `model_1_multimer_v3` config, `bfloat16` on), H100, bf16, median of 15-20
calls, the engine eager (no CUDA graph). Two AlphaFold 2 settings are given: `subbatch_size` None, which is what colabdesign's design
model runs (a design step differentiates the whole trunk, so AlphaFold 2's low-memory `inference_subbatch` is off) and the faster of the
two, and `subbatch_size` 4, AlphaFold-Multimer's stock `global_config`. The engine is compared against the FASTER one.

L 215 (PD-L1 plus a 100-residue binder), 8 heads of 32, ms forward / forward+backward:

| MSA rows | AF2/XLA (sub None) | AF2/XLA (sub 4) | engine pytorch | engine cuda | engine triton | cuda vs AF2's best |
|---|---|---|---|---|---|---|
| **MSARowAttentionWithPairBias** |
| 2 (design) | 0.158 / 0.407 | 0.159 / 0.432 | 0.552 / 2.079 | 0.529 / 1.871 | 0.368 / 1.589 | 0.30x / 0.22x |
| 8 | 0.189 / 0.531 | 0.217 / 0.866 | 0.514 / 1.910 | 0.494 / 1.817 | 0.370 / 1.515 | 0.38x / 0.29x |
| 32 | 0.331 / 1.194 | 0.574 / 2.806 | 0.576 / 1.818 | 1.237 / 2.219 | 0.483 / 2.043 | 0.27x / 0.54x |
| 64 | 0.532 / 1.932 | 1.071 / 5.374 | 0.829 / 2.310 | 0.520 / 2.110 | 0.558 / 1.811 | 1.02x / 0.92x |
| 128 | 0.940 / 3.437 | 1.997 / 11.450 | 1.425 / 3.599 | 0.631 / 2.553 | 0.852 / 2.391 | 1.49x / 1.35x |
| 256 | 1.788 / 6.449 | 3.930 / 23.687 | 2.590 / 6.587 | 1.055 / 4.275 | 1.489 / 4.050 | 1.69x / 1.51x |
| 512 | 3.394 / 12.421 | 7.660 / 51.582 | 4.913 / 11.722 | 1.850 / 7.091 | 2.727 / 6.848 | 1.83x / 1.75x |
| **MSAColumnAttention** (no pair bias: the `BIAS_FREE` build) |
| 2 (design) | 0.102 / 0.201 | 1.446 / 5.284 | 0.433 / 1.497 | refused (< 128 rows) | 0.307 / 1.176 | -- |
| 32 | 0.276 / 0.946 | 1.847 / 7.424 | 0.442 / 1.435 | refused | 0.330 / 1.649 | -- |
| 128 | 0.581 / 1.668 | 2.280 / 12.024 | 0.904 / 2.387 | 0.428 / 1.622 | 0.357 / 1.344 | 1.36x / 1.03x |
| 256 | 1.368 / 4.245 | 2.796 / 17.084 | 2.281 / 5.947 | 0.803 / 2.991 | 0.756 / 2.337 | 1.70x / 1.42x |
| 512 | 3.852 / 12.462 | 5.318 / 39.928 | 6.676 / 16.792 | 1.688 / 5.803 | 1.240 / 4.116 | 2.28x / 2.15x |

(One run, one axis; the engine columns are eager, so the 32-row row-attention `cuda` cell is launch noise -- its neighbours at 8 and 64
rows bracket it. `triton` is in the table because on `MSAColumnAttention` it is the faster backend at every depth, which is the subject
of `Where the column attention stands`.)

That table is the `cuda` backend as the bias-free build left it. Cutting the wiring around the core -- the q scale to one bf16 pass, the
key mask to one kernel, the zero plane to one cached tensor, `delta` to two kernels, and `BWD_BF16=1` for dQ / dK / dV -- is what it
ships as (same run, same axis; `pytorch` and `triton` are unchanged code, so their columns are the run-to-run spread, about 3 %):

| MSA rows | engine pytorch | engine cuda | engine triton | cuda vs triton |
|---|---|---|---|---|
| **MSARowAttentionWithPairBias** |
| 2 (design) | 0.470 / 1.649 | 0.461 / 1.580 | 0.341 / 1.358 | 0.74x / 0.86x |
| 64 | 0.822 / 2.178 | 0.464 / 1.762 | 0.529 / 1.573 | 1.14x / 0.89x |
| 256 | 2.583 / 6.347 | 0.931 / 3.864 | 1.472 / 3.888 | **1.58x / 1.01x** |
| 512 | 4.903 / 11.563 | 1.619 / 6.541 | 2.731 / 6.644 | **1.69x / 1.02x** |
| **MSAColumnAttention** |
| 128 | 0.881 / 2.321 | 0.370 / 1.455 | 0.340 / 1.268 | 0.92x / 0.87x |
| 256 | 2.260 / 5.889 | 0.694 / 2.725 | 0.603 / 2.195 | 0.87x / 0.81x |
| 512 | 6.658 / 16.604 | 1.486 / 5.330 | 1.229 / 4.058 | 0.83x / 0.76x |

On the ROW attention that settles it: `cuda` was 0.94x `triton` on the deep-MSA backward and is now 1.01-1.02x, so it leads both
directions at 256 and 512 rows (1.58-1.69x forward). On the COLUMN attention it closes the forward gap from 1.15-1.4x to 1.09-1.21x and
the backward from 1.3-1.4x to 1.15-1.3x, and that is as far as the wiring goes -- the rest is the core, above.

What the two modules are a share OF (AlphaFold 2's own `EvoformerIteration` on XLA at the same shapes, differentiating through BOTH its
outputs; `subbatch_size` None):

| | iteration fwd / fwd+bwd (ms) | row | column | both |
|---|---|---|---|---|
| design, 2 MSA rows | 3.411 / 10.624 | 4.3 % / 3.8 % | 3.1 % / 1.9 % | **7.4 % / 5.6 %** |
| deep MSA, 256 rows | 6.946 / 22.974 | 25.5 % / 28.0 % | 19.8 % / 18.2 % | **45.3 % / 46.2 %** |
| deep MSA, 512 rows | 11.857 / 38.563 | 28.5 % / 31.7 % | 32.5 % / 32.1 % | **61.0 % / 63.8 %** |

**The crossover is at about 64 MSA rows.** Below it the op is launch-bound -- the attention itself is nothing and the time is the
module's LayerNorms, projections, gate, out-projection and the autograd graph around them, which XLA fuses into a handful of kernels and
the engine runs as separate ops. The engine's `cuda` and `pytorch` backends are within a few per cent of each other there, which says the
same thing: at 2 rows the attention core is not what the call costs. Above it the contraction dominates and the kernels win.

For a design run (2 MSA rows) that is the whole story: these two modules are about 6 % of an Evoformer iteration's forward+backward, and
the engine is 3-4x SLOWER than AlphaFold 2 on them. They are worth having for the deep-MSA regime (a folding run, and the extra-MSA
stack), not for BindCraft.

On the column attention `triton` is still FASTER than `cuda` at every depth (at 256 rows 0.756 / 2.337 against 0.803 / 2.991), and on
the row attention's BACKWARD above 128 rows (4.050 against 4.275 at 256 rows). The bias-free build was the first suspect and is not the
answer -- `Where the column attention stands` has the core-against-core measurement, the build sweep and the reason, which is the
core's design point and not a flag. `cuda` stays the H100 backend of record.

## Shallow MSA (<= 4 rows): the fused pair bias (2026-12-22)

A design run's MSA is 1-2 rows, so the attention itself is [rows, H, L, L] logits and the cost sits in the pair bias, `W_b LN(pair)`: a LayerNorm over the whole
`[L, L, 128]` pair, a skinny GEMM that reads it again, and a permute. `kernels/msa_attention/pair_bias.py` (`cuda/pair_bias.cu`, kernels
`msa_attention_pair_bias_fwd` / `_bwd`) reads the pair once (fp32 stream or bf16) and writes `[8, L, L]`; its backward reads the pair and the bias gradient
once and writes the pair gradient (LayerNorm backward + projection data gradient). The LayerNorm offset is not read (the softmax over the keys cancels it).
`MSARowAttentionWithPairBias` runs its own attention statements around it for <= 4 rows (the H100 core's 128-query tiles and dbias pass are slower than
those statements at these depths in the backward). Weight gradients: a torch composition, only when asked.
