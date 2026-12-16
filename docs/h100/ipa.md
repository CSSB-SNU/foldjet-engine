# Invariant point attention on H100

## Scope

`InvariantPointAttention` (`modules/ipa.py`): AlphaFold 2's structure-module attention (Jumper et al. 2021, Suppl. Alg. 22;
AlphaFold-Multimer `folding_multimer.py`). Three logit terms -- a scalar query/key dot product, a *point* term that is the squared
euclidean distance between query and key points placed in the **global** frame, and a projection of the pair representation -- then a
read-out of scalar values, point values returned to the query's own local frame, their norms and a pair aggregation:

    logit[q, k, h] = sw <q_s[q, h], k_s[k, h]>  -  0.5 w_h sum_p |q_p[q, h, p] - k_p[k, h, p]|^2  +  (W_2d z[q, k])_h  -  1e5 (1 - m_q m_k)
    attn           = softmax_k( logit_scale * logit )
    out[q]         = W_out [ attn . v_s | R_q^T (attn . v_p - t_q) | |R_q^T (attn . v_p - t_q)| | attn . z ]

`forward(single [B, L, d_single], pair [B, L, L, d_pair], mask [B, L] bool, rotations [B, L, 3, 3], translations [B, L, 3])`, returning
`[B, L, d_out]`. Differentiable in `single`, `pair`, **both frame tensors** and every parameter (`trainable_point_weights` included);
`mask` is data. AlphaFold-Multimer v3's widths: single 384, pair 128, 12 heads, 16 scalar query/key and 16 scalar value channels a head,
4 query/key points, 8 value points, output 384 -- and **8 fold iterations with shared weights** (`hk.scan` over one `fold_iteration`),
so one parameter set is run eight times.

`variant="multimer"` (the default) multiplies the summed logits by `1 / sqrt(3)`; `variant="monomer"` (`folding.py`) folds the same
factor into each of the three per-term weights instead. That is the only difference between the two releases' IPA, and it is exactly
where the point weights are parameterised: both take `w_h = c * softplus(trainable_point_weights_h)`, the multimer with
`c = sqrt(2 / (9 n_point_qk))` and the monomer with `c = sqrt(2 / (27 n_point_qk))`.

Backends: `pytorch` (the reference: AlphaFold-Multimer's own statements, term for term, so a released checkpoint loads into it through
`load_af2_multimer_state_dict`), `cuda` (H100 sm_90a only), `triton` (any CUDA card, the portable fallback -- never deleted, and on an
H100 its selection in a real run is a bug).

Requirements row: `InvariantPointAttention`, `token_single`, 128 | 215 | 256 | 384 | 512, `float32 | master`, `eval | train`, 1 sample.

Judging: [../measure.md](../measure.md); backends: [../modules.md](../modules.md); kernels: [../kernels.md](../kernels.md).

## What the kernels do differently

The reference evaluates AF2's pairwise squared difference literally, an `[B, L, L, H, n_point_qk]` tensor. The kernels never build it.
With `w_h > 0` (a softplus times a positive constant),

    -0.5 w_h sum_p |q_p - k_p|^2  =  w_h ( <q_pt, k_pt> - 0.5 |q_pt|^2 - 0.5 |k_pt|^2 )

so the whole bilinear part of the logits is **two dot products a (query, key) pair** -- one over the `d_hidden` scalar channels, one over
the `3 n_point_qk` point channels -- plus a row term and a column term each side computes from its own loads. Both kernels read one
packed feature tensor per side, `[B, H, L, d_hidden + 3 n_point_qk]` (`kernels/ipa/common.py`, `pack_features`), and fuse the pair bias,
AF2's `-1e5 (1 - m_q m_k)` mask penalty, the `1 / sqrt(3)` scale and the softmax into the same pass.

Everything is fp32. The identity above is a cancellation (`|q|^2` and `|k|^2` are an order of magnitude above the difference they leave),
so TF32 would throw away the point term: the CUDA kernel is plain fp32 CUDA-core code and the Triton kernel calls `tl.dot` with
`input_precision="ieee"`.

The backward is the same identity read the other way. With `dl` the gradient of the SCALED logits (what the backward kernel returns,
`logit_scale * attn * (dattn - sum_k attn dattn)`), `S_q = sum_k dl` and `S_k = sum_q dl`:

| gradient | expression |
|---|---|
| `d / d q_scalar` | `sw (dl . k_scalar)` |
| `d / d k_scalar` | `sw (dl^T . q_scalar)` |
| `d / d q_point` | `w_h ((dl . k_point) - q_point S_q)` |
| `d / d k_point` | `w_h ((dl^T . q_point) - k_point S_k)` |
| `d / d bias` | `dl` |
| `d / d w_h` | `sum_q <q_point, dl . k_point> - 0.5 sum_q S_q |q_point|^2 - 0.5 sum_k S_k |k_point|^2` |

-- two batched GEMMs over the packed features and a few reductions, no `[L, L, H, P]` tensor on the backward either. The gradients into
`rotations` and `translations` then come from the point projections' own `x_global = R x_local + t` and the read-out's `R^T (x - t)`,
which autograd differentiates; `rotations` is applied as a matrix and its inverse as the transpose, exactly as AF2's `Rot3Array.inverse`
does, so the gradient is the gradient of that expression and the frames need not be orthonormal for it to be the right one.

## Kernels

CUDA (`kernels/ipa/cuda/ipa_attention.cu`, built as `ipa_attention_sm90`, `-arch=sm_90a`), opaque ops `ipa_attention_cuda_forward` /
`_backward`:

| kernel | grid | what it does |
|---|---|---|
| `ipa_attn_fwd_k` | (B H, L), 256 threads | one block per (batch, head, query). Stages the query's packed features in shared memory, each thread holding its own keys' logits in registers (`kKeysPerThread` 8, so `L <= 2048`); two block reductions (max, sum) and ONE global write of the attention row. The key features come straight from L2 (one head's are a few tens of KB). |
| `ipa_attn_bwd_k` | (B H, L), 256 threads | the softmax backward: reads the attention and upstream rows into registers, one block reduction for `sum_k attn dattn`, writes `logit_scale * attn (dattn - dot)`. |

Triton (`kernels/ipa/triton/main.py`), any CUDA card: `ipa_attn_fwd_kernel` / `ipa_attn_bwd_kernel`, one program per
(batch, head, query tile), the whole key row in one tile (`BK` = the next power of two above `L`, so `L <= 1024`), the pair bias read
once and the softmax exact in a single pass. No TMA.

Outside those ranges both backends refuse with their reason (`_supports_cuda` / `_supports_triton`): a bad dtype, a non-H100 card for
`cuda`, `L` past the kernel's row, a `d_hidden` that is not a multiple of 8 or an odd `n_point_qk`. A backend never falls back.

## Measured (H100)

Accuracy against an fp64 reference, with the **released** AlphaFold-Multimer v3 weights, at 215 tokens (26 of them padding), rms:

| | forward | d single | d pair | d rotations | d translations | d point weights |
|---|---|---|---|---|---|---|
| AF2/XLA fp32 | 6.82e-2 | 5.40e+0 | 1.06e-2 | 1.90e+1 | 4.27e+0 | - |
| engine `pytorch` | 9.52e-3 | 2.12e-1 | 1.02e-3 | 1.18e+0 | 1.93e-1 | 1.86e+0 |
| engine `cuda` | 9.52e-3 | 2.12e-1 | 1.02e-3 | 1.18e+0 | 1.93e-1 | 1.86e+0 |
| engine `triton` | 9.52e-3 | 2.12e-1 | 1.02e-3 | 1.18e+0 | 1.93e-1 | 1.85e+0 |

Relative rms of the reference: forward 8.6e-5, d single 5.8e-4, d pair 4.2e-4, d rotations 5.1e-4, d translations 3.3e-4 -- against
AF2/XLA's own 6.1e-4 / 1.5e-2 / 4.4e-3 / 8.2e-3 / 7.4e-3. Both kernels sit on the reference to three figures on every quantity, the
gradients into the frames included: the bilinear rewrite costs nothing at these magnitudes.

Speed, CUDA graph against AF2's jitted program (ms, one IPA call, median of 30 replays; eager timing of this op is host-launch-bound and
is not a target):

| L | AF2/XLA fwd | pytorch | triton | cuda | AF2/XLA fwd+bwd | pytorch | triton | cuda |
|---|---|---|---|---|---|---|---|---|
| 128 | 0.150 | 0.253 | 0.191 | 0.193 | 0.467 | 0.753 | 0.707 | 0.707 |
| 215 | 0.196 | 0.358 | 0.270 | 0.273 | 0.681 | 1.078 | 0.928 | 0.923 |
| 256 | 0.212 | 0.413 | 0.283 | 0.293 | 0.691 | 1.239 | 0.991 | 0.994 |
| 384 | 0.304 | 0.695 | 0.416 | 0.438 | 0.987 | 1.993 | 1.409 | 1.426 |
| 512 | 0.408 | 1.006 | 0.514 | 0.556 | 1.379 | 2.955 | 1.907 | 1.937 |

The kernels buy 1.3x over the reference forward and 1.2x forward+backward at the design size (2.0x / 1.5x at 512), and the two are
within 2-8 % of each other -- at these widths the fused attention is a small part of the call and what is left is the projections, the
read-out GEMMs and the concatenation, still one torch op at a time. AF2/XLA remains 1.36-1.39x ahead at 215 tokens because XLA fuses the
whole module, projections included, into one program. Closing that would mean fusing the read-out side (the value projections, the
inverse-frame rotation, the norms and the pair aggregation) into the attention kernel, which is not done.

## Why this module exists

BindCraft's binder hallucination back-propagates through the whole of AlphaFold 2, structure module included, so IPA needs a forward
**and** a backward. Measured on an H100 at BindCraft's design size (PD-L1 target + 100-residue binder = 215 tokens,
AlphaFold-Multimer v3, released weights), one design step is 134.3 ms forward and 390.7 ms forward+backward; the structure module head
is 2.19 ms / 9.55 ms of that (1.6 % / 2.4 %), and IPA is 1.09 ms / 5.84 ms (0.8 % / 1.5 % of the step; 50 % / 61 % of the structure
module). The structure module is a small share of a design step -- the Evoformer's pair operations are 82 % of an Evoformer iteration
and there are 48 of them -- so IPA is built because the step must run in PyTorch at all, not because it is the hot spot.

## The fused `cuda` path (2026-12-14)

The first release fused only the logits and softmax; a CUPTI timeline at L = 215 showed the attention kernel at 30 us of a 281 us forward and
10 us of a 973 us forward+backward (196 kernels), the rest being the read-out and projections as separate torch ops (and AF2/XLA's own
program at 132 / 505 us of kernel time, 27 / 101 kernels). `kernels/ipa/cuda/ipa_fused.cu` (`ipa_fused_sm90`) replaces that for
AF2-Multimer's widths (12 heads x 16 scalar, 4 / 8 points, d_pair 128; the 4-head / d_pair 32 test shape; fp32; L <= 700):

* forward: one cuBLAS GEMM (six projections), a prep kernel (frame transform, packed global-frame features), one block per (b, query)
  holding all heads (pair bias from the pair row, logits, softmax, value / point / pair aggregation, R^T (x - t), norms, written as the
  output projection's input row), one GEMM;
* backward: a per-query kernel (d attn, softmax backward, d pair, pair-bias partials, query-side gradients, frame gradient through the
  read-out), a key-side kernel, a fixed-order reduction (no atomics: bitwise reproducible), a per-token kernel (local-frame gradients,
  grad into R and t), and the GEMMs.

`InvariantPointAttention.fused = False` restores the first release's path. Median CUDA-graph replay, ms, forward / forward+backward
(static gradient buffers, as before), against AF2/XLA: L=64 0.053/0.174 vs 0.137/0.406; L=128 0.076/0.253 vs 0.162/0.498; L=215
0.130/0.440 vs 0.195/0.688; L=384 0.238/0.811 vs 0.303/0.999. Accuracy against fp64 is that of the reference (see the table above).

## Tensor-core path, `cuda:h100_sm90` 2 (2026-12-15)

Measured first (CUPTI per-kernel traces, only to locate cost; L=512 forward): the previous fused path spent 399 of its 461 us in ONE
CUDA-core kernel (`ipa_fwd_k`, one block per query, re-reading the packed key / value features and the pair row from L2 for every query);
AF2/XLA runs its large GEMMs as TF32 tensor-core kernels (cutlass `s1688`, `sm90_xmma ... tf32f32`) for every term including the point term
(hence its error, 7x the engine's). The L^2 part is therefore not tensor-core-bound but traffic- and latency-bound in the engine.

`kernels/ipa/cuda/ipa_tc.cu` (`ipa_tc_sm90`) replaces the per-query kernel by streaming kernels: the pair bias (`rowdot_k`) and the pair
aggregation (`pairagg_k`) are 3xTF32 `mma.m16n8k8` GEMMs (operands split into a TF32 head and tail, fp32 accumulation) that read the pair once
each; the logit / softmax (`logits_k`) stays fp32 FFMA (the cancelling bilinear point form, 16 queries a block so the key features are reused);
the per-head aggregations (`headgemm_k`) are 3xTF32 with the key axis split across a block's warps. The backward is the same split
(`dsoft_k`, `dpair_k`, three `headgemm_k`, a W_b-partials `pairagg_k`, a per-token finish); column 28 of the packed query / key rows is 1, so
S_q and S_k come out of the same GEMMs. No atomics: bitwise reproducible.

Accuracy against fp64 (released weights, 215 tokens, rms): forward 9.51e-3, d single 0.212, d pair 1.02e-3, d rotations 1.178, d
translations 0.1925, d point weights 1.98 (the reference 1.86; XLA: 6.8e-2 / 5.40 / 1.06e-2 / 19.0 / 4.27) -- unchanged to three figures
except the point weights (+7 %).

Speed, CUDA-graph replay, 30 repeats, median ms, forward / forward+backward (static gradient buffers; JAX timed as block_until_ready wall
time, the established protocol), spread (min..max) under 3 % of the median on every cell:

| L | AF2/XLA | engine cuda | speedup fwd / fwd+bwd |
|---|---|---|---|
| 64 | 0.138 / 0.405 | 0.059 / 0.195 | 2.34 / 2.08 |
| 128 | 0.158 / 0.479 | 0.076 / 0.258 | 2.10 / 1.86 |
| 215 | 0.190 / 0.665 | 0.106 / 0.377 | 1.79 / 1.76 |
| 384 | 0.289 / 0.934 | 0.203 / 0.685 | 1.42 / 1.36 |
| 512 | 0.392 / 1.339 | 0.269 / 0.937 | 1.45 / 1.43 |
| 640 | 0.573 / 2.060 | 0.388 / 1.347 | 1.48 / 1.53 |

`fused.MAX_LENGTH` stays 700. Remaining cost at L=384 (kernel us, forward): `pairagg_k` 47, `rowdot_k` 46 (each reads 75 MB of pair; the
DRAM floor is ~23 us), two cuBLAS fp32 GEMMs 35, `logits_k` 33.
