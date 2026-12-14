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
| `MSAColumnAttention` | reference | the same core over the MSA rows (MSA depth >= 128: the core's query tile) | the same Triton core, no bias |
| `MSAColumnGlobalAttention` | reference | -- | -- |

### Why there is no new CUDA kernel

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

The `triton` core (`kernels/msa_attention/triton/main.py`) is the portable fallback and takes the per-row additive key mask inside the
kernel; four passes (flash forward with the row LSE, `delta = rowsum(dO o)`, dK / dV, dQ) plus a dbias pass of its own over the
(query block, key block) tiles that sums the rows inside the program -- no atomics, no per-row buffer. On an H100 a `triton` selection in
a real run is a bug.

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

| MSA rows | AF2/XLA (sub None) | AF2/XLA (sub 4) | engine pytorch | engine cuda | cuda vs AF2's best |
|---|---|---|---|---|---|
| **MSARowAttentionWithPairBias** |
| 2 (design) | 0.147 / 0.395 | 0.144 / 0.379 | 0.496 / 1.693 | 0.501 / 1.704 | 0.29x / 0.22x |
| 8 | 0.180 / 0.540 | 0.228 / 0.915 | 0.499 / 1.782 | 0.477 / 1.726 | 0.38x / 0.31x |
| 32 | 0.328 / 1.190 | 0.584 / 2.790 | 0.572 / 1.999 | 0.492 / 1.940 | 0.67x / 0.61x |
| 64 | 0.529 / 1.943 | 1.063 / 5.369 | 0.829 / 2.247 | 0.492 / 1.899 | 1.08x / 1.02x |
| 128 | 0.941 / 3.428 | 2.007 / 11.397 | 1.420 / 3.572 | 0.632 / 2.445 | 1.49x / 1.40x |
| 256 | 1.770 / 6.432 | 3.907 / 23.422 | 2.587 / 6.426 | 1.059 / 4.152 | 1.67x / 1.55x |
| 512 | 3.388 / 12.296 | 7.668 / 51.212 | 4.899 / 11.605 | 1.850 / 7.040 | 1.83x / 1.75x |
| **MSAColumnAttention** |
| 2 (design) | 0.104 / 0.213 | 1.593 / 5.764 | 0.442 / 1.419 | refused (< 128 rows) | -- |
| 32 | 0.184 / 0.475 | 1.853 / 7.425 | 0.449 / 1.466 | refused | -- |
| 128 | 0.582 / 1.672 | 2.117 / 10.975 | 0.883 / 2.354 | 0.426 / 1.626 | 1.37x / 1.03x |
| 256 | 1.389 / 4.197 | 2.966 / 18.064 | 2.271 / 5.899 | 0.812 / 2.976 | 1.71x / 1.41x |
| 512 | 3.860 / 12.236 | 5.330 / 39.762 | 6.635 / 16.629 | 1.702 / 5.878 | 2.27x / 2.08x |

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

On the column attention the `triton` core is FASTER than the `cuda` one (at 256 rows 0.599 / 2.174 against 0.823 / 2.980): the sm_90a
core has no no-bias build, so a bias-free attention still reads a zeroed `[H, M, M]` bias plane. `cuda` stays the H100 backend (the
engine's rule), and this is a known gap of the wiring, not of the module.
