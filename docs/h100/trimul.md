# Triangle multiplicative update on H100 (sm90)

Scope: `TriangleMultiplication` (backends `pytorch`, `cuda`, `triton`, `cueq`, `anthropic`), `BidirectionalTriangleMultiplication`
(`pytorch`, `cuda`, `triton`) and `TriangleMultiplicationRF3` (`pytorch`, `cuda`, `triton`, `anthropic`: the contraction divided by the unmasked length is
folded into the left projection `W_a / n` for `cuda` / `triton` (one launch per sample when the masks differ), into `W_b / n` per
sample for `anthropic`) of `modules/triangle.py`. The requirement rows (`requirements/requirements_module.csv`) ask for L 128-768
(multiples of 128), dtype `master` (bf16 activations, fp32 master parameters), modes `eval` and `train`, `p_drop=0.25`:
single direction (outgoing and incoming) at d_pair 64, 64 with d_hidden 128, 128, 256, 384, 512; bidirectional at d_pair 64, 128,
256, 384, 512; RF3 at 64 and 128. Backend selection, `_supports_<backend>` and the measurer: [../modules.md](../modules.md),
[../kernels.md](../kernels.md), [../measure.md](../measure.md).

```
x = LN_in(pair)
a = sigmoid(x W_ag) o (x W_a),  b = sigmoid(x W_bg) o (x W_b)        (masked by m_i & m_j)
t = sum_k a_ik b_jk  (outgoing) | sum_k a_ki b_kj  (incoming)        (bidirectional: first d_hidden channels outgoing, second incoming)
y = pair + drop_row(sigmoid(x W_g) o (LN_out(t) W_o))
```

## Backends

| backend | what runs | range (`_supports_*`) |
|---|---|---|
| `pytorch` | the module's statements | reference |
| `cuda` | `integrations/trimul_h100.py` over `kernels/trimul_inproj/cuda/`: `update_inference` (`serves_inference`) without grad or live dropout, else `update` (bidirectional: `serves`; single direction: `serves_single`) | bf16 pair on capability (9, 0) (A100 (8, 0): `integrations/trimul_sm80.py`, `trimul_inproj/cuda/sm80*.py`), square, bool `[B, L]` mask, plus the integration's contract (below) |
| `triton` | `trimul_inproj/triton/unidirectional.trimul_triton` / `bidirectional.bidirectional_trimul_triton`: the whole update incl. residual and row dropout, one launch sequence per sample | CUDA, bf16 pair, square, bool mask; d_hidden != d_pair only with both multiples of 16, d_pair <= 256, d_hidden <= 512, or exactly (384, 256) (`contract.hidden_refusal`) |
| `cueq` | `cuequivariance_torch.triangle_multiplicative_update` (single direction), residual and dropout by the module | fp32 masters cast to the pair's dtype in autograd, one LN epsilon, widths % 32, bf16 / fp32, the library's kernel band |
| `anthropic` | `opt_core.kernels.trimul` (tier `fast`), single direction, residual in its epilogue | inference only, no live dropout, the face casts fp32 masters to the pair's dtype, rows listed in `_ANTHROPIC_EXCLUDED_ROWS` excluded |

## Kernels

Names from `requirements/requirements_kernel.csv` (family `trimul_inproj`, 97 names, 6 of them the A100 `*_sm80` kernels); sources under
`kernels/trimul_inproj/cuda/h100_sources/` unless noted.

| kernels | role | what they do |
|---|---|---|
| `trimul_fwd_front_sm90`, `trimul_fwd_output_sm90`, `trimul_fwd_output_wide_sm90` | forward / forward_infer | packaged K1 / K3 unit (`inference/tmn_kernels.cuh`, `tmn_k3_wide.cuh`; `h100_inference.py`): K1 = LN_in + four gated projections into channel-major planes, K3 = LN_out + output projection + gate + residual |
| `trimul_output_saveact_sm90`, `trimul_b1_bwd_sm90`, `trimul_b1_reduce_bwd_sm90`, `trimul_b7_bwd_l384_sm90`, `trimul_b7_bwd_sm90` | forward_train / backward | D128 bidirectional training (`h100_training.py`): K3 with saves (`output/save_k3.cu`), fused B1 (`b1/b1_fused.cu`) and its reduce, B7 (`b7_384/joint.cu`, `b7_768/joint.cu`) |
| `trimul_single_front_sm90`, `trimul_single_b1_bwd_sm90`, `trimul_single_reduce_bwd_sm90`, `trimul_single_b7_bwd_sm90` | forward_train / backward | D128 single direction (`h100_single.py`): K1 (`h100_native`), on-chip B1 (`single_output/kernel.cu`), streamed producer-consumer B7 (`single_b7/joint.cu`) |
| `trimul_d64_output_saveact_sm90`, `trimul_d64_b1_bwd_sm90`, `trimul_d64_b2_bwd_sm90`, `trimul_d64_fin_bwd_sm90`, `trimul_d64_uni_*` (3) | forward_train / backward | D64 training (`h100_d64_b200gate.py`, `h100_uni_d64_b200gate.py`; `d64_train/`): K3 with saves, B1 / B2 / finish, bidirectional and single direction |
| `trimul_b200style_*` (16) | forward / backward | the Hopper port of the B200 wide algorithm (`h100_b200style*.py`, `b200style/`, `b200_sources/wide_bwd.cu`): fronts (RS / direct / D512 shared-resident `k1ss*`, saving and backward variants), K3 outputs (standard, static, reorder, `tmasave` saving variants per width), LN-affine fold, gate / LN_out / column-sum / LN_in backward |
| `trimul_wide_front_sm90`, `trimul_wide_front_shared_sm90`, `trimul_wide_output_stream_sm90` | forward_infer | bidirectional D256 / 384 / 512 inference (`h100_wide_inference.py`, `wide_forward/`) |
| `trimul_wide_*` (other 30), `trimul_uni_wide_front_d512_saveact_sm90`, `trimul_uni_wide_ln_in_d512_sm90` | forward_train / backward | wide training, bidirectional (`h100_wide_training.py`) and single direction (`h100_uni_wide_training.py`), `wide_train/*.cu`: fronts with saved preactivations, output LN, output epilogue, gate / gate-affine backward, output-LN backward, `contract_gp`, D512 compact / delta / gather / scatter backward, input-LN backward and reductions |
| `trimul_aux_*` (14) | forward / backward | `mw_aux_*` glue (`_h100_pack.py`, `h100_b200style_aux.py`): weight packs, pair / training masks, unit dropout scale, LN-affine fold, norms, copies, gradient layout, parameter-gradient finishes |
| `trimul_gemm_gate_mmajor`, `trimul_outproj_layernorm_gemm_gate`, `trimul_output_f567_train`, `trimul_bwd_gate_packed`, `trimul_input_ln_residual_bwd`, `trimul_input_dual_bwd`, `gated_projection_bwd_gate_dropres` | forward / backward | the Triton path (`trimul_inproj/triton/`), see [Triton path](#triton-path) |

`kernels/tm1/` (`trimul_gemm_gate_triton`, `trimul_bwd_gate_recompute_triton`) and `kernels/tm2/` (`trimul_outproj_gemm_gate_triton`,
`trimul_outproj_bwd_gate_recompute_triton`) are Triton gated-GEMM kernels that no module imports and no requirement row names.

## CUDA path selection (`integrations/trimul_h100.py`)

| width | inference | training |
|---|---|---|
| D64 / D128, d_hidden = D | packaged K1 -> cuBLAS contraction -> K3, any L >= 16; single direction from L >= 1000 (D64) / 768 (D128) the port's row-padded form (`ROWPAD_FROM`) | bidirectional: `h100_d64_b200gate` (D64), `h100_training` (D128); single: `h100_uni_d64_b200gate` (D64), `h100_single` (D128); L % 128 == 0 up to 10240 |
| D64 / D128, d_hidden = 2D, one direction | the bidirectional K1 / K3 unit with a one-direction contraction (`_hidden_twice`) | the bidirectional D64 / D128 kernels with `direction` 1 / 2 |
| D256 / D384 / D512 | the B200-style port at L % 128 == 0 (and any L for single direction D256 / D384, B = 1); B = 1 bidirectional (D384, L768) / (D512, L384): `h100_wide_inference`; B = 1 single D256 below L256: packaged K1 / K3 (`h100_uni_wide_inference` and the D384 L512 native-residual K1 / K3 are checked only after the port, which serves those shapes first) | the port, except B = 1 at L384 / 768: bidirectional `h100_wide_training`, single `h100_uni_wide_training` (`_legacy_native_faster`); B > 1 at those cells: per-sample preserved kernels up to `PER_SAMPLE_LEGACY_TRAINING[(D, L, bidir)]`, else the port |

Common contract: LN epsilon 1e-5 for both LayerNorms, fp32 LN affine (the `master` rows), contiguous pair, `B L^2 < 2^31`. D128
training needs a full 132-SM H100 (its B1 / B7 grids synchronise through global counters; not served on MIG slices).

### Training length: the granule, and what a length between two multiples costs (2026-12-14)

Every training kernel of both families walks the pair **token-flat** (rows `(b, i, j)`) in tiles of 64 rows (the native D64 / D128
B1 / B2 / B7) or 128 (the B200-style port's output and backward tiles), and a tile may not straddle a pair row, so the row length
must be a multiple of the tile; on top of that the native D128 path selects per-length tiles from buckets built for multiples of 128
(`b1/configs.json`, `single_output/selection.json`). Both families refuse a shorter granule **in the launcher**, not only in the
gate, and that was measured (2026-12-14, `_training_length` relaxed to 16 / 8 / 1 and every length tried): D128 single-direction
training raises `single H100 training requires BF16 D128 and a supported multiple of 128` at L 144 / 160 / 176 / **192** / 208 / 224
/ 240 — so not even a multiple of 64 is taken — and D256 raises `B200-style Hopper TriMul requires ... L a multiple of 128` at the
same lengths (its any-`L` row-padded form is gated on `not torch.is_grad_enabled()`). **128 is the floor of the present tile tables
at both widths.** Making an arbitrary `L` cost its own area needs an asymmetric plane (`[B, L, Lp, D]`: pad only the key axis),
which no kernel of either family takes.

A training call at another length is therefore **served by padding, not refused** (route `train_padded`,
`trimul_h100.training_pad_serves` / `update_padded`): the pair is zero-padded to the next multiple, the padded tokens are masked out
and the padded rows and columns are cut off the result. Exact for the real block — a padded token's `a` / `b` are zeroed by the
mask so it adds nothing to a real pair's contraction, LN_in / LN_out are per `(i, j)` over channels, and the cut puts a zero
cotangent on every padded entry, so no input or parameter gradient sees one. The caller's dropout draw stays the reference's draw on
the real pair, zero-extended. The cost is that length's area (L 210 and L 215 both run L 256: 1.49x / 1.42x the pair area, and the
contraction's own `L^3` term 1.81x / 1.69x).

**Correction (2026-12-23, k2trimul): the native D64 / D128 one-direction kernels take every multiple of 64.** The 2026-12-14 refusal
at D128 was the launcher's own `n % 128` check (`h100_single.Plan`), not a kernel limit: with that check at 64 (`n % 64 == 0`, `n >= 128`)
every native kernel (K1 `width_k1`, save-K3, B1 `single_b1`, B7 `b7_joint`, the plane contractions; at D64 the `h100_uni_d64_b200gate`
family) is exact at L 192 / 320 / 448 / 576 -- the configs are n-independent (`selection(n)` falls back to the L384 row), a tile is 64 tokens
and never reads across a pair row at a multiple of 64. Outputs and the input gradient are bit-identical to the run padded to the 128 grid
(`torch.equal`, partly masked pairs included); the parameter gradients sum over every token with another tile count (another fp32
accumulation order) and sit as close to float64 as the padded run (`tests/gpu/test_trimul_granule64.py`: rms and max within 1.1x of the padded
run's, printed per tensor). `trimul_h100.training_granule(module, pair)` is 64 for one-direction, hidden = width D64 / D128 (flags
`D128_GRANULE_64` / `D64_GRANULE_64`, default on) and 128 everywhere else; `training_pad(L, granule)` pads an off-grid length to the 64 grid
(L 170 -> 192, not 256; the pad / cut copies remain for those lengths only). Bidirectional D64 / D128 and hidden-twice calls keep the 128
granule (not measured; no design model runs them: the one bidirectional design consumer, RFD4's psk TriMul, is off in this build and wide).
`p_drop > 0` training (dropscale) is unaffected: `update_padded` passes the caller's draw, zero-extended, for any granule.

Measured on an H100 (fwd + bwd of one module, one CUDA graph, alternating arms, 7 warm reps, spread <= 13 us): D128 L192 / 320 / 448 / 576
405 -> 225 / 855 -> 493 / 1471 -> 879 / 2283 -> 1398 us (1.80 / 1.73 / 1.68 / 1.63x); D64 169 -> 95 / 335 -> 186 / 590 -> 321 / 915 -> 513 us
(1.78 / 1.80 / 1.84 / 1.78x). The real captured Mosaic step (Boltz-2 trunk, 60-residue binder on PD-L1: 175 tokens, design bucket 64 = L 192,
`FJE_TRIATTN_PAD=128`, same process, 7 warm reps): 212.3 -> 180.5 ms (1.176x, spread 0.1 ms); two separate processes of 150 steps each
216.4-218.9 -> 185.9-186.0 ms; steady util (`window.py`, 100 ms smi) 99.99 / 100.0 %.

### AlphaFold 2's four bias vectors: the `_c1` kernels (D128 and D64, 2026-12-14)

AlphaFold 2 carries a bias on every linear layer of the update: `projection/bias` and `gate/bias`, each `[2 * d_hidden]`, and
`output_projection/bias` and `gating_linear/bias`, each `[d_pair]`. No fold reaches them: they sit inside `sigmoid(...)` and inside
the gated product, and the only exact weight-space fold uses `sum_c zhat_c = 0` (`W' = W + b v^T`,
`v_c = 1 / (gamma_c sum_c beta_c / gamma_c)`), whose rank-one term is about 10x the weight it corrects, so bf16 loses about 7 bits to
the cancellation. So the vectors are **in the kernels**, at both of AlphaFold-Multimer's widths: d_pair = d_hidden = **128** (the
evoformer's 48 blocks and the extra-MSA stack's 4) and **64** (the template pair stack's 2). The two trains through different kernel
families -- D128 `h100_single`, D64 `h100_uni_d64_b200gate` -- so each carries its own `_c1` members; inference is one family, the
packaged K1 / K3, at both widths.

**The contract.** Four fp32 vectors, nullable, in the parameter blocks' alignment padding, so `sizeof` does not move (K1Params 512,
K3Params 768) and every caller that leaves them out packs null pointers:

- `K1Params.bias_g` / `bias_p`, `[2 C_H]` fp32 **per plane channel** (`[0, C_H)` the left plane, `[C_H, 2 C_H)` the right -- the
  order both the host-packed and the in-place weight streams give the blocks, since block `b` covers plane channels `CPB b ..`).
- `K3Params.bias_og` / `bias_o`, `[C_Z]` fp32 per output channel.
- B7 reads the front's four as ONE `[4 C_H]` vector in the **packed W1 row order** (`_h100_pack._pack_blocks`: a 64-row block is 32
  gate rows then the 32 projection rows of the same channels), because its sources read the packed matrix row-wise; the host builds it
  with the same pack the weights take (`h100_single.af2_bias_forms`) and unpacks the gradient with `af2_unpack_front_bias`.

**Where the constant lands.** On the fp32 wgmma accumulator, before the gate -- so the engine rounds once where AlphaFold 2 rounds the
linear's output to bf16 first. The lane -> channel map is the wgmma n layout and nothing else: in K1's epilogue this lane's channels of
block `b` are `CPB b + 8 q + 2 (lane & 3) + {0, 1}` (`q < BW/16` the block's gate columns, `q + BW/16` the projection columns of the
same channel); in K3's `stage` they are `BN (b0 + h) + 8 j + 2 (lane & 3) + {0, 1}`; in B1 element `j` sits at `wi 64 + cc(j)`, the
same expression its dG / dP stores already use; in B7's `pair_glu`, at `8 (2 q + (j >> 1)) + 2 (lane & 3) + {0, 1}` of the source
rank's 64 packed rows (`+ 32` for the projection half).

**The gradients come free.** `db = sum_t dp_t` over the preactivation gradient, which both backward kernels already materialise:

- B1 (`single_output/kernel.cu`): the column sums of the staged dG / dP planes -- the same bf16 bytes `dW_og` / `dW_o` contract --
  two threads per column, 32 of the tile's 64 rows each, into the per-CTA partial (which grows 33024 -> 33280 floats, hence a
  `single_reduce_c1` of its own).
- B7 (`single_b7/joint.cu`): `pair_glu` accumulates the 8 gate and 8 projection columns a lane ever holds, and after the tile loop
  the warpgroup reduces them by column **in a fixed thread order** through the CTA's spent weight tile (no shared atomics, so the sum
  is the same every run) into `partb`; the cooperative grid reduction then sums over the clusters into `dbiasf [4 C_H]`.

B7's own constants are **register-resident** (2026-12-14): the sixteen a lane ever adds -- its 8 gate and 8 projection columns of its
source's 64 packed W1 rows -- are a function of `(source rank, lane)` and of nothing the tile loop changes, so `FrontBias<BIAS>` reads
them once per CTA and carries them, instead of the first form's one `__ldg` per value per `pair_glu` (eight `float2` per call, every
tile). `FrontBias<false>` is an empty struct, so the bias-free member asks for not one register, and the arithmetic is identical --
the same adds in the same order, hence the same bits. `B7_BIAS_LDG=1` (`h100_single_b7.BIAS_LDG`, an ablation macro, 0 in every
served build) compiles the first form back, so the two can be A / B'd in one process. Measured that way -- the B7 kernel ALONE, CUDA
events around `h100_single.Plan.front_back`, 50 replays, one process, one set of inputs (`af2engine/scripts/r5_b7ab.py`):

| L | bias-free `b7_joint` | `_c1`, constants in registers | `_c1`, one `__ldg` per value per `pair_glu` |
|---|---|---|---|
| 256 | 0.1069 ms | **0.1094 ms (+2.35 %)** | 0.1117 ms (+4.52 %) |
| 512 | 0.3555 ms | **0.3637 ms (+2.31 %)** | 0.3687 ms (+3.70 %) |

The registers take 2.1 % off B7 at L256 and 1.3 % at L512, and halve what the constants cost inside it (+4.5 % -> +2.3 %). The
answer to "is B7 the residual 8.6 % of the backward" is **no**: with the constants read per call B7 carried 3.7-4.5 % of its own
time, and it now carries 2.3 %, so B7 never held more than about a quarter of that figure. The rest is B1's (its two extra column
sums and the longer per-CTA partial, which also lengthens `single_reduce_c1`) and the forward's K1 / save-K3. At the module level the
change is inside the run-to-run noise of a graph replay (L215 forward + backward 0.4735 -> 0.4716 ms, where the bias-free control
moved 0.4350 -> 0.4359 between the same two processes), which is why it was measured on the kernel.

**Separate instantiations, never a runtime flag.** `BIAS` is a template parameter of `k1_body`, `k3_body`, `infer_k3_body`, B1's
`body` and B7's `b7_body` (D128) and `AF2BIAS` of `b1_body`, `b2_body`, `fin_body` and the D64 `infer_k3_body` (D64 -- named
`AF2BIAS` there and not `BIAS`, which in that file is `b1::BIAS`, the shared-memory offset of B1's staged constants; a template
parameter of that name shadows it and `smem + BIAS` becomes `smem + (int)false` / `+ (int)true`), and the biased members
carry the name field `_c1` (`tmn_k1_..._c1`, `tmn_k3_..._c1`, `save_k3_c1`, `single_b1_c1`, `single_output_c1`, `single_reduce_c1`,
`b7_joint_c1`; `uni64_b1w_b7gate_c1`, `uni64_b2w_affinereg_c1` and its two siblings, `uni64_finw_b7gate_c1`). The bias-free kernels
keep their instruction stream byte for byte, and a bias of exactly zero reproduces their output and every gradient bit for bit
(checked on the GPU, both widths).

**Routes.** `integrations/trimul_h100.af2_route`: `infer` (packaged K1 / K3, both widths), `train` (D128: native K1 + contraction +
save-K3 forward, B1 + contractions + B7 backward; D64: packaged K1 + contraction + save-K3 forward, B1 + contractions + B2 + finish
backward) and `train_padded` at a length that is not a multiple of 128, exactly as the bias-free call. The biased
inference always takes the **packaged** K1 / K3: neither the port's any-L row-padded form (`ROWPAD_FROM`, D64 / D128 from L768 /
L1000) nor its folded K3 has a slot for a per-channel constant, so above those lengths this costs the packaged path's speed, not a
route. The B200-style port is untouched -- its epilogue already adds `vec[D + n] = sum_c W_nc beta_c` and a projection bias would be
`vec[D + n] += b_n` in `_h100_pack.fold_into`, but its widths (D256 / D384 / D512) are not AlphaFold 2's, and its backward would still
need the `sum_t dp_t` reduction `lnpart_sum_kernel` is.

The biased tiles exist for the table's own defaults at (128, 128): K1 `(6, 32, 8, 2)` l2 with and without a token mask, K3
`(3, 64, 8, 1)` (N <= 1536) and `(2, 64, 8, 1)`; and at (64, 64): K1 `(6, 32, 4, 1)` l2 (N <= 1536) and `(3, 64, 4, 1)` above, each
with and without a mask, K3 `(2, 64, 4, 2)` (N <= 400) and `(2, 64, 4, 1)` above. A biased call therefore takes the deterministic
`lookup`, not the pretuned cell -- those cells ranked the bias-free kernels. (Measured: that choice costs nothing. The bias-free module runs 0.0692 ms at L215 through
the pretuned `choose` and 0.0691 ms pinned to the same table default, so the whole gap below is the constants, not the tile.)

#### D64, the template pair stack: a second training family (`h100_uni_d64_b200gate`)

Single-direction D64 training is **not** `h100_single` at another width -- it is the B200-style gate-gradient family: the packaged K1
front, `save_k3_d64.cu`, then B1 (output side), two contractions, B2 (front recompute) and a fixed-order `finish`. So the D64 bias is
three more `_c1` members, and two of them cost nothing in the tile loop:

- **K1.** The same packaged `_c1` kernel the biased inference takes, at (64, 64): `h100_uni_d64_b200gate._front` already asks
  `lookup("sm_90a", 64, 64, "b", N)` for its tile, so the biased training front *is* the biased inference front.
- **save-K3** (`save_k3_d64.cu`, a width-parameterised copy of `output/save_k3.cu`): the same two `__ldg` of the output constants on
  the fp32 accumulators before the bf16 rounding the saved planes carry.
- **B1** (`uni_bwd_wg.cu`, `uni64_b1w_b7gate_c1`): **no inner-loop change at all.** The kernel already stages one fp32 constant per
  output channel -- `pb[o] = (Wp bo)[o]` and `gb[o] = (Wg bi)[o] / 2`, the LayerNorm offsets folded through the weights -- and
  `p = nhat Wp'^T + pb`, `g / 2 = xhat Wg'^T + gb` are exactly the preactivations AlphaFold 2's two output constants belong to. The
  `_c1` member adds `b_o` to `pb` and `b_og` to `gb` once per CTA, 64 fp32 adds in the prologue, and nothing else moves: even the
  output-LN backward's `pacc - pb` still recovers `nhat Wp'^T`. Its gradients are `dpsum` / `dglsum`, two `[64]` column sums the
  kernel **already** reduces (for `dbo` / `dbi`, through one `m64n8k16` against a resident ones tile); the `_c1` member writes those
  raw sums past its partial slot (8320 -> 8448 floats).
- **B2** (`uni64_b2w_*_c1`): the front has no such constant to fold into -- its preactivations are `xn W1^T` with the LayerNorm
  affine applied to `xn` -- so the `_c1` member stages the four constants as one `[256]` fp32 vector in the **permuted, gate-halved**
  order the kernel already gives W1 itself (`unperm`, gate rows halved for `tanh(g / 2)`), reads this lane's two gate and two
  projection values per half chunk from shared, and adds them to the recomputed accumulators. For the gradients it borrows B1's idea:
  one extra `m64n8k16` per weight block against a resident `[8][64]` ones tile turns the bf16 scratch `dpre` the `dW1` contraction
  already holds into its column sums, and they leave through the partial with the **same** `0.5` the `dW1` gate rows take (the
  scratch's gate columns carry 2x the gradient, by the family's own convention). The ones tile and the `[256]` constants sit **past**
  `b2::SMEM` (170560 -> 173056 B, still one CTA per SM), so no existing offset moves and the bias-free launch asks for no extra byte.
- **finish**: `uni64_finw_b7gate_c1` reduces the two longer partials and writes the six bias gradients; the front's four come out
  still packed and `h100_single.af2_unpack_front_bias` (width-generic) splits them.

The biased D64 training call takes **B = 1**: its preparation builds the fp32 pair mask from one sample's tokens. Every AlphaFold 2
caller of that width is B = 1; a larger batch keeps the pytorch reference.

**What it is worth at D64.** CUDA-graph replay against AlphaFold 2's own jitted XLA at bf16, the template pair stack's
`triangle_multiplication_outgoing` / `incoming` (`num_intermediate_channel` 64), one sample, forward and forward + backward:

| L | direction | AF2 / XLA bf16 | engine BEFORE (the pytorch reference) | engine NOW (`_c1`) | bias-free D64 kernel |
|---|---|---|---|---|---|
| 215 | outgoing | 0.235 / 0.653 ms | 0.371 (0.63x) / 1.455 (0.45x) | **0.042 (5.6x) / 0.212 (3.1x)** | 0.038 / 0.189 |
| 215 | incoming | 0.159 / 0.478 ms | 0.372 (0.43x) / 1.454 (0.33x) | **0.042 (3.8x) / 0.212 (2.3x)** | 0.038 / 0.188 |
| 256 | outgoing | 0.287 / 0.729 ms | 0.470 (0.61x) / 1.942 (0.38x) | **0.046 (6.3x) / 0.160 (4.6x)** | 0.043 / 0.136 |
| 256 | incoming | 0.189 / 0.534 ms | 0.470 (0.40x) / 1.939 (0.28x) | **0.046 (4.1x) / 0.159 (3.4x)** | 0.044 / 0.135 |

So at this width the engine was **slower than AlphaFold 2 itself** on both passes, and is now 3.8-6.3x on the forward and 2.3-4.6x on
the forward + backward. The constants cost 5.5-10.7 % of the forward and 12.3-17.9 % of the forward + backward against the bias-free
kernel of the same shape -- a larger share than at D128, because at D64 the kernels are small enough that a per-CTA prologue and
B2's extra `m64n8k16` per block are a visible fraction.

#### The update without the residual: `forward(..., residual=False)` and the `_c1u` members (2026-12-14)

An AlphaFold 2 trunk's pair activations are a **residual stream**. A block that writes `bf16(pair + update)` resolves the update only
to `ulp(|pair|)`, so over the 48 evoformer blocks a small update is quantised against a large carrier: wiring the engine's bf16 pair
kernels into the PyTorch AlphaFold 2 port drops the design gradient `d(pLDDT)/d(sequence)` from cosine **0.99788 to 0.837** against
the JAX reference, where JAX against itself at the other matmul precision is 0.98820. It is not the kernels -- each is at or below its
own bf16 reference, and on the engine's `pytorch` backend the connected gradient is the port's to 12 digits -- it is the rounding of
the sum.

`TriangleMultiplicationAF2.forward(pair, mask, dropout_p, residual=False)` returns the **update** instead, so a caller can keep the
stream in fp32 and add there. The update comes out of K3's own fp32 accumulator with the output bias on it, rounded **once, to its
own magnitude**. The route is the same at every width and on every path; only the final member changes:

| path | residual member | update-only member |
|---|---|---|
| inference, both widths | `tmn_k3_..._c1` (`TMN_K3C`) | `tmn_k3_..._c1_u` (`TMN_K3CU`): the existing `UPD` parameter of `k3_body` |
| D128 training forward | `save_k3_c1` (`output/save_k3.cu`) | `save_k3_c1u` (`NORESID`) |
| D64 training forward | `save_k3_c1` (`d64_train/save_k3_d64.cu`) | `save_k3_c1u` (`NORESID`) |
| D128 backward `dx` | `b7_joint_c1` | `b7_joint_c1u` (`NORES`: the identity term dropped) |
| D64 backward `dx` | `uni64_b2w_*_c1` | `uni64_b2w_*_c1u` (`NORES`) |

**Why the training forwards do not take `UPD`.** `infer_k3_body` has an update-only parameter already, but the save-K3's bulk-store
training epilogue asserts `!UPD` (`static_assert(K3ST && MW_FUSED && !UPD, ...)`) -- it is the store path the saved activations need --
and `UPD` also changes the z-chunk release schedule, which the producer's barriers are built around. So the update-only member takes a
flag of its own, `NORESID`, which drops **only the residual read**: `zr` stays the zero it is initialised to, `residual_bf16x2(0, ov)`
is `ov`, and every barrier, every save and the whole release schedule are the residual path's, instruction for instruction.

**The backward.** With `residual=False` the module's output IS the update, so `dx` is the update's own gradient: the identity term --
B7's `+ res` on the dx store, B2's `dy` addend in `fmaf(rs, ..., dy)` -- belongs to the caller's own add and is compiled out. B1, the
contractions and the finish are the same members either way, and so is every **parameter** gradient: the residual touches `dx` alone
(checked, `torch.equal`, both widths).

**Never a silent fallback.** `_h100_infer_kernel.k3` already fell back to the residual kernel when a unit carried no `_u` member --
harmless for its other callers, whose output is the same number either way, and a defect here: the caller would believe it held the
update and add the residual a second time. `require_update=True` (set by `h100_inference.inference_update` alone) makes that case
raise.

**What it buys, measured** (`af2engine/scripts/r11_carrier.py`, L256, rms of the update against an fp64 reference; "recovered" is what a
caller without the flag can do, `(pair + update) - pair` differenced in fp32; LayerNorm is scale-invariant, so the carrier moves and
the update does not):

| carrier | D128 direct | D128 recovered | ratio | D64 direct | D64 recovered | ratio |
|---|---|---|---|---|---|---|
| 1 | 0.00403 | 0.00537 | 1.33x | 0.00451 | 0.00603 | 1.34x |
| 4 | 0.00402 | 0.01250 | 3.11x | 0.00451 | 0.01451 | 3.22x |
| **17.7** (the design path's incoming median) | 0.00403 | 0.05133 | **12.75x** | 0.00451 | 0.06010 | **13.33x** |
| **20.4** (its outgoing median) | 0.00402 | 0.05894 | **14.64x** | 0.00450 | 0.06906 | **15.33x** |
| 64 | 0.00402 | 0.17924 | 44.6x | 0.00451 | 0.20967 | 46.5x |
| 256 | 0.00402 | 0.53906 | 134x | 0.00451 | 0.59410 | 132x |
| 4096 | 0.00402 | 0.96648 | 240x | 0.00451 | 0.97223 | 215x |

The direct form is **flat** -- 0.0040 at D128, 0.0045 at D64, the kernel's own bf16 floor, whatever the carrier -- while the recovered
form degrades in proportion to it, until at carrier 4096 the recovered update is noise (rms 0.97 of the signal itself). Both
directions agree to the third digit. The honest headline is the middle of that table: at the carrier the AlphaFold 2 trunk actually
runs, the update is resolved about **13-15x** better, and the ratio is bounded below by the kernel's own error, not by the flag.

**`residual=True` is unchanged**, down to the SASS. Every member the residual path takes is a different instantiation in the same
cubin, and that was proved without a GPU: `af2engine/scripts/r10_sass.py` compiles HEAD's version and the new version of each touched
source with the flags its own builder passes, and `cuobjdump -sass` them -- `single_b7/joint.cu`, `single_output/kernel.cu`,
`output/save_k3.cu`, `d64_train/save_k3_d64.cu`, `d64_train/uni_bwd_wg.cu` (both its builds) and the packaged (128, 128) and (64, 64)
units: **every pre-existing kernel byte-identical**, with exactly the new `_c1u` member added (two per inference unit). That check is
what caught the `UPD` static assertion above, before any of it reached a GPU or another agent's job.

**Checked at D64** (`tests/gpu/test_trimul_af2_bias_h100.py`, both directions, L256 `train` and L215 `train_padded`): with every bias
exactly zero the `_c1` kernels reproduce the bias-free D64 kernels BIT FOR BIT -- the inference output, the training output, the input
gradient and all ten shared parameter gradients (`torch.equal`, 4 cells x 13 comparisons). Against an fp64 gold with the RELEASED
AlphaFold-Multimer v3 **template-pair-stack** parameters, the forward and every one of the seventeen gradients land at rms
0.0014-0.0132, against 0.0022-0.0140 for the class's own bf16 pytorch statements -- the constant lands on the fp32 accumulator here
too.

**What the constants cost, and where they are read from.** First written as one `__ldg` per value per weight block, the bias cost
24 % of the K1 + K3 forward (L215 0.0859 vs the bias-free 0.0691 ms). K1, K3 and B1 now stage their vectors in shared memory once per
CTA, **past** the configuration's own `::SMEM` -- the host adds the bytes for a `_c1` launch and for nothing else (`k1_smem` /
`k3_smem` / `h100_single_output.SMEM_BIAS`), so no existing offset moves, no bias-free launch asks for a byte more, and the arithmetic
is unchanged (the accuracy table below is identical before and after). That leaves:

| L | TriMul (graph) | forward | forward + backward |
|---|---|---|---|
| 215 | AlphaFold 2 bias (`_c1`) | 0.0733 ms | 0.472 ms |
| 215 | bias-free kernel, same shape | 0.0693 ms (+5.8 %) | 0.435 ms (+8.6 %) |
| 215 | the class's own bf16 statements | 0.568 ms | 2.360 ms |
| 256 | AlphaFold 2 bias (`_c1`) | 0.0822 ms | 0.380 ms |
| 256 | bias-free kernel, same shape | 0.0767 ms (+7.2 %) | 0.343 ms (+10.8 %) |

**Against AlphaFold-Multimer's own jitted XLA at bf16** (what BindCraft runs; CUDA-graph replay against jit, one sample, one
evoformer iteration's pair operations = 2 TriMul + 2 TriAttn + 1 Transition, the transition still the pytorch reference):

| | AF2 / XLA bf16 | engine before (TriMul = reference) | engine with the bias kernels |
|---|---|---|---|
| L215 forward | 2.123 ms | 1.597 ms (1.32x) | **0.605 ms (3.51x)** |
| L215 forward + backward | 5.460 ms | 6.975 ms (0.78x) | **3.198 ms (1.71x)** |
| L256 forward | 2.143 ms | - | **0.615 ms (3.49x)** |
| L256 forward + backward | 5.984 ms | - | **3.135 ms (1.91x)** |

The triangle multiplication alone at L215 goes 0.412 -> 0.0733 ms forward (5.6x XLA) and 1.061 -> 0.472 ms forward+backward (2.25x).

**Accuracy** with the RELEASED AlphaFold-Multimer v3 parameters against an fp64 gold, both directions, L256 (`train`) and L215
(`train_padded`): the forward and every gradient -- the input, the six weights, the four LayerNorm affine tensors and the six biases --
land at rms 0.0026-0.0091, closer to fp64 than the class's own bf16 pytorch statements (0.0031-0.0133) on nearly every quantity.

The `(pair.shape[-1] > 128 and pair.shape[1] > 1024)` line of `_serves_one` is **not** a cap on D256 training: `_serves_one` returns
through `_b200style_serves` before reaching it at D256 / D384 / D512, so those widths train at every multiple of 128 up to
`MAX_TRAINING_LENGTH` (measured: D256 grad at L 1152 and L 1280 both route `train`). The line only binds a D256+ module that the port
refuses for another reason.

### Packaged K1 / K3 (inference, D64 / D128, single D256 at short L)

`h100_inference.py`, `_h100_infer_kernel.py`, `inference/tmn_kernels.cuh`: one kernel family parameterised over C_Z x C_H in
{64, 128, 256, 384}^2, derived from Anthropic's `trimul_tx` 1.2. Persistent CTAs of three warpgroups: WG0 producer (TMA bulk loads
into 128B-swizzled shared memory, mbarrier rings), WG1 / WG2 consumers (ldmatrix -> LN in registers -> wgmma m64n64k16 with A from
registers and the weight chunk from shared memory -> fused epilogue, one weight block ahead).

- K1: `ab[ch, i, j] = bf16(sigmoid(LN_in(z) Wg[ch]) (LN_in(z) Wp[ch]) mask)`, written channel-major into planes `[2 C_H][Np][Np]`
  (zero pad to a multiple of 16) so the contraction is one strided-batched GEMM. The pair mask is formed in-kernel from the
  token mask (`m[i] & m[j]`); no `[L, L]` mask tensor.
- Contraction: cuBLAS bmm per channel with no workspace (`_h100_bmm.py`: avoids the stream-K semaphore memset node).
- K3: `out = z + cvt(sigmoid(LN_in(z) Wog^T) o (LN_out(X) Wo^T))`, X = the contraction planes.
- Launch plans (K1Params / K3Params blocks with tensor maps) are cached per weight set (`PLAN_SETS = 256`); kernels are launched
  through the CUDA driver (`_h100_driver.py`, `_h100_launch.py`).

### D128 bidirectional training (`h100_training.py`)

Forward: K1 front, contraction, K3 with saves. Saved: x_n, left / right planes, t, LN_out statistics, packed weights. Backward:
fused B1 (built per length, `b1/configs.json`; a `B1_BATCHED` build for B > 1, `MASTER_FP32` for fp32 master gradients), four
cuBLAS contractions for the plane gradients, and B7 (`b7_384` source at L384, `b7_768` elsewhere), which recomputes the input LN
and the projections and produces the input gradient and weight partials. The bidirectional D128 path takes the token mask; the
other training paths read a bf16 pair mask built once per call.

### D128 single direction (`h100_single.py`)

Saved: x_n, left / right, t, packed weights. The projections / gates and the output LN are recomputed on chip in the backward:
K3 + B1 derivatives (`single_output`), then a producer-consumer B7 port (`single_b7`). Per-length tiles in `single_output/selection.json`.

B1 (`single_output/kernel.cu`, kernel `single_b1`): a CTA owns 64-token tiles (132 CTAs, 1 per SM) and runs six phases per tile one after the other (input LN recompute,
gate / projection `wgmma`, gate epilogue, dW and dn `wgmma`, output-LN backward, TMA stores). Removal ablation (L768, B1; all other phases kept; times
are the whole kernel, baseline 0.862 ms): no loads after the first tile 0.884x, no LN recompute 0.860x, no gate epilogue 0.730x, no `wgmma` 0.769x, no
LN backward 0.810x, no stores 0.934x: the phases add up (sum of the removals 104 %), so the kernel is serialisation, not one resource. Changes that keep
every per-element operation and every accumulation order (bit-identical on y, dx and all parameter gradients, `tests/gpu/test_trimul_single_train_b1.py`):
the next tile's xn / tri / dy are TMA-prefetched into a second shared-memory set (smem 181248 -> 230400 B; 0.93x), the gate epilogue and the dn stores
move two adjacent columns per 32-bit shared access and per dropout-scale load (`B1_VEC`; 0.79x with the prefetch), and each warp takes two LN rows
(r, r + 8) per pass with the shuffle reductions interleaved (`B1_LNI` = 2, accumulation order of dgamma / dbeta unchanged; 0.71x). Rejected: dropout scales
held in registers (the kernel already spills at 255 registers: 1.16x slower), LN gamma / beta in registers (no change), four interleaved rows (0.725x vs 0.714x
for two). `single_b7` builds, loads and checks the cooperative-launch occupancy once per process (`_build`): the repeated `T.compile` source / header hashing
and occupancy query cost ~0.7 ms of host time per backward in eager training.
Also bit-identical (2.5.10): `B1_PK` (default on) rounds the gate / projection pairs with one `cvt.rn.bf16x2` and multiplies dy by the dropout scale as
bf16x2 (the product of two bf16 is exact in fp32, so one rounding as before; `single_b1` 0.95x at L768); `single_b7` frees the plane staging buffers once
the bulk stores have read them (`B7_EARLY_FREE`, as the bidirectional B7) and stages the dx tile in the dg buffer, releasing it before the dx store.
Module forward + backward vs 2.5.9 (eager, interleaved in one process, master weights, B1): L256 / 384 1.00x (host-bound), L512 0.98 / 0.99x, L768 0.91x
(outgoing / incoming).

### D64 (`h100_d64_b200gate.py`, `h100_uni_d64_b200gate.py`)

B200-style gate-gradient placement: B1 stores bf16 dGout, B7 accumulates `dGout Wg` with the input-projection gradient in fp32.
K3 with saves (`save_k3_d64.cu`), B1 / B2 / finish (`d64_bwd_wg.cu`, `uni_bwd_wg.cu`). A single-direction module with hidden 128
runs the bidirectional kernels with the one-direction contraction (`_triangle`, `_contraction_grads`, `direction` 1 / 2).

### B200-style port (D256 / D384 / D512, `h100_b200style.py`)

K1 writes the gated planes and LN_in statistics; the folded K3 writes y, projection, gate and LN_out statistics. Neither the
normalised rows nor the front preactivations survive the forward (D512 additionally keeps the normalised input). The backward uses
the B200 folding identities and recomputes the front preactivations in a wgmma K1 epilogue; the auxiliary backward kernels
(`b200_sources/wide_bwd.cu`: gate, LN_out, column sums, LN_in) are plain CUDA shared with B200. Contraction: B200's for both
directions, `_h100_bmm.contract` (measured cuBLASLt configuration) for one direction. Saved: planes `[2h, rows, n]`, t, LN
statistics, LN-affine folds, and per-token tensors (plus one more at D512).

Row-padded K3 (inference, one direction, any L; D64 / D128 from `ROWPAD_FROM`, D256 / D384 where L % 128 != 0): built with the k3.cu pipeline macros
`K3_XSPF` (weight / operand prefetch across tiles), `K3_XEARLY` (residual read early), `K3_DESC` (TMA descriptor prefetch) and `K3_EPI2` (two-stage
epilogue) at D64 / D128 (`h100_b200style.K3_EXTRA`; D256 / D384 build the plain K3, slower with them). Each macro keeps the instruction order of every
accumulation: the output is bit-identical to the plain K3 (`tests/gpu/test_trimul_h100_k3_pipe.py`, real Protenix / Boltz-2 / AF3 dumps). Measured on the
module (warm, CUDA events, 2026-11-15): D64 L1024-2048 +2.4..3.3 %, D128 L768-1024 +2.5..2.9 %, D128 L1536-2048 within noise (K3 alone 1.04-1.13x). `backend_versions["cuda:h100_sm90"]` +1 on the three TriMul classes.

### Wide inference (`h100_wide_inference.py`, `h100_uni_wide_inference.py`)

Bidirectional: K1 (the native K1 extended to H = 2D) writes the packed planes and per-token LN_in statistics (at D512 a separate
input LN writes them), two cuBLAS contractions, and a streamed-operand K3 (`output_stream.cu`) that reads t channel-major with both
LayerNorms folded into its weights. Single D512: LN_in, K1, one contraction, the gate GEMM on cuBLAS (`g = bf16(xn Wg^T)`), and K3
(`uni_wide/output.cu`) with LN_out folded into the weight (`Wp' = bf16(gamma o Wp)`, `P = rs (t Wp'^T - mu u) + v`) and the
epilogue `x + bf16(P) sigmoid(g)`. Schedules: `wide_forward/selection.json`, `uni_wide/selection.json`.

### Wide training (`h100_wide_training.py`, `h100_uni_wide_training.py`)

Frozen sources under `wide_train/`; dense GEMMs on cuBLASLt with explicit algorithms (`lt_selection.json`; an entry is one
`[heuristic index, algo words]` or a list of them, one per cuBLASLt generation: the words recorded with 12.8.4 first, then 12.9.1; word 4 is
runtime metadata and is not compared; the first candidate the runtime offers wins, else the first heuristic with a one-time warning). With
cuBLASLt 12.9.1 the 12.8.4 words of the `dwg` / `dwp` entries of cells 256-384, 256-768, 384-768 and 512-384 were no longer offered (word 6
changed), so 3.0.0 ran the first heuristic there (warning). The 12.9.1 candidates are the fastest offered heuristics whose gradient is
BIT-EQUAL to the first heuristic's, checked in situ on the module's gradients (a GEMM-level equality on stale operands is not enough: split
orders differ): 256-384 dwg the first heuristic itself (no bit-equal alternative: idx 1-7 differ in fp32 summation order), 256-768 dwg idx 5
208.7 vs 234.2 us, 256-768 dwp idx 4 298.7 vs 395.9 us, 384-768 dwg idx 1 307.6 vs 322.5 us, 512-384 dwg the first heuristic itself. All
gradients stay bit-identical to 3.0.0; step time D256 L768 11.20 -> about 11.1 ms, D256 L384 / D384 / D512 unchanged. Single direction:
weight pack -> front (`front_pre_d384.cu`, or at D512 `ln_in_d512.cu` + `front_pre_ss.cu` with wgmma A / B from shared memory;
LN_in + gated projections, saves x_n and channel-major preactivations) -> contraction -> `forward_norm_d384.cu` (LN_out) ->
projection and gate GEMMs -> `output_dense.cu` (gate, dropout, residual). Backward: `gate.cu` -> dn GEMM -> `output_ln_*.cu` ->
`contract_gp_*.cu` (`GP_DIR`; dl / dr never materialised, the epilogue writes the preactivation gradients) -> weight GEMMs -> dX
GEMM -> `input_ln_*.cu` (input LN + residual). Each call owns its buffers (no cached activations or weight packs).
Single D512 (2.5.10): the output-LN backward runs `output_ln_uni_pf.cu` (`_LN_PF`): the same grid and per-CTA row order as `output_ln_d512_l384.cu`, with
the next row tile's TMA loads in flight in a second shared-memory set; bit-identical y, dx and all gradients
(`tests/gpu/test_trimul_uni_wide_ln_prefetch.py`). Module forward + backward vs 2.5.9 (eager, interleaved, B1): L384 0.99 / 1.00x, L768 0.98x.

#### CUDA-graph device time of the bidirectional route (2026-11-16, branch `bidir-k3gap`)

One floor method: per stage max(byte floor at 3.05 TB/s over every HBM read and write of the stage, tensor floor at 748 TF). Per pair token (M = L^2), hidden channels h (bidirectional D128: h = 256, hidden-twice single direction: 256, single direction hidden 128: 128): K1 reads 2 D B and writes 4 h B (planes), flops 8 M D h; the contractions read 4 h B and write 2 h B per token (two bmm of h / 2 channels) at 2 L M h flops; K3 reads 2 h B (tri) + 2 D B (z) and writes 2 D B, flops 2 M h D + 2 M D D. Single-shot graph replay, D128, h = 256 (same bytes in all three rows):

| L | route | K1 / floor | contractions | K3 | module / floor-sum |
|---|---|---|---|---|---|
| 1024 | bidirectional packaged (default) | 0.556 / 0.440 = 79 % | 0.779 / 0.735 = 94 % (two 256x128 launches) | 0.409 / 0.352 = 86 % | 1.756 -> 87 % |
| 1024 | single direction, hidden 256, packaged K1 / K3 | 0.556 = 79 % | 0.743 = 99 % (one 128x128 launch) | 0.411 = 86 % | 1.727 -> 88 % |
| 1024 | port K1 + port K3 at h = 256 | 0.588 = 75 % | (single) | 0.375 = 94 % | |
| 2048 | bidirectional packaged | 2.350 = 75 % | 5.755 = 102 % | 1.763 = 80 % | 87 % |
| 2048 | port K1 + port K3 at h = 256 | 2.448 = 72 % | | 1.530 = 92 % | |

The gap to the single-direction 88 % K3 is real and is the K3 itself: the packaged `tmn_k3_z128_h256` (LN_out and LN_in as register passes, 32-channel output blocks) runs 80-86 % of its floor at the bidirectional byte volume, the B200-style port K3 at the same volume (LayerNorms folded into the weights, LN_in statistics from K1) 92-94 %. K1 is the same ~75-79 % in both routes (packaged and port). Kernel-to-kernel gaps are zero or negative (PDL overlap -0.1 .. -0.5 us per boundary) at every length measured: no launch-tail gap exists to remove. Two streams for the two contractions inside the graph: 0.98-1.005 of serial (control +-0.5 %), 1.5-2 % only at D64 / D128 L <= 512 and lost again by the K3 PDL overlap: not shipped.

Shipped, bitwise equal to ec11768fc (212 module cases D64..D512, L17..2048, masks, B = 1 / 2, real activation dumps): the bidirectional contractions go through `_h100_bmm.contract` and the measured cuBLASLt table `_h100_bmm_lt_bidir.LT_BIDIR` (algorithm 66, no split-K, output equal to the default pick on every entry; 178 entries, lengths multiples of 16 from 144 to 2048 where the in-graph module replay showed <= 0.995 of the default in two processes). Module graph replay, D128 / D64, mean over L = 128..2048 step 32: 0.983 / 0.987 of the default (control 1.002), best lengths 0.88-0.95 (D128 L832 / 1408 / 1600). The table is passed by the bidirectional call only (`contract(..., table=LT_BIDIR)`): the single-direction D64 / D128 contractions (same plane counts) keep `LT_CONFIGS` and the default pick, unchanged (not measured with these entries; done for 2.5.13, below).

Single direction, the same two treatments (2.5.13 candidate, branch `cand/trimul-uni-tables`; bit-identical):

- Contraction table `_h100_bmm_lt_uni.LT_UNI`, passed by the single-direction D64 / D128 calls with hidden = D (`h100_inference` DIR 1 / 2, and
  the port's row-padded form from `ROWPAD_FROM` on: `h100_b200style._run_rowpad`; the halves of `_front_contract_halves` and the hidden-2D calls
  keep `LT_CONFIGS`). Keys (L, a transposed, planes = D B) for planes 64 (D64 B1), 128 (D128 B1, D64 B2) and 256 (D128 B2), L 128..2048 step
  16. Candidates: algorithm 66 configurations bitwise equal to the default `bmm` pick, the smallest worst-run ratio of two separate-process
  sweeps (planes 64 / 128: the 2.5.12 sweeps, same GEMM shapes; 256: new), <= 0.98 of the rc/2.5.13 pick; kept where the in-graph module
  replay (TriangleMultiplication, no mask, off / control / on interleaved, 15 rounds, two processes) measured <= 0.995 of the rc/2.5.13 pick
  for the key's own shape and <= 1.002 for D64 B2 on the shared planes-128 keys: 270 entries (planes 64: 101 of 162 candidates, 128: 92 of
  144, 256: 77 of 119; worst-run module ratio mean 0.968 / 0.962 / 0.965, best 0.80 / 0.79 / 0.75) plus the 14 planes-256 `LT_CONFIGS` entries
  (measured on D256) that no candidate beat, so a length not listed runs what rc/2.5.13 ran.
- Launch table: the 116 single-direction `trimul_fwd_sm90_cuda` cells without a mask (D64 / D128, hidden D and 2 D, DIR 1 / 2, B = 1 / 2;
  hidden D only at the lengths the packaged K1 / K3 serves) pretuned (`kernels/_pretune.py`), then re-ranked like the bidirectional cells
  (candidates: the pretuner's top 4, the kernel default, the MASK=1 entry; interleaved CUDA-graph A/B of the module forward, 9 rounds): every
  candidate bitwise equal to the default; best / default mean 0.985, L128 0.84-0.97 (the default's wide CTAs leave SMs idle), elsewhere
  0.98-1.00. A cell whose best was not >= 1 % faster than the default lists the default first (88 of 116; 28 cells change the tiles). A
  no-mask single-direction call reads these cells at its exact (B, L) only (`h100_inference._select_config`, `near=()`): the nearest
  cell's tiles measured up to 1.20x the module time of the length's own kernel default between the grid lengths (41 of 172 off-grid
  shapes > 1.01x, e.g. D64 / D128 L144 1.08-1.20x, D64 hidden 128 L1104 / 1296 1.10x), so every other no-mask call (other L, B > 2)
  keeps the kernel default as in rc/2.5.13. The bidirectional DIR 0 MASK=0 cells (2.5.12) are read the same way since 2.5.13 (the nearest
  cell measured 1.08 - 1.09x at D64 L912 / 1104, 1.06 - 1.07x at D128 L144 / 176; every cell is bitwise equal to the default, so the
  outputs are unchanged). Table version 6 -> 7.

Bitwise equal to rc/2.5.13 in separate processes (sha1, 237 cases: single direction D64..D512 inference L17..2048, masks, B = 1 / 2, hidden
D / 2 D; training D64..D512 y, dx and every parameter gradient; bidirectional D64..D256 inference). Module graph replay against rc/2.5.13 in one
process (61 inference cases, D64 / D128, hidden D / 2 D, both directions, L128..2048, B = 1 / 2, masks; rc/2.5.13 route by switching both
tables back; same-route control captured separately; cool = median of 6 rounds after 0.5 s idle, sustained = mean after a 1 s burn): mean
0.991 cool / 0.993 sustained (control 1.001 / 1.000); D128 L128 0.90-0.92, D64 L768 / 1024 0.97-0.98 (B = 2 L768 incoming 0.96), D128
incoming L768 0.97, D64 / D128 L1024-1536 0.98, D64 hidden 128 L2048 0.98; worst ui D64 L256 1.014 (control 1.011) and ui D64 L1536 1.015
cool / 0.986 sustained.

Port K3, the default since 2.5.12 (`h100_inference.PORT_K3`, `FOLDJET_ENGINE_TRIMUL_BIDIR_PORT_K3=0` switches it off; D128 inference, L >= 160): the packaged K1 in its save-statistics l2 form (planes unchanged), the contractions, the port K3 (`h100_b200style.rowpad_k3`). Not bit-identical (bf16 ulps). Error against an fp64 reference (same bf16 weights): rms 3.82e-3 against 4.12e-3 of the packaged K3 (-7.4 %) on random inputs at every length / mask / B = 2 case measured (36 cases), max error lower in 32 of 36 and higher in 4 (L160 tail, L300 tail, L384 none and ones: +3 .. +14 %), real activation inputs equal (output rounding bound: 6.83e-2 / 6.84e-2, 7.14e-2 / 7.14e-2, 1.289e-1 / 1.289e-1). Module graph replay on top of the table: K3 stage -8 % (L1024) .. -15 % (L2048), module 0.963 of the default (mean over L = 128..2048 step 32; 0.977 / 0.985 / 0.976 / 0.977 at L256 / 512 / 1024 / 2048 against the table-less route in a separate run). D64 measured no gain (its K3 is already the port's) and is not served; L < 160 loses the fold launch (2 us).

Engine accuracy standard (measure/accuracy.py, registry row 95 = D128, every length, eval + train, port K3 on vs off; 2026-11-16): no light changes (eval L128-768 GREEN with it on and off; training is not on the route: its records are the same, 10 GREEN and the 2 YELLOW gradients of before). Eval max error / tol 8e-3 off -> on: L256 4.65e-3 -> 4.28e-3, L384 4.83e-3 -> 4.94e-3, L512 4.65e-3 -> 4.94e-3, L640 4.94e-3 -> 4.58e-3, L768 5.03e-3 -> 4.76e-3 (L128: below the minimum length, same route). Rows of the other widths do not reach it (D128 only). `BidirectionalTriangleMultiplication.backend_versions["cuda:h100_sm90"]` 6.

### Bidirectional inference: route per width, what applies, %SOL (2026-11-16, branch `fp8/bidir-tm`; measured, default bf16 route)

Which kernels run (one sample, `BidirectionalTriangleMultiplication`, d_hidden = d_pair, eval, no dropout; kernel names from the profiler):

| d_pair | inference route | which of the single-direction improvements apply |
|---|---|---|
| 64 | packaged K1 `tmn_k1_z64_h128` -> two cuBLAS bmm (`nvjet_tst`, TNT / NTT on transposed views) -> packaged K3 `tmn_k3_z64_h128`, any L >= 16 | `K3_EXTRA` (2.5.9 K3 pipe flags): no, they exist only in `b200style/k3.cu`, which the one-direction row-padded form uses; the packaged K3 is a different kernel. Host transpose / stats / min-L / FP8 prebuild entries: no (FP8-only items; the bf16 bidirectional route has no host transpose: the second contraction is a transposed view) |
| 128 | packaged K1 `tmn_k1_z128_h256` -> two bmm -> packaged K3 `tmn_k3_z128_h256`, any L >= 16 | same; FP8 planes (new, opt-in): L >= 256 |
| 256 | B200-style port, direction 0: `mw_b200style_k1_direct` -> two bmm -> `mw_b200style_fold` -> `mw_b200style_k3_static` (token-flat), L % 128 == 0 (B = 1 at other L: the `cuda` backend refuses; B > 1: padded to 128) | `K3_EXTRA`: not applied by design (D256 / D384 build the plain K3, slower with the flags). FP8 planes (new, opt-in): L >= 1024 |
| 384 | the port at every L % 128 == 0 except (D384, L768): `h100_wide_inference` | none (no FP8 route) |
| 512 | the port except (D512, L384): `h100_wide_inference` (D512: separate input LN, `k1ss`, `k3reorder`) | none |

Training: D64 `h100_d64_b200gate`, D128 `h100_training`, D256 / D384 / D512 the port (B = 1 at L384 / 768: `h100_wide_training`); none of the FP8 / K3-pipe items applies (inference only).

Candidate "bidirectional D64 / D128 through the port's row-padded form (direction 0: direct K1 at h = 2 D, `K3_EXTRA` K3 over 2 D channels)": measured against the packaged route and REJECTED: 25-40 % of the output elements differ (max 3-6e-2, a few bf16 ulp: the folded LN_out of k3.cu is a different rounding order than the packaged K3's), so it is not bit-identical, and the module is slower except at D128 L1024 (graph replay, candidate / default): D64 L256 / 512 / 1024 / 2048 1.10 / 1.08 / 1.06 / 1.03, D128 1.04 / 1.01 / 0.97 / 1.00. The pipe flags are bit-identical to the plain K3 inside that candidate (0 differing elements at D64 / D128, 4 lengths) and give it 0.3-3 %. The packaged unit's own K3 experiment macro `TMN_K3_EARLYP=1` (identical bytes, 0 differing elements) measured (graph replay, EARLYP / default) D64 L256..2048 1.000 / 1.001 / 0.997 / 1.029, D128 0.996 / 0.998 / 1.000 / 1.012: no gain, not enabled.

%SOL of the default bf16 route (CUDA-graph replay of the module, profiler device time per kernel, same-callable control within 0.5 %; SOL = max(bytes / 3.05 TB/s, FLOPs / 748 TF cuBLAS bf16): K1 reads z, writes 8 D n^2 B of planes and 8 n^2 B of stats, 16 n^2 D^2 FLOPs; the two contractions 4 D n^3 FLOPs; K3 reads the tri planes 4 D n^2 B and z, stats, writes y, 6 n^2 D^2 FLOPs):

| D | L | K1 ms (%SOL) | contraction ms (%SOL) | K3 ms (%SOL) | graph ms | module %SOL |
|---|---|---|---|---|---|---|
| 64 | 512 / 1024 / 2048 | 0.069 (81) / 0.269 (83) / 1.224 (73) | 0.077 (85) / 0.409 (90) / 3.086 (95) | 0.056 (79) / 0.205 (87) / 0.809 (88) | 0.198 / 0.889 / 5.031 | 84 / 86 / 90 |
| 128 | 512 / 1024 / 2048 | 0.162 (69) / 0.624 (71) / 2.463 (72) | 0.150 (88) / 0.833 (88) / 6.043 (97) | 0.120 (74) / 0.460 (77) / 1.832 (77) | 0.413 / 2.011 / 11.02 | 80 / 76 / 82 |
| 256 | 512 / 1024 / 2048 | 0.411 (89) / 1.775 (83) / 6.779 (87) | 0.293 (90) / 1.779 (83) / 12.64 (93) | 0.252 (70) / 1.090 (65) / 4.202 (67) | 0.963 / 4.674 / 24.11 | 84 / 78 / 85 |
| 384 | 512 / 1024 / 2048 | 1.056 (78) / 4.227 (78) / 13.21 (100) | 0.429 (92) / 2.393 (92) / 18.22 (97) | 0.512 (61) / 2.027 (61) / 8.284 (60) | 2.041 / 8.991 / 44.75 | 75 / 75 / 80 |
| 512 | 512 / 1024 / 2048 | 1.989 (74) / 8.139 (72) / 33.80 (70) | 0.565 (94) / 3.271 (90) / 24.44 (96) | 0.897 (61) / 3.596 (61) / 14.52 (61) | 3.572 / 15.34 / 73.07 | 71 / 72 / 76 |

(L256 and L768, 1536 in `~/miniworld-engine-scratch/fp8/bidir/res/brk_base_*.jsonl`. The D384 L2048 K1 row at 100 % is 13.2 ms against a 13.2 ms tensor floor at 748 TF: the K1 of that cell runs at the cuBLAS-measured peak; the L1024 K1 78 %.) Removal ablations (graph replay with one stage launch removed, outputs wrong, `res/abld_*.jsonl`, marginal = base - ablated): D128 L1024 K1 0.55 / contraction 0.76 / K3 0.46 ms (kernel times 0.62 / 0.83 / 0.46); D256 L1024 1.75 / 1.90 / 1.31 (1.78 / 1.78 / 1.09); D64 L1024 0.31 / 0.39 / 0.23 (0.27 / 0.41 / 0.21). The stages are serial (marginals add up to the module time within 10 %); at L2048 the removal of K1 or of the contraction lets the other stage run on empty / stale planes and the power-bound GEMM runs faster (D128 L2048 marginal of the contraction 7.4 ms vs 6.0 ms kernel time): the L1024 marginals are the ones to read. These ablations establish the stage times, not what bounds a stage: no removal ablation of K1's or K3's internals (loads / stores / LN / gate) was run for the bidirectional kernels, so no bound is claimed for the sub-90 % rows.

### Batching, lengths, chunking

Every width takes B samples per launch (`MAX_BATCH_BY_WIDTH` = 48 at D64-D512): tokens b-major, K1 stacks the samples along its
slow token axis (`rows = B L`, each row reads its own sample's mask), the contraction batches over channels x B, everything after
it is token-flat and reads the row-dropout scale `[B L, D]` per sample. A call with more samples, or a working set above
`CHUNK_MEMORY_FRACTION = 0.85` of total device memory (bytes per pair token per channel: `_WORKING_SET_PER_CHANNEL`,
`_HELD_PER_CHANNEL`), runs in balanced chunks (`_plan`, a pure function of shapes, mode and total memory); training chunks are one
autograd node (`_Chunked`), plain or checkpointed, writing y / dx in place. Training: L % 128 == 0, 128 <= L <= 10240. Inference:
any L >= 16; B > 1 at L % 16 != 0 is padded on the host to 16 (D256+: 128) with masked pad tokens.

## Triton path

`trimul_inproj/triton/`, B = 1 per launch sequence (the module loops over samples, `_per_sample`):

- `input_ln_residual` (LN_in and the identity residual as one autograd function) -> `bidir_front_triton`
  (`trimul_gemm_gate_mmajor`: masked gated projections written channel-major; in training also the preactivations) ->
  cuBLAS bmm per channel (`contract.packed_forward` for both directions).
- Inference: `trimul_back_triton` (`trimul_outproj_layernorm_gemm_gate`: LN_out + projection GEMM + gate GEMM + product +
  residual in one kernel).
- Training (bf16): LN_out materialised (`layernorm_linear` te-style) -> `output_f567_train` (projection / gate GEMMs, dropout,
  residual; saves y, proj, gate). Backward: `gate_elem_bwd_ew` (`gated_projection_bwd_gate_dropres`), LN_out backward, the plane
  gradients on cuBLAS, `front_bwd_dW` (`trimul_bwd_gate_packed`: the gated-GEMM elementwise backward fused into the weight-gradient
  GEMM inputs), `input_dual_bwd` (the two input dgrad GEMMs fused), `trimul_input_ln_residual_bwd` (LN backward + residual gradient).
- The training path always carries a dropout scale (ones when p_drop is 0).

## Numerics

- Inference K1 / K3: fp32 LN statistics (two-pass, centred); LN output bf16; `gate * proj * mask` on fp32 accumulators -> bf16
  planes; contraction bf16 operands, fp32 accumulation, bf16 t; K3 LN_out in fp32 statistics, projection / gate on fp32
  accumulators.
- Parameters: projections fp32 (master) or bf16, cast to bf16 for the kernels; LN affine must be fp32. Training builds with
  `MASTER_FP32=1` return fp32 gradients for fp32 masters.
- No fp32 TriMul kernel exists (policy; `_trimul_cuda_route` refuses non-bf16 pairs).
- Determinism: the port's backward sums LN / gate partials with `atomicAdd` (`wide_bwd.cu`), so its gradients agree run to run only
  up to fp32 summation order.

## Launch configs

`kernels/trimul_inproj/configs/h100_sm90.json`:

- `trimul_fwd_sm90_cuda` (the packaged K1 / K3 tiles, read by `h100_inference._select_config` through `choose`): keys
  `bfloat16|B=1,CH,CZ,DIR,L,MASK=1` for (CZ, CH) = (64, 64), (64, 128), (128, 128), (128, 256), (256, 256), (384, 384), DIR 0 / 1 / 2,
  L 128-768; calls without a mask (`MASK=0`, B = 1 / 2): the bidirectional D64 / D128 cells (CZ / CH 64 / 128, 128 / 256, DIR 0,
  L128-2048; 2.5.12) and the single-direction D64 / D128 cells (64 / 64 L128-768, 128 / 128 L128-640, 64 / 128 and 128 / 256
  L128-2048, DIR 1 / 2; 2.5.13 candidate), ranked by a CUDA-graph A/B of the module forward, every entry bitwise equal to the kernel
  default; a missing key takes the nearest entry over (B, L) with the same CZ / CH / DIR / MASK, else the kernel default, except a
  call without a mask (single direction or bidirectional), which takes its exact (B, L) key or the kernel default.
- Triton: `trimul_outproj_layernorm_gemm_gate_triton`, `trimul_output_f567_train_triton`, `trimul_bwd_gate_packed_triton`,
  `trimul_input_ln_residual_bwd_triton`, `gated_projection_gate_dropres_triton`, `gated_projection_bwd_gate_dropres_triton`,
  `trimul_gemm_gate_mmajor_triton`, `trimul_input_dual_bwd_triton` (exact key lookup). `trimul_bwd_gate_packed_recompute_triton`
  has no entry and runs its default config.
- `kernels/tm1/configs`, `kernels/tm2/configs` hold tables for the unused tm1 / tm2 kernels.
- The other CUDA paths use family JSONs under `h100_sources/` (`b1/configs.json`, `single_output/selection.json`,
  `wide_forward/selection.json`, `uni_wide/selection.json`, `wide_train/lt_selection.json`) and hard-wired per-width tiles.

## Limits / unsupported calls

`cuda`: bf16 pair only; capability (9, 0) (capability (8, 0) goes to `_trimul_cuda_route_sm80`); square pair and bool `[B, L]` mask; LN eps 1e-5 and fp32 LN affine; d_hidden = d_pair,
or 2 d_pair in one direction at D64 / D128 (other hidden widths, and every width outside 64 / 128 / 256 / 384 / 512, are refused);
training lengths L % 128 == 0 up to 10240; D128 training only on a 132-SM device. `triton`: bf16 pair, `contract.hidden_refusal`.
`cueq` / `anthropic`: single direction only. `TriangleMultiplicationRF3` has no `cueq` backend
(the library op has no 1 / L); its `cuda` takes one sample's contract (`pair[:1]`) when the samples' masks may differ. Any refusal is a reason string (`BackendUnsupported`), never a fallback.

## Historical numbers

Historical (from the 2026-10-15 note, H100 80GB, compiled + manual CUDA graph, B = 1, fp32 masters, mask probability 0.1, L
128-1024, D 64-512; not re-measured under the current measurer): the CUDA path was the fastest of PyTorch, cuEquivariance and
NVIDIA's dtv1 Triton stack in all 240 cells, smallest ratio 1.10x (bidirectional D512 L128 training). From the 2026-10-21 note
(outgoing, hidden = 2 D, token mask 15 %, CUDA graph): 2.1-3.4x cuEquivariance in inference and 2.0-3.7x in training at D64 / D128,
B 1 / 4, L 128-768.

## History

The previous, longer notes (H100 TriMul, trimul_inproj, tm1 / tm2, the module, the Anthropic payload) were deleted; see git
history.

## Experimental: e4m3 planes between K1 and the contraction (opt-in, off by default)

`kernels/trimul_inproj/cuda/h100_b200style_fp8.py`, `_h100_fp8.py` (2026-11-14, branch `fp8-trimul-fwd`). Single direction, one sample, D128 / D256
(hidden = pair), bf16 inference, capability (9, 0). Nothing runs unless `h100_b200style_fp8.POLICY` (env `FOLDJET_ENGINE_TRIMUL_FP8`) is set, so every
default route (and every token / judge result) is unchanged.

- K1 (`h100_b200style_direct.front(qinv=...)`, `tmn_kernels.cuh` `TMN_K1_F8`): the n128 blocks (D128 takes the `(2, 64, 6, 1, 1, 6, 128)` tile in this mode),
  the projection weights prescaled per plane channel by a power of two, planes written as e4m3 bytes (saturating `cvt.rn.satfinite.e4m3x2`, byte
  exchange between neighbouring lanes, 64-byte rows, 64B-swizzled TMA store). Incoming: K1 reads the pair through a transposed tensor map, so the planes come out
  transposed (K-major) and the LN statistics are transposed afterwards.
- Contraction: cuBLASLt batched e4m3 GEMM (TN, bf16 out, no FAST_ACCUM: the tensor-core accumulator is promoted to fp32 periodically). Per-channel scales
  factor out of the contraction exactly (`t = sa sb sum_k qa qb`); scales are powers of two, so the rescale is exact in bf16.
- K3 (`k3.cu` `K3_CSCALE`): the scale `sa sb` is folded into the projection operand `Wpf` (host, exact) and weights the LN_out statistics.
- Scales: `dynamic` (exact amax of the bf16 planes, a bf16 K1 pre-pass: numerics only) or `calib` (first call of a module, 4x headroom, static afterwards).

### Selecting the FP8 routes (opt-in; every default route is bit-identical, 24 configs D64/D128/D256 checked against origin/main ac7b5f5d7)

| env (read at import) | effect |
|---|---|
| `FOLDJET_ENGINE_TRIMUL_FP8=calib` + `FOLDJET_ENGINE_TRIMUL_FP8_GUARD=lazy` | e4m3 planes (bf16-compute K1), cuBLASLt e4m3 contraction, static calibrated scales, lazy overflow guard (graph-capturable) |
| `FOLDJET_ENGINE_TRIMUL_FP8_FASTACC=1` | cuBLASLt fast accumulation of the e4m3 contraction: 1.07-1.08x of the contraction at L>=1024, module output moves by < 0.1 % of the update (the error of the route is unchanged to 4 digits on real Protenix dumps) |
| `FOLDJET_ENGINE_TRIMUL_FP8_K1=1` | the K1 projections themselves in e4m3 (EXPERIMENTAL: update error 6.9 % vs 3.8 % for planes only; FAILED the Protenix n=12 trunk-seed pLDDT criterion: never a default) |

D128 FP8 planes now use the three-warpgroup K1 tile `(3, 64, 6, 1, 1, 6, 128)` (24 KB ring slots; bf16 weights in z-chunk-sized slots, one `[64 k][128 rows]` TMA load per slot):
K1 0.84-0.90x of the two-warpgroup tile, planes bit-identical. D256 cannot take it (the ring would need 8 slots x 24 KB). D64 is not covered (the n128 ring K1 does not run at D64).
cuBLASLt heuristic candidates (8) and a neighbourhood sweep of tile / stages / cluster / swizzle around the top candidate (168 valid configs at D128 L2048) found nothing faster than the
default heuristic pick (1.29 PFLOPs = 65 % of the dense e4m3 peak), so the contraction algorithm is not a lever.

### FP8 planes: what changed on 2026-11-15 (`fp8/tm2`; numbers and the per-stage table in `docs/fp8.md`)

- Incoming: K1 reads the pair through the transposed map and now stores the LN_in statistics at the swapped pair token itself (`K1Params.stats_t`, a field in the padding after `rows`, read only in `TMN_K1_F8` builds), so K3 reads them directly: the host transpose of `xs` (4 host ops + one elementwise kernel, 3-14 us) is gone.
  The amax buffer is allocated once per module (it was a `torch.zeros(1)` per call through `setdefault`). Output bytes unchanged.
- Min-L gates (`MIN_L`, `FOLDJET_ENGINE_TRIMUL_FP8_MINL`): D128 out 144, D128 in 192, D256 out 224, D256 in 144, bidirectional D128 256, bidirectional D256 1024; below them the bf16 route runs unchanged.
- Bidirectional block (2026-11-16, `fp8/bidir-tm`): `h100_b200style_fp8.run(direction=0)` runs the two directions as two single-direction FP8 K1 + e4m3 contractions into one `tri` and one K3 over 2 d channels (`K3_CSCALE=1`); numbers and the audit of the default bidirectional routes in `docs/fp8.md` and "Bidirectional inference" above.
- Prebuild: the FP8 K1 tile(s) and the `K3_CSCALE` K3 (row form; D256 also the token-flat form) are in the sm90 plan (`kernels/trimul_inproj/cuda/__init__.py`); an FP8 forward against a prebuilt bundle and an empty JIT cache compiles nothing.
- Measured (graph replay, module, vs the 2.5.9 default): D128 -9 .. -25 % (L256 .. L2048), D256 -4 .. -16 %. The contraction is a serial stage (removing the cuBLAS call removes exactly its time); the K1 overflow guard costs < 1 % (K1 with the amax pointer removed);
  D256 is capped by Amdahl (contraction 30 % of the module, e4m3 1.47x of it) and its FP8 K1 is 2-6 % slower than the bf16 K1.

### FP8 planes at D64 / D384, bidirectional D64 / D384, B > 1 (3.0.0 exploration, branch `fp8x/trimul`, 2026-11-17; numbers in `docs/fp8.md`)

- K1 (`tmn_kernels.cuh`, `TMN_K1_F8` builds only): an e4m3 plane store for the n64 weight blocks (32 plane channels per block, accumulator groups
  q < 4 gate / q + 4 projection): the n128 form's byte exchange on four column groups, staged `[32 ch][64 tok]` (64-byte rows, 64B swizzle), one TMA
  store per block. `h100_b200style_direct.F8_CFG`: D64 takes the long D64 direct tile `(3, 64, 4, 1, 1)` (BJ 64: TMA stores), D384 the D384 direct
  tile of the bf16 route `(2, 64, 2, 6, 1)` (an n128 D384 ring does not fit shared memory). The n64 blocks take unhalved prescaled weights
  (`prescale(..., half=False)`: no `TMN_K1_FOLD`).
- K3: the route's existing `K3_CSCALE` K3; D384 at L % 128 == 0 takes the token-flat K3 (the D384 default tile), else the row form.
- `serves`: widths `WIDTHS = (64, 128, 256, 384, 512)`, 1-16 samples (`MAX_SAMPLES`; B > 1 runs `run_samples`, the one-sample route per sample into one
  output); gates in `MIN_L` (D64 512, D384 128, bidirectional D64 2048, bidirectional D384 1024).
- D512: served (branch `fp8c/if2-d512`, docs/fp8.md "IntelliFold2 D512: TriMul planes"): one direction, L % 128 == 0; K1 = the packed shared-resident `k1ssregtune.cu` built with `F8PLANES` (e4m3 plane store, transposed read for the incoming direction), K3 = `k3reorder.cu` with `K3_CSCALE=2`. Bidirectional D512 is not served.
- Default route: unchanged (the header code is under `TMN_K1_F8`; sha1 of the outputs against the base tree in `docs/fp8.md`).
