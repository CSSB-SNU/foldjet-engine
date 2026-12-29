# Triangle multiplicative update on H100 (sm90)

Scope: `TriangleMultiplication` (backends `pytorch`, `cuda`, `triton`, `cueq`, `anthropic`), `BidirectionalTriangleMultiplication`
(`pytorch`, `cuda`, `triton`) and `TriangleMultiplicationRF3` (`pytorch`, `cuda`, `triton`, `anthropic`: the contraction divided by the unmasked length is
folded into the left projection `W_a / n` for `cuda` / `triton` (one launch per sample when the masks differ), into `W_b / n` per
sample for `anthropic`) of `modules/triangle.py`. The requirement rows (`requirements/requirements_module.csv`) ask for L 64-768 in inference (every multiple of 64; eval rows with top length 1024+ also 832 / 960)
(odd multiples of 64 natively, no pad to the next 128) and for multiples of 128 in training, dtype `master` (bf16 activations, fp32 master parameters), modes `eval` and `train`, `p_drop=0.25`:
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

Names from `requirements/requirements_kernel.csv` (family `trimul_inproj`, 99 names, 6 of them the A100 `*_sm80` kernels); sources under
`kernels/trimul_inproj/cuda/h100_sources/` unless noted.

| kernels | role | what they do |
|---|---|---|
| `trimul_fwd_front_sm90`, `trimul_fwd_output_sm90`, `trimul_fwd_output_wide_sm90` | forward / forward_infer | packaged K1 / K3 unit (`inference/tmn_kernels.cuh`, `tmn_k3_wide.cuh`; `h100_inference.py`): K1 = LN_in + four gated projections into channel-major planes, K3 = LN_out + output projection + gate + residual |
| `trimul_output_saveact_sm90`, `trimul_b1_bwd_sm90`, `trimul_b1_reduce_bwd_sm90`, `trimul_b7_bwd_l384_sm90`, `trimul_b7_bwd_sm90` | forward_train / backward | D128 bidirectional training (`h100_training.py`): K3 with saves (`output/save_k3.cu`), fused B1 (`b1/b1_fused.cu`) and its reduce, B7 (`b7_384/joint.cu`, `b7_768/joint.cu`) |
| `trimul_single_prepare_sm90`, `trimul_single_front_sm90`, `trimul_single_output_drop_sm90`, `trimul_single_b1_bwd_sm90`, `trimul_single_reduce_bwd_sm90`, `trimul_single_b7_bwd_sm90` | forward_train / backward | D128 single direction (`h100_single.py`): weight preparation, K1 and K3 with dropout (`h100_single_forward.py`), on-chip B1 (`single_output/kernel.cu`), streamed producer-consumer B7 (`single_b7/joint.cu`) |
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
| D64 / D128, d_hidden = D | packaged K1 -> cuBLAS contraction -> K3, any L >= 16; single direction from L >= 1000 (D64) / 768 (D128) the port's row-padded form (`ROWPAD_FROM`) | bidirectional: `h100_d64_b200gate` (D64), `h100_training` (D128); single: `h100_uni_d64_b200gate` (D64), `h100_single` (D128); L % 64 == 0 up to 10240 (`LENGTH_GRANULE`) |
| D64 / D128, d_hidden = 2D, one direction | the bidirectional K1 / K3 unit with a one-direction contraction (`_hidden_twice`) | the bidirectional D64 / D128 kernels with `direction` 1 / 2 |
| D256 / D384 / D512 | the B200-style port at L % 64 == 0 (token-flat K1 / K3: the 64-token plane chunks never straddle a pair row; L^2 % 128 == 0), one-sample single direction at any other L through the any-L row form (D256 / D384, B = 1); B = 1 bidirectional (D384, L768) / (D512, L384): `h100_wide_inference`; B = 1 single D256 below L256: packaged K1 / K3 (`h100_uni_wide_inference` and the D384 L512 native-residual K1 / K3 are checked only after the port, which serves those shapes first) | the port, except B = 1 at L384 / 768: bidirectional `h100_wide_training`, single `h100_uni_wide_training` (`_legacy_native_faster`); B > 1 at those cells: per-sample preserved kernels up to `PER_SAMPLE_LEGACY_TRAINING[(D, L, bidir)]`, else the port |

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

Forward (`h100_single_forward.py`, 2026-12-28), three launches around the contraction: `single_prep` (bf16 casts of the fp32 masters, the K1 pack and the
K3 fold in one launch, one warp per matrix row); `mw_single_k1_save`, the inference K1 body that also saves x_n (the normalised rows return to the x
tile's shared memory and leave by TMA instead of 4-byte global stores; planes and x_n bit-identical to `h100_native.Front`; 192-token tiles, 128-token
ones where all tiles fit one wave, L128); and `mw_single_k3_drop`, the inference K3 with folded LayerNorm affines plus the dropout scale, whose rows a CTA
holds in registers while its token columns stay (`output_grid`: a CTA count that is a multiple of a pair row's tiles; loading the scale per element cost more
than the fold saved). The contraction takes the `LT_UNI` cuBLASLt table (L640 and L768). `h100_native.Front` and `h100_single_output.Output`, the former
K1 / K3, stay as the test reference (`tests/gpu/test_trimul_single_train_forward.py`).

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
Bank conflicts (2026-12-28, audit D3; `B1_LNCF`, default 3): ncu counted 49 % shared-memory bank conflicts in `single_b1` (9.4 M excess wavefronts of 19.4 M at L512), all of
them in the three LayerNorm passes that read / write the TMA-swizzled, transposed tri tile (row = channel, 128 B = 64 tokens): with lane = channel and ONE token per
access, the 32 rows share one granule position after the swizzle xor and cover 8 banks (4-way). The new passes keep the channels per lane (`c = lane + 32 m`, so the
dgamma / dbeta accumulators stay 4 + 4 registers) but read the token PAIR `(g + u) % 4` (g = lane / 8, u = step) as one 32-bit word: four lane groups hit four words of
the granule, the eight lanes of a group eight granules (32 distinct banks); the per-token sums are 4 lane terms, an 8-lane butterfly and an exchange over the four groups
(`red_slots`: the same fp32 sums in another order), the transposed dx write-back is one 32-bit store per pair. Excess wavefronts 9.4 M -> 0. A 16-channels-per-lane variant
(one token pair per lane group, 32 accumulators) ran as fast (258 vs 256 us) but needed 108-336 B of register spills at 255 registers (the allocation flips with unrelated edits) and was dropped. L512, B1, graph, flush_l2, standalone `single_b1` + reduce 291 -> 256 us (0.88x), `single_output` (forward) 370 -> 332 us; module TriangleMultiplication D128
train L256 / L512 0.966-0.970x; PairformerBlock L512 train graph 0.988x; other widths unchanged. Not bit-identical (summation order): the float64-gold errors of y, dx and
all parameter gradients equal the lane = channel passes' (`tests/gpu/test_trimul_single_b1_ln_conflicts.py`).
Role split (2026-12-28; `single_b1_split` in `b1_split.cuh`, the served B1; `SO.ROLE_SPLIT = False` selects the serial `single_b1`, kept as the bit-identity
reference). Ceiling probe on the serial kernel (L512, standalone with reduce, phases stubbed, 253 us): no LN backward 207, no stores 224, no `wgmma` of dW / dn
237, no gate / projection `wgmma` 244, neither LN pass 200, loads + stores only 172, loads only 125 us. The new kernel has 4 warpgroups per CTA and two tiles in flight:
warpgroups 0-1 (192 registers after `setmaxnreg`) run the input-LN recompute, all `wgmma` and the gate epilogue, warpgroups 2-3 (64 registers) the output-LN backward of
the previous tile. Five 16 KB buffers per tile are reused in place (dy -> dP, dropout scale -> gate logits -> dGate, xhat -> dn, tri -> dTri), the dropout scale
arrives by TMA, and the next input of a slot is requested as soon as its buffer is free. dW and dn run as three independent accumulators in one `wgmma` group. Every
per-element operation and accumulation order is unchanged: all outputs are bit-identical (`tests/gpu/test_trimul_single_b1_split.py`). `single_reduce` keeps 33 loads
in flight (same order; 25 -> 15 us with a cold L2). Tried and not kept, all bit-identical: one LN warpgroup (301-375 us: four warps cannot hide the LN latency); both LN
passes in the LN role (312 us against 303 for the serial kernel in the same job); a third tri buffer with the LN statistics in the LN role, and the xhat pass under the
gate `wgmma` (203 us, no gain); the dropout product in the LN role (within 1 %). Register spills decide the speed here, because little L1 is left beside 226 KB of
shared memory: one three-buffer build with 188 B of spills took 273 us, the same source with clock reads added (36 B of spills) 206 us. ncu on the three-buffer variant: IPC 2.2 (issue slots 55 % busy),
L1 throughput 73 %, 16 of 16 warps active, no excess shared wavefronts. Graph, flush_l2, ABBA against the previous build, median of 3 jobs: TriangleMultiplication D128 train L256 / 384 / 512 / 768 0.940 / 0.946 / 0.943 / 0.950x (incoming), 0.946 / 0.947 / 0.944 / 0.950x (outgoing);
PairformerBlock train 0.980 / 0.981 / 0.983 / 0.985x. Standalone B1 + reduce, L512, one job: 250 (serial kernel with the new reduce) -> 196 us.
Plane ring depth of `single_b7` (2026-12-28; `rings` of `single_output/selection.json`, 8 -> 12 rounds per group, the depth the bidirectional B7 already uses):
bit-identical (`tests/gpu/test_trimul_single_b7_ring_depth.py`). Graph replay, flushed L2, B1, fp32 masters, L256 / 384 / 512 / 768: standalone B7 0.93 / 0.92 / 0.92 /
0.92x; TriangleMultiplication D128 train 0.98 / 0.97 / 0.97 / 0.97x (both directions); PairformerBlock train 0.99x. Depth 10 is equal, 14 and 16 are slower than 12; the
depth must be even (rounds are published in pairs). Rejected, standalone B7 at L512 against depth 12: source / consumer loops rewritten for shorter compute phases 1.15x
(1.04x with the ring slot claimed first), and in those loops operand prefetch into L2 1.28-1.35x and TMA multicast of the operands 1.69x.
Audit D5 (`mw_b200style_k1_direct_bal`, pf_eval) re-measured, not a defect: the D128 K1 (`K1Cfg<128,128,false,6,32,8,2,1>`) has 128 registers and no spill (the 648 B
of the audit table are the 308 + 340 B of the Mol-1 `K1Cfg<448,224,...>` instance with the same entry name), and its 14 % "bank conflicts" have 0 excess wavefronts
(ncu "L1 Wavefronts Shared Excessive" = 0 on every instruction): they are the extra wavefronts of 128-bit `lds` / `stmatrix.x4` accesses and the wgmma operand reads.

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

#### Self-paced K1 / K3 of the D128 one-direction row-padded form (`h100_b200style_self.py`, 2026-12-28)

`mw_b200style_k1_self` (`b200style/k1self.cu`) and `mw_b200style_k3_self` (`b200style/k3self.cu`) replace `mw_b200style_k1_direct(_bal)` and
`mw_b200style_k3_static` in `h100_b200style._run_rowpad` at pair = hidden = 128 (switches `h100_b200style.SELF_K1`, `SELF_K3`); incoming L832 (the
transposed direct K1) and B > 1 past `SELF_BATCH_PAIRS` pairs keep the old pair of kernels. Bit-identical planes, LN statistics and y. Three warpgroups per CTA stream 64-token tiles independently (no producer
warpgroup, no shared tile), the weights are resident, the K1 stages its planes in the buffer its tile came in and stores them by TMA, the K3
loads x once (gate operand, residual, then y is written over it). Both launch with PDL: only the weights (K1) and the weights, LN statistics and x
tiles (K3) are read before `griddepcontrol.wait`. This is safe because the fold launch (an ordinary launch, remade when any weight of the call
changes) precedes the K1, and an ordinary launch, the contraction, precedes the K3. A caller of `rowpad_k3` that folds inside it gets no PDL.
The schedule follows an idea of colabfold-cuda's `tin90.cuh` (`docs/credits-colabfold-cuda.md`); no code taken.

Kernel times at L512 (outgoing, profiler): K1 105 -> 95 us, K3 87 -> 76 us; the contraction (77 us) is unchanged. Module graph replay (S1, flushed L2)
new / old: L64 0.93, L192 0.95, L256 0.96-0.97, L320 0.97-0.98, L384 0.98-0.99, L512 0.98-0.99, L640 0.99, L768 0.99-1.00;
B = 2 L64 0.88, L128 0.95, L192 0.95; B = 5 L64 0.89, L128 0.98, L192 0.98, L256 1.01-1.02 (gated off). L128 keeps the packaged
K1 / K3: the row-padded form with these kernels measured 1.00-1.02 of it. With all arithmetic stubbed the kernels are only 3-5 us faster at L384 / L512
(memory-bound); the contraction is at its DRAM floor.

##### Incoming direction through planes in the outgoing layout (`INCOMING_TRANSPOSED_SELF`, 2026-12-28)

At some lengths the cuBLAS TN form of the incoming contraction is slower than the NT form of the outgoing one on planes of the same size (128 planes,
flushed L2, contraction alone, us in / out: L896 282 / 262, L1152 560 / 519, L1216 908 / 630, L1408 1069 / 947; within ~2 % at L512, L576, L640, L768, L960, L1024, L1280,
L1344). At L320, 1152, 1216, 1408 and 1472 the self-paced K1 therefore reads the pair transposed (`K1S_TRANSPOSED`: the pair map's strides are
swapped, LN statistics stored at the swapped token), the planes come out as exact transposes and the contraction runs the NT form. y is bit-identical
(`tests/gpu/test_trimul_h100_self_paced.py`). The pair-layout build has the same SASS as before.
Module, new / old, separate processes: L320 0.993, L1152 0.992, L1216 0.961, L1408 0.960, L1472 0.988 (three jobs each, 114413 / 114441 / 114464; every job below 1).
Not switched: L896 (0.96-0.98 in some jobs, 1.005 in one), L1536 (0.96-0.97 beside other graphs in one process, 1.00 in separate processes), L1600-2048 (no consistent
gain); L256, 512, 640, 768, 960, 1024 and 1280 lose 1-3 % (the transposed read costs the K1 more than the contraction gains).

##### colabfold-cuda's contraction kernels (measured, not taken)

The plain fp32-accumulating forms of `ctr16pp.cuh` (`contractPPK`), `ctr400s.cuh` (`contract4sK`) and `tc8_90.cuh` (16-bit `contractRK`) @ 147b299c give bitwise the
planes product of `_h100_bmm.contract` and lose to it at every multiple of 64 from L128 to L1408 (best form / ours, flushed L2: 1.03-1.12 up to
L576, 1.09-1.22 above). They win only at L208, 272, 400 and 416 (0.94-0.99).

#### Mol-1 widths: pair = hidden = 448 / 320, inference only (`h100_b200style.INFER_WIDTHS`, 2026-12-14)

One direction, no grad (rows `mol1`, eval; L 128-2048, 2976, 3968). Same chain as D384 inference: the direct K1 (`K1Cfg<D, D>`, tile
`K1_DIRECT_INFER`), the one-direction contraction (`_h100_bmm.contract`, cuBLAS heuristic: no measured cuBLASLt entry at 320 / 448 channels),
the static K3 (`K3_INFER`). 448 = 7 x 64 and 320 = 5 x 64 are not multiples of a K3 column block: `h100_b200style_static.narrow_last_block`
patches the k3.cu build text for these widths only (existing K3 builds keep their text and keys) so the last column block is narrower
(448 = 256 + 192, 320 = 192 + 128): the consumer's column-block loop is unrolled and the last block issues the n = 192 / 128 wgmma; the producer
loads its weights with the full box (TMA zero-fills rows past D) and its residual boxes past D are zero-filled on load and dropped on store.
Any L: the row-padded K3 (one sample, L % 128 != 0); B > 1 at L % 128 != 0 pads to 128 (`_padded_inference`); planes past
`SPLIT_PLANES_BYTES` (L 2976 / 3968): K1 at h / 2 (tile `K1_DIRECT_INFER[(D, D // 2)]`). Training: see below (`serves` / `serves_single`
take them at L % 128 == 0 through the port only). Tiles measured on the module (CUDA graph, L512): K1 448 (2, 64, 4, 1, 1, 1, 128, 1) and 320 (2, 64, 6, 1, 1, 1, 128, 1): n128 weight blocks (the TMN_K1_FOLD tanh gate) streamed one 16 KB k chunk per slot, each slot released as soon as its MMA group retires (`TMN_K1_EARLY_REL`, a patched copy of tmn_kernels.cuh used only by these builds: `_headers_k1_release`), so a ring shorter than one block streams (448: n64 / 10 slots 1.03 ms, n128 / 4 slots 0.81 ms at L512); hidden halves n64 (2, 64, 10, 1, 1) / (2, 64, 2, 5, 1) (the D384 form
(SKCH = D / 64, two slots) does not fit beside the 112 KB z tile at 448), K3 448 (256, 3),
K3 320 (192, 4).

Per kernel at L512, B1 (profiler device time; bytes = the minimum DRAM traffic of the kernel's operands, TFLOP/s on dense bf16):

| D | K1 ms | K1 TFLOP/s | K1 GB/s | K3 ms | K3 TFLOP/s | K3 GB/s (x twice, tri, y) | contraction ms | module ms |
|---|---|---|---|---|---|---|---|---|
| 256 | 0.224 | 613 | 1800 | 0.178 | 386 | 2260 | 0.145 | 0.554 |
| 320 | 0.372 | 578 | 1350 | 0.274 | 391 | 2450 | 0.187 | 0.861 |
| 384 | 0.533 | 580 | 1130 | 0.336 | 460 | 2400 | 0.224 | 1.118 |
| 448 | 0.814 | 517 | 870 | 0.495 | 424 | 1900 | 0.268 | 1.582 |
| 512 | 1.053 (k1ss) | 522 | 760 | 0.600 | 458 | 1790 | 0.305 | 1.952 |

Module (all three kernels) 256 / 320 / 384 / 448 / 512: 433 / 424 / 484 / 475 / 493 TFLOP/s. The 448 K1 is the weakest stage: the n128 blocks
stream through a 4-slot ring (no shared memory for two whole weight blocks next to its 112 KB z tile; a fifth 16 KB slot misses by 640 B).

Training at 448 / 320 (2026-12-14; rows `mol1` train, L 128-768, one direction, `p_drop` 0.25 row dropout folded into K3 as at the other widths):
the forward with saves is the same direct K1 and the TMA-saving K3 (`k3d384_tmasave.cu` with `narrow_last_block`); the backward is the
port's generic chain: gate / LN_out backward (aux kernels at 320 / 448 in a unit of their own, `h100_b200style_aux._unit(ODD_WIDTHS)`; the
gate grid rounded to a multiple of D / 64 blocks), the cuBLAS GEMMs (dxn at 448 L256 / 512 / 640 on measured cuBLASLt heuristics,
`h100_b200style_gemm.SELECTION`), the backward K1 `k1wb` (tile `K1_BWD_INFER`, no normalised-input emission: `ln_apply` writes xn) and
the LN_in backward. Every gradient vs fp64 within the PyTorch bf16 error (worst tensor ratio 0.89-0.97 at L256 / 384). Step (forward +
backward, CUDA graph, B1) vs pytorch: 448 L256 / 384 / 512 / 640 / 768 2.17 / 4.56 / 8.06 / 13.1 / 18.8 ms (3.9 / 4.0 / 4.8 / 7.0 / 8.4x);
320 L256 / 512 / 768 1.31 / 4.59 / 10.1 ms (4.7 / 5.7 / 10.4x); for comparison D384 L512 5.41 ms, D256 L512 3.28 ms. Not ported to these
widths: the D384 backward K1 variants (normalised-input emission, dplane pipeline), so `ln_apply` runs (0.13 ms at 320 L512).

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

`cuda`: bf16 pair only; capability (9, 0) (capability (8, 0) goes to `_trimul_cuda_route_sm80`; it takes 320 / 448 one direction, bf16 inference and training, `sm80_wide.ODD_WIDTHS`); square pair and bool `[B, L]` mask; LN eps 1e-5 and fp32 LN affine; d_hidden = d_pair,
or 2 d_pair in one direction at D64 / D128 (other hidden widths, and every width outside 64 / 128 / 256 / 384 / 512, are refused; 320 / 448: one direction, the port only: inference any L, training L % 128 == 0);
training lengths L % 128 == 0 up to 10240; D128 training only on a 132-SM device. `triton`: bf16 pair, `contract.hidden_refusal`.
`cueq` / `anthropic`: single direction only. `TriangleMultiplicationRF3` has no `cueq` backend
(the library op has no 1 / L); its `cuda` takes one sample's contract (`pair[:1]`) when the samples' masks may differ. Any refusal is a reason string (`BackendUnsupported`), never a fallback.

## Wave-balanced K1 / K3 at the 64-multiple lengths (single-direction D320 / D384 / D448 inference)

The K1 and the static K3 of the port are persistent kernels (one CTA per SM, a 128-token tile). A call whose tile count is not near a whole number of
waves leaves the last wave mostly idle: D384 L192 has 288 tiles on 132 SMs, 2.18 waves run as 3 (the 128-multiples sit within 3 % of a whole wave).
`h100_b200style_balance` runs `bal_full` whole waves of whole tiles and cuts the R remaining tiles into floor(132 / R) pieces dealt to the first
R x pieces CTAs: a K1 piece is a run of weight-block pairs (each piece repeats the LN_in and the z load), a K3 piece a run of output column blocks
(each repeats the LN_out statistics). Planes and outputs are bit-identical to the unbalanced kernels (the same MMAs in the same order); the 128-multiples
run the unchanged kernels (`plan` returns off when the last wave is nearly full). The patched sources are separate `_bal` builds (new artifact keys; the
existing keys are unchanged). Switches: `FOLDJET_ENGINE_TRIMUL_K1_BALANCE=0`, `FOLDJET_ENGINE_TRIMUL_K3_BALANCE=0`. D512 (k3reorder.cu), the
ring-schedule K1 of D256 and the packaged units are not balanced: for the packaged units a balanced build was bit-identical but gave no gain at L192 / 320
(those kernels are per-tile latency-bound), so it was dropped. Measured cliff (time / linear interpolation of the per-pair-token cost between the
neighbouring 128-multiples): D384 L192 1.18 -> 1.03, D448 1.20 -> 1.05, D320 1.13 -> 1.03.

D256 and the narrow widths at L % 128 == 64 (2026-12-15, H100):

- D256 L192 stays on the packaged K1 / K3 (cliff 1.12): routing it to the port gained only 1.5-2 % in a same-process A/B (0.1122 -> 0.1106 ms)
  and changes the output bits.
- A balanced schedule for the ring-schedule K1 of D256 was built and dropped: outputs bit-identical, no gain (K1 kernel time L320 105 vs 103 us
  plain, L640 364 vs 345).
- cuBLASLt entries at (832, incoming, 128 planes) and (704, incoming, 128 planes): 0.95 / 0.97 of the previous pick in the module replay,
  outputs bit-equal. The 128-plane uni table also serves D64 with two samples, not re-measured there. D256 704 / 832: no candidate gains over 1 %.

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

### Length-64 round 3: D256 L192, D128 incoming L832 (branch `len64-trimul-rest`, 2026-12-15)

Cliff = t(L) / (L^2 * mean of the neighbours' t / L^2), measured in one process with old and new interleaved (10 rounds, the same
weights; both sides use the folded K3 weights).

| case | cliff old | cliff new | time new / old (us) |
|---|---|---|---|
| D256 L192 | 1.146 | 1.052 | 103.9 / 113.2 |
| D256 L320 | 1.074 | 1.072 | 253.5 / 253.6 |
| D128 incoming L832 | 1.054 | 0.999 | 635.0 / 669.4 |
| bidirectional D128 L832 | 1.068 | 1.057 | 1127.8 / 1147.8 (noise: the changes do not touch this route) |

- D256 L192 leaves the packaged tmn unit for the B200-style port (`D256_ODD64_PORT`, `FOLDJET_ENGINE_TRIMUL_D256_L192_PORT`) with the wave-balanced
  ring K1 (`h100_b200style_balance.patch_ring`: ring schedule 6 walks the (z group, weight blocks) units of the balanced schedule; output bit-identical
  to the unbalanced K1 at L192 and L320). Output differs from the packaged unit (different route): accuracy vs fp64 0.00451 (L128 0.00481, L256 0.00465,
  pytorch 0.00627).
- D128 incoming L832 (rowpad form): K1 reads the pair transposed and stores the LN_in statistics at the swapped token (`stats_t`, now also outside
  `TMN_K1_F8` through `TMN_K1_STATS_T`), so the contraction is the NT form. Output bit-identical.
- K3 weight fold is cached per parameter version (`_capture.param_forms`), not launched per call.
- Not reached: D256 L320 (1.072: the excess is spread K1 +10 us, contraction +5 us, K3 +4 us; the contraction is at 61 us against a DRAM floor of about 52 us,
  so an own contraction kernel gains at most about 5 us). Ring balance at L320 / L448 / L704 gives nothing (L704 slower), K3 BN=128 is slower
  (98.8 vs 80.7 us at L320), a row-split cuBLAS contraction is slower, the K1 tile variants are not better. Bidirectional D128 L832 (1.057): the
  contraction costs about 80 us over the interpolation (cuBLAS 128-tile edge waste, LT_BIDIR candidates worse), K1 variants not better.

## Training: wave-balanced schedule and the 64-token D512 backward front (H100)

Training takes 128-token buckets; there is no kernel work or tuning for odd multiples of 64 in training (`docs/modules.md` "Token-length buckets").
Two schedules from the 64-token-bucket work also pay at the training lengths and are on by default: the wave-balanced training kernels
(`FOLDJET_ENGINE_TRIMUL_K3_SAVE_BALANCE`, `FOLDJET_ENGINE_TRIMUL_K1_BWD_BALANCE`, `FOLDJET_ENGINE_TRIMUL_K1_SAVE_BALANCE`) and the D512
backward front on a 64-token tile (`k1sssave_t64.cu`, `FOLDJET_ENGINE_TRIMUL_K1_SAVE_T64`). Forward + backward, outgoing, warm CUDA graph, ms,
all four on vs all four off, separate processes (2026-12-16):

| d_pair | L256 | L512 | L640 |
|---|---:|---:|---:|
| 512 | 2.180 vs 2.203 (-1.0 %) | 8.227 vs 8.273 (-0.6 %) | 12.84 vs 13.03 (-1.4 %) |
| 448 | 2.089 vs 2.089 | 7.864 vs 7.848 | 12.24 vs 12.75 (-4.0 %) |
| 384 | 1.436 vs 1.436 | 5.279 vs 5.292 | 8.291 vs 8.291 |

## D256 inference at L320: dynamic ring K1, and the 64-token K1 that lost (2026-12-15, H100)

- The D256 ring K1 (schedule 6) claims its tiles from a per-launch counter at L320, one and two directions (`h100_b200style_balance.patch_ring_dyn`,
  `DYN_K1`, `FOLDJET_ENGINE_TRIMUL_K1_DYNAMIC=0` turns it off): the CTA's first tile is `blockIdx.x`, later ones are taken from the counter and handed to the
  consumers through an 8-entry shared queue. K1 109.3 -> 100.5 us at L320; module 253.1 -> 248.6 us (outgoing), 252.6 -> 246.4 (incoming), bidirectional
  415.4 -> 413.9. Planes bit-identical to the static schedule (`test_dynamic_ring_k1_is_bit_identical_to_the_static_schedule`). Other lengths (L192 110 vs 104 us,
  L448 - L832) gain nothing, so the claim is on at L320 only. A dynamic K3 gained nothing.
- Per-CTA tracing: a lone K1 tile takes 11 - 12 us, 16 us in a contended wave (L2 weight stream); static striding leaves a 88 - 97 us spread of CTA finish times.
- A native 64-token K1 tile (`NATIVE64`, `FOLDJET_ENGINE_TRIMUL_K1_NATIVE64=1`, off by default: one consumer warpgroup per CTA, two CTAs per SM, n64 weight
  blocks) streams the weights twice per token and is slower than the 128-token ring K1 from L192 on (module, same process): L192 1.03, L256 1.08, L320 1.08,
  L384 1.11, L512 1.14, L768 1.18, L960 1.20 (L64 0.80, L128 1.01). Two warpgroups sharing one ring must run the same weight block, so independent 64-token
  tiles need private rings (the same doubled stream); a multicast cluster is one 128 tile in two CTAs (same wave count), and the 64-granular residual of the
  dynamic claim is about 3.5 us of 248 (100.5 us measured against 800 x 16 us / 132 = 97 us).


## D128 row-padded plane: wave quantisation and the live-rows plane (rejected, 2026-12-24)

K1 / B1 / B7 walk the plane in 64-token tiles (R x Lp / 64 tiles, one persistent CTA per SM, 132 SMs; K3: ceil(R / 2) x Lp / 64 tiles of 128 tokens, 4 per SM). At R = 240 (Lp = 256)
that is 960 tiles = 7.27 waves, at R = 256 1024 = 7.76 waves: both 8 waves (K3: 480 / 512 tiles, 4 waves both), so the 16-row extent gains almost nothing on them
(per-call, one block, frozen fwd + bwd, H100: b7 103.9 -> 99.2 us, b1 74.7 -> 74.3, k1 36.1 -> 35.6, k3 31.7 -> 31.3 us). Verified in `h100_single_output.py` / `h100_native.py` /
`h100_single_b7.py` (grid = min(tiles, SMs x occupancy), tile = blockIdx + t x gridDim).

The only way to drop a wave is R <= 231 (7 x 132 x 64 / 256 tiles), e.g. the 229 live tokens of a 240-row extent as R = 230: B1 74.3 -> 64.9 us (7 waves, -13 %), b7 99.2 -> 94.4, k1 35.6 -> 33.8,
k3 31.3 -> 29.8. It is a net loss: R = 230 is not a multiple of 8, so the plane contractions run cuBLAS's align-2 `cutlass_80` kernels (3 x ~29 us instead of 3 x ~17 us), and the L - R dead rows and the strip
columns R..L-1 (now STORED, hence must be finite) need fix-up launches (dead rows y = x / dx = dy, zeroed strip of dl / dr): the call goes 316 -> 349 us, and the BoltzDesign1 step at 229 tokens goes 1.023x -> 0.979x
against the 64 bucket. R = 232 (align 8) keeps 8 waves (928 tiles > 924). A finer tile (32 tokens) would need new wgmma tilings of B1 / B7 (m64 tiles today). Patch: `docs/h100/rejected/trimul_d128_live_rows_plane.diff`
(`rowpad_d128_scope(live=...)`, `Plan.clip`; tests passed against float64: rms / max equal to the full-rows plane).


## D128 flat tight-extent form: the pair's own L x L tokens (e-b1bd, 2026-12-24)

`trimul_h100.update_flat_d128` (served inside `rowpad_d128_scope`, i.e. only for a caller whose pair extent is tight inside the 64 bucket; `FJE_TRIMUL_FLAT_D128=0` switches it off):
a square pair of L % 16 == 0 rows (L not a multiple of 64) runs the native one-direction D128 kernels on its own L x L tokens, `h100_single.Plan` at n = L (its `n % 64` check is `n % 16`
for a plane-free call), no key padding and no plane. Why that is exact: the frozen B1 and B7 members (`single_b1_nowg`, `b7_joint_nowg`) walk the pair token-flat
(`tile = blockIdx.x + t x gridDim.x`, `row = tile x 64`; tensor maps over the flat [L^2, 128] tokens), so a 64-token tile may straddle a pair row; the only per-key
operand of B1 is the dropout scale (`ds_rows`, rows `row % L + r`): the route is dropout 0, `ds` is ones with 64 extra rows (`_d128_forms(ds_extra=64)`), so a straddling tile reads ones (in bounds)
where the per-token key would have wrapped. K1 / save-K3 are row-structured (tile = 1 row x 64 keys / 2 rows x 64 keys): the partial last key tile (48 of 64 keys at L240) is
the tensor maps' extent clip (the same clip the unpadded form already used); the contractions are the square `_h100_bmm` ones at L. Nothing in a `.cu` file or a prebuild key changed.

Tiles at L240: B1 / B7 900 (6.8 waves of 132, 7 rounds) instead of the plane's 960 (7.3 waves, 8 rounds); the 256 bucket 1024 (8 rounds). B7's 16 clusters deal 57 / 56 tiles each (60 on the plane).
Kernel table of the BoltzDesign1 229-token step (one captured step, ms, graph replay; bucket 256 -> plane 240 x 256 -> flat 240 x 240): `b7_joint_nowg` 13.87 -> 13.10 -> 12.40, `single_b1_nowg` 9.71 -> 9.58 -> 8.63,
`width_k1` 4.90 -> 4.73 -> 4.59, `save_k3` 4.40 -> 4.36 -> 4.31, the three plane contractions 7.57 -> 6.70 -> 6.62; kernel sum 123.25 -> 120.33 -> 118.35.

Accuracy (`tests/gpu/test_trimul_flat_d128.py`, 26 passed in 7 s: L 144 / 176 / 208 / 240 / 272 / 304, both directions, full and partial masks, trainable and frozen weights, a captured pair of blocks): y, dx and every
parameter gradient against float64 have the same rms / max as the row-padded plane's, to the printed digits (L240 frozen: y rms 3.14e-3 / max 2.66e-2, dx rms 1.006e-3 / max 8.32e-3 both routes).

Whole step (BoltzDesign1 229 tokens = extent 240 against the 64 bucket 256, same-process alternating, 7 warm reps, spread <= 1.2 %): 122.895 -> 118.702 ms = **1.035x** (plane form 1.018-1.023x). The plane against the flat form,
same process: 229 120.32 -> 118.43 ms (-1.6 %), 197 (extent 208) 107.24 -> 103.62 ms (-3.4 %); 197 against the 64 bucket 124.57 -> 103.55 = 1.203x, 261 (extent 272, process-alternating, 3 rounds) 210.3 / 211.8 / 210.3 -> 177.0 / 177.0 / 175.5 ms = 1.19x.
Not reached: 1.05x at 229 (needs ~117.0 ms). What is left at 240 is wave quantisation of kernels outside this family: the triangle-attention kernels (`triattn_*`, `tri_head_bwd`, `tri_gate_bwd`, `tri_front`, `tri_tail`: ~50 ms
of the step, 8 rounds at 240 and at 256 alike, `triattn_bwd_kv` is even 9.1 -> 10.6 ms at 240: 480 full + 480 half-empty 64-key tail tasks) and the D128 Transition (below).

D128 Transition at M = 57600 rows (450 128-row tiles = 3.4 waves, 4 rounds; 512 tiles = 3.9 waves, 4 rounds at 256): the zero gain is the same quantisation. A tile is latency-bound (LayerNorm + a weight stream that does not shrink with the rows), so the
64-row `tail` build that cuts the leftover tiles measured SLOWER than the plain schedule (`fused_sm90a.TAIL_BALANCE`, off; L192 n4 52.5 vs 42.0 us) and the saving (training) forward has no 64-row build at all (`t64_applies`: `save` -> ''); to drop a round it needs <= 396 tiles = 211 rows at L240,
which the live rows (229) do not allow. No Transition change was made.

Other lengths (flat against the pre-change plane form, same process unless stated; ms): BoltzDesign1 197 (extent 208) 107.24 -> 103.62; 261 / 325 (extents 272 / 336, process-alternating): 325 old 294.9 / 294.95, plane 249.5 / 249.4, flat 244.0 / 242.5 (1.21x against the 64 bucket);
Mosaic 131 (extent 144) 72.02 -> 69.09, 195 (extent 208) 105.90 -> 102.29, 259 (extent 272, process-alternating, 2 rounds) 181.2 / 180.7 -> 177.3 / 177.3. No length regressed. Multiples of 64 do not take the route: BoltzDesign1 192 old 88.340 vs new 88.275 ms (1.0007x);
at 256 the two arms run the same kernels and read 124.76 vs 127.22 (the second-built graph of an in-process pair runs 1-3 % slower in this harness, the effect noted for the triangle-attention A/Bs).
