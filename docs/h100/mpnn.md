# ProteinMPNN Triton kernels on H100

## Scope

`ProteinMPNN` (`modules/mpnn/`): backbone KNN features, a node / edge message-passing encoder, a teacher-forced decoder and the
output projection. Backends: `pytorch`, `triton` and `cuda`. `"cuda"` is the A100 (sm_80) kernels only (`kernels/mpnn_*/cuda/sm80`,
`kernels/integrations/mpnn_msg_sm80.py`, `mpnn_edge_sm80.py`): on H100 `_supports_cuda` refuses (`mpnn_sm80_unsupported`) and the
Triton kernels below serve the model. There is no `"anthropic"` backend (the release kit binds no kernel for the model's math). `"triton"` (or `"cuda"`) sets every child that has that
backend; the packed projections of the encoder and the other norms stay PyTorch statements.

Requirements row: `ProteinMPNN`, protein_node stream, lengths 1024-8192, node / edge / hidden width 128, `k_neighbors=48`, encoder
and decoder depth 3, `dropout=0.1`, dtype `master` only (fp32 parameters, bf16 activations under autocast), `eval | train`.

This note is written from the code. Judging: [../measure.md](../measure.md); backends: [../modules.md](../modules.md); kernels:
[../kernels.md](../kernels.md).

## Which child runs which family

| child (`"triton"`) | family | eval | train |
|---|---|---|---|
| `EncoderLayer` (`fused=True`, `ProteinMPNNConfig.fused_encoder`, default) | `mpnn_node_message`, `mpnn_edge_tail` | fused node message and edge tail, nothing saved | save-activation kernels, or recompute kernels with `replay_in_backward` |
| `DecoderLayer` (decoder) | `mpnn_decoder_preact`, `mpnn_transition` | `fwd_node` (node-side projections), `fwd_gemm_gelu_reduce` (one kernel from the encoder edge states through GELU, hidden projection, GELU, masked sum; nothing edge-sized written), then the transition kernel with the message update in front | the same forward keeping the bf16 preactivation and hidden projection; `bwd_message` (dE, dq, atomic scatters of the node-side gradients, dbh, and the operands of dWe / dWh, two library matmuls), `bwd_node`, `bwd_node_dw`; not deterministic (refused under deterministic algorithms) |
| `NodeMessageUpdate` (decoder; encoder when not fused) | `mpnn_message` | `mpnn_message_fwd_gemm_gelu_reduce` (one-kernel no-save fusion) | `fwd_gemm` + `fwd_gelu_reduce` keeping the projection, or the replay variant |
| `EdgeMessageUpdate` (encoder when not fused) | `mpnn_edge_mlp` | `fwd_gemm_b2b` (back-to-back GEMM, saves nothing) | `fwd_gemm` saving the projection, or `b2b` with recompute |
| `EdgeDropout` (encoder when not fused) | `mpnn_edge_dropout` | identity (reference statement) | ATen dropout forward, mask packed to 1 bit per element, Triton backward |
| `EdgeLayerNorm` (encoder when not fused) | `mpnn_edge_layernorm` (backward on the `layernorm` family's kernel) | reference statement | native forward, a bf16 copy of the input saved for the backward |
| `RelativePositionEmbedding` | `mpnn_relative_position` | table lookup | backward: bucket reduction of the table / bias gradient instead of ATen's sorted `embedding_dense_backward` |
| `BackboneFeatures` | `mpnn_edge_features` | the same forward kernels, nothing saved | `backbone_atoms` (masked atoms + virtual CB), one fused kernel from the neighbour indices to the masked LayerNorm-ed edge feature (bf16 out under bf16 autocast), a backward from the saved projection output, and a Triton exact top-48 KNN (rows up to 4096 residues; longer rows rank with `mpnn_knn_adjusted` + `torch.topk`) |
| `ProteinMPNN` glue | `mpnn_decoder_preact`, `mpnn_relative_position`, `mpnn_edge_input`, `mpnn_output` | `decoding_group` + `decoding_masks`; edge input projection; output projection | the same, and the sequence embedding's backward on the bucket reduction |

## Kernels (family = directory)

| family | kernels | what they do |
|---|---|---|
| `mpnn_node_message` | `fwd_gemm`, `bwd_recompute`, `bwd_dx` | the edge block of the packed encoder projection with the two node-side blocks added and the neighbour gather folded in, GELU, hidden projection, GELU, masked neighbour sum / K; one neighbour group (K <= 128) held in registers |
| `mpnn_edge_tail` | `fwd_gemm_{gather,b2b,layernorm}_saveact`, `fwd_gemm{,_layernorm}_recompute`, `bwd_{layernorm_saveact,dx_saveact,dx_gather_saveact,recompute,dx_recompute}` | the encoder edge update `layer_norm(edge + dropout(W3 gelu(W2 gelu(query + edge W1e^T + neighbor[index]))))` with every link in registers; the recompute variants replay the chain in backward from the input, so none of the three GEMM activations is stored |
| `mpnn_message` | `fwd_gemm`, `fwd_gelu_reduce`, `fwd_gemm_gelu_reduce` (eval), `bwd_dx`, `bwd_reduce_dbias`, `bwd_zero_dbias` | `sum_k mask_k gelu(W_h gelu(pre_k) + b_h) / K` for 48 neighbours, and its backward |
| `mpnn_decoder_preact` | `fwd_node`, `fwd_gemm_gelu_reduce`, `bwd_message`, `bwd_node`, `bwd_node_dw`, `fwd_gemm_gather`, `bwd_dx` (the last two: `PackedDecoderProjection` and its `decode_step()` form alone), `decoding_group`, `decoding_masks` | the decoder layer's message `sum_k w_k gelu(W_h gelu(pre_k) + b_h) / K` with `pre` built from the edge states and the gathered node tables, its backward, and the decoding masks |
| `mpnn_transition` | `fwd`, `bwd` | residual transition, optionally with the message update (projection, dropout, residual, LayerNorm) in front |
| `mpnn_edge_mlp` | `fwd_gemm_b2b`, `fwd_gemm` | `W_o gelu(W_h gelu(pre) + b_h) + b_o` per edge |
| `mpnn_edge_dropout` | `fwd_packed`, `bwd_packed` | 1-bit dropout mask packing and the masked backward |
| `mpnn_relative_position` | `bwd_reduce` | bucket reduction (a whole table privatised per program; at most 512 rows x 128 channels) |
| `mpnn_edge_features` | `backbone_atoms`, `fwd`, `bwd_dy`, `bwd_dw`, `knn_select`, `knn_adjusted`, `edge_mask` | per edge tile: 25 atom-pair distances, 16-centre RBF, `tl.dot` against the packed radial weight, relative-position row gather, LayerNorm, mask; backward = LayerNorm backward of the saved projection output with dgamma / dbeta / dTable partials (`bwd_dy`) and `rbf^T dy` partials per pair group (`bwd_dw`); the KNN selects the exact 48 smallest of a row by 31 bit-bisections plus a 48-element sort (ties: lowest index first) |

All names carry the `mpnn_<family>_` prefix (e.g. `mpnn_edge_tail_fwd_gemm_gather_saveact`). `requirements_kernel.csv` lists only
the Triton kernels the requirements row reaches (fused encoder, saved activations): `mpnn_node_message_fwd_gemm`, the six
`mpnn_edge_tail_*_saveact`, the six `mpnn_message_*` and `mpnn_relative_position_bwd_reduce`; the recompute variants, the node-message
backward kernels, `mpnn_edge_mlp_*` and `mpnn_edge_dropout_*` are in the code but in no row. The CSV's `*_sm80` rows are the A100
kernels.

## Autoregressive decoding: the step form of the decoder projection

The decoder classes above are TEACHER-FORCED: one call over the whole chain, every position a query. Sampling is the other shape --
one position of every sequence per step, in a decoding order, the sequence embedding of a choice entering only the neighbour tables --
and `PackedDecoderProjection.forward` cannot express it at all, because it derives the query term AND both neighbour tables from one
node tensor, while a step has one query row and tables spanning every position. `PackedDecoderProjection.decode_step()` returns that
step form, `DecoderStepProjection` (same parameters, shared, a state dict loads into either):

```python
step = layer.node_message.input_projection.decode_step()      # the layer's own weight and bias, no copy
encoder_table = step.encoder_term(encoder_nodes)              # [B, L, 128], W_nbr x_enc: built once per decode
sequence_table = torch.zeros_like(encoder_table)              # [B, L, 128], W_seq s + W_nbr x: ONE row per step
pre = step(node_row, edge_row, sequence_table, encoder_table, neighbor_row, future_row, past_row)   # [B, 1, K, 128]
sequence_table[rows, at] = step.sequence_term(embedding_row, node_row)[:, 0]   # the position just decoded
```

The arguments are `PackedDecoderProjection.forward`'s, in the same order, with `sequence_features` / `encoder_nodes` replaced by their
tables; `query_term` / `sequence_term` / `encoder_term` are `node_side`'s three terms, split so the query one can be taken at the
decoded rows alone. The step is O(B K), not O(B L): the tables only ever change at the position just decoded. Both backends; on
`"triton"` it is the same `mpnn_decoder_preact_fwd_gemm_gather` kernel the full forward runs, which already took the query and the
tables as separate pointers -- the class is what lets a caller reach it through a module.

Equality (`tests/gpu/test_mpnn_decode_step.py`): the step applied position by position reproduces `PackedDecoderProjection`'s own
forward over the full tensor -- in fp64 to rms 1e-16, and under bf16 autocast within one bf16 ulp everywhere on `"triton"` (the step's
query GEMM runs at M = S rows where the full one runs at M = L, and cuBLAS promises no reduction order across M). Against an fp64 run
of the same math the step is no further than the full forward is, in rms and in max.

Capture: a step allocates nothing from a host-read value, synchronises nowhere and has no step-dependent shape, so it captures and
replays; the `B > 1` row offsets of the flattened node axis are cached on the instance (built eagerly, recomputed inline if the first
call is itself inside a capture, so a replay never reads a tensor of the graph's own pool).

FoldJet's `design/mpnn_generate.py` builds its whole step -- three layers, output head, draw and state writes -- into one graph and
replays it per residue; without the graph the kernels lose to upstream ProteinMPNN's `sample`, which is host-bound (24 800 launches
and 80 ms of CPU against 41 ms of GPU for 8 sequences x 68 residues on a 5090).

Measured per decoding step (one preactivation of 8 sequences, K = 48, bf16 autocast, no grad; CUDA-graph replay, median of 7 x 200
replays, BOTH paths on tuned launch configs). `module-full` is the only way to reach the preactivation without the step form: the
teacher-forced forward over the whole `[B, L, K, 128]` tensor, once per step.

| us / step (graph replay) | 5090 L=68 | 5090 L=256 | A5000 L=68 | A5000 L=256 |
|---|---|---|---|---|
| `module-full`, triton | 36.86 | 73.55 | 73.66 | 189.08 |
| `decode_step()`, triton | **10.25** | **10.25** | **12.22** | **12.41** |
| raw kernel call (FoldJet's workaround) | 10.24 | 10.24 | 10.71 | 10.81 |
| `module-full`, pytorch | 110.72 | 388.91 | 330.23 | 1087.23 |
| `decode_step()`, pytorch | 28.67 | 28.67 | 32.66 | 32.91 |

3.6x / 7.2x over the full forward on the 5090 and 6.0x / 15.2x on the A5000, and FLAT in L where the full forward is linear in it --
which is the O(B K) of a step against the O(B L) of a forward. Reaching the kernel through the class rather than by hand costs at most
the one index-offset kernel a `B > 1` call adds (5090: 0.01 us; A5000: 1.5 us).

## Numerics

- bf16 activations, fp32 accumulation; projection parameters bf16 (fp32 masters cast under bf16 autocast).
- The fused edge tail returns its LayerNorm output in bf16 (autocast's `layer_norm` would return fp32; the next consumer is an
  autocast `F.linear` that casts it back) and keeps the residual in bf16.
- The fused edge tail draws dropout from Triton's Philox stream keyed by a seed tensor (the backward reproduces the mask), not from
  `aten::native_dropout`'s stream; the module's `dropout` / `norm` contribute only their probability and parameters.
- The node message divides by the graph width K (`neighbor_scale`), not by the count of valid edges, and scales the output bias by
  the valid-edge fraction (ProteinMPNN's rule).

## Launch configs

H100 tables (`configs/h100_sm90.json`, top 4 per dtype / row bucket, rank 1 by default) exist for the CSV's Triton kernels:
`mpnn_message` (its five forward / backward kernels), `mpnn_edge_tail` (the six `*_saveact`), `mpnn_node_message_fwd_gemm`,
`mpnn_relative_position_bwd_reduce`. Every other `@configured` MPNN kernel has no H100 entry and launches its default.

`mpnn_decoder_preact_fwd_gemm_gather` (the preactivation alone: `PackedDecoderProjection` and `DecoderStepProjection`) is reached by no
requirements row, so `_pretune`'s own work list never gets to it and it ran the decorator default (`GROUPS=4`, 4 warps) everywhere. It
is now tuned on the two cards the MPNN family runs on, at the decoding step's row bucket and at the full forward's:
`configs/5090_sm120.json` 8 keys (`M=128 | 512 | 2048 | 4096` x `NEIGHBORS=48 | 32`, version 10) and `configs/a5000_sm86.json` the
same 8 (version 6). `GROUPS=2` wins almost everywhere. The step's own bucket is where it matters -- a step launches
`B` neighbour groups, and the default packed four of them into one program: 1.80x (5090, K=48), 1.74x (5090, K=32), 2.09x (A5000,
K=48), 1.78x (A5000, K=32) on the kernel, 1.60x / 1.74x on the whole captured step. The full forward's buckets gain 1.00-1.14x.

`mpnn_output_fwd` is keyed on `(dtypes, row bucket, LOG_PROB)`, and that flag is what keeps the decoding step clear of the measured
rows: a step calls the head with `return_log_prob=True` on fp32 states (`float32|M=128|LOG_PROB=1`), while every requirements row goes
through `ProteinMPNN.forward`, whose `return_log_prob` defaults to False, on bf16 activations (`bfloat16+float32|M=...|LOG_PROB=0`).
The step's key existed on neither card and is now tuned on both (`BLOCK_M=32`, 8 warps, 2 stages; 5090 version 9, A5000 version 5), a
pure addition: no stored entry changed, and the LigandMPNN row shapes time the same either side of the merge. Worth 4.32 -> 3.41 us a
call on the A5000; on the 5090 the call is launch-bound at 4.10 us and the tuning buys nothing (1.02x on the kernel).

Three more keys of the sampling path were in the same position -- reached by `foldjet design sample` and by no requirements row, so
`_pretune`'s work list never got to them, and each one warned on stderr on every user-visible run. They are tuned on both cards now,
driven by `generate` itself rather than by rebuilt shapes, so the keys tuned are the keys the command looks up:

| key | where | 5090 | A5000 |
|---|---|---|---|
| `mpnn_message_fwd_gemm_gelu_reduce` `bfloat16+float32\|G=1,M=128 \| 384 \| 768` | the decoding step's message reduction | 3 added | 3 added |
| `mpnn_output_fwd` `float32\|M=512\|LOG_PROB=1` | the step's head at 16 sequences | 1 added | 1 added |
| `mpnn_edge_tail_fwd_fused_nosave` `bfloat16+float32\|M=2048,NEIGHBORS=48` | the encoder of a short chain, inference | 1 added | 1 added |

A pure addition on both cards, and that is the point rather than a hope: driving the pretuner over a whole `generate` reaches 56 keys,
51 of which the tables already hold from earlier rounds against requirements rows, and merging those would move measured cells for
nothing. The shard is filtered to the records whose `(gpu, family, op, key)` the table does not have, so the merge reports **5 added,
0 changed, 182 kept** (5090: `mpnn_edge_tail` 6 -> 7, `mpnn_message` 4 -> 5, `mpnn_output` 9 -> 10).

The LigandMPNN context kernels (`mpnn_ligand_node`, `mpnn_ligand_pair`, `mpnn_ligand_message`) are NOT in that position and were left
alone: all seven of their ops have full tables on both cards, and a decoding step never launches them -- `LigandMPNN` subclasses
`ProteinMPNN` and its ligand context enters through `encode_backbone`, which runs once per structure, before the per-residue loop.
Re-tuning them would move measured LigandMPNN cells for no decode gain.

## The first Triton launch of a process

A warm `TRITON_CACHE_DIR` does not make the first launch cheap: `triton.runtime.cache.triton_key()` SHA-256s `libtriton.so` and every
compiler / backend / language source to build the first half of the cache key, which is **183.5 ms** on the 5090 box, once per process
(Triton `lru_cache`s it). Profiled on an MPNN encoder pass, of the first call's 0.406 s under cProfile, `jit.run` is 0.264 s,
`compile` 0.207 s, `get_cache_key` 0.201 s and `triton_key` 0.185 s of that; the second call of the same kernel is 2.7 ms.
`kernels/_triton_key.py` keeps that value between processes under a fingerprint of the files it hashes (path, size, mtime: 1.8 ms
instead of 183.5), hands back exactly what Triton derives, and falls back to Triton's own path for anything it cannot vouch for
(`FOLDJET_TRITON_KEY_CACHE=0` to turn it off).

## Limits

- `ProteinMPNN._supports_triton`: CUDA tensors; node / edge / hidden width 128; `k_neighbors == 48`.
- Activations (`mpnn_triton_unsupported`): non-empty bf16 CUDA `[..., 128]` within 32-bit offsets; projection parameters bf16 (or
  fp32 under bf16 autocast), contiguous, CUDA.
- `NodeMessageUpdate`: preactivation `[..., 48, 128]`, edge mask of the leading shape without gradient, hidden projection `[128, 128]`
  with bias.
- `EdgeMessageUpdate`: both projections `[128, 128]` with bias.
- Fused `EncoderLayer`: bf16 edge states `[B, L, K, 128]` (K <= 128, contiguous), node states `[B, L, 128]` bf16 (fp32 only under
  bf16 autocast), int64 neighbour indices of the edge shape, a float edge mask.
- `DecoderStepProjection` (`_decode_step_inputs`): `PackedDecoderProjection`'s own range for the step's `[B, S, K, 128]` edge states,
  its `[B, S, K]` indices, masks and `[B, S, 128]` query rows, plus two node tables `[B, L, 128]` of one length, contiguous, floating,
  on the edge states' device.
- `EdgeDropout`: training with gradient, `0 < p < 1`, not in place, not under deterministic algorithms, contiguous fp32 / bf16.
- `RelativePositionEmbedding`: table <= 512 rows and <= 128 channels, fp32 or bf16, bias of the same dtype.

## History

No dedicated design page existed before this note; the old family list was deleted (see git history).
