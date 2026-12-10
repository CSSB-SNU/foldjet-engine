# Version history: `foldjet_engine.modules.mpnn.ligand`

Each entry: `- **N** (date): text`.

## LigandMPNN

### class version

- **1** (2026-12-07): the teacher-forced scoring path of dauparas/LigandMPNN (`ligandmpnn_v_32_{005,010,020,030}_{25,16}`): ligand-atom
  features, the atom-pair layers (`DecLayerJ`), the residue <- ligand-atom context layers, the shared ProteinMPNN encoder / decoder.
  PyTorch reference equals the original run in fp64 to ~2e-15 (mean |dlogp|) with `distance_epsilon=1e-6`.

### triton

- **1** (2026-12-07): the atom-pair feature chain (`kernels/mpnn_ligand_pair`) and the ligand-layer message (`kernels/mpnn_ligand_message`,
  followed by the existing transition kernel) as Triton kernels; their backward is a PyTorch recompute. The shared encoder, decoder and edge
  features run their existing Triton kernels at 32 neighbours.
- Backward kernels for the ligand message and atom-pair kernels (`mpnn_ligand_message_bwd`, `mpnn_ligand_pair_features_bwd`: persistent
  programs recompute the forward and keep the weight-gradient partials in registers; the first projection's weight gradient is a GEMM beside
  the message kernel). The node-feature kernel's backward stays a PyTorch recompute (about 1.3 ms at L=4096). Coordinates, element types
  and the ligand mask are data on the Triton backend: no coordinate gradient flows through the ligand features (the PyTorch backend has it).
  Environment switches for A/B runs: `FOLDJET_LIGAND_KERNELS` (subset of `message,pair,node`) and `FOLDJET_LIGAND_BACKWARD=pytorch`.

- triton, compiled training: `torch.compile` of the training step runs (the atom-pair op's fake declared `R * M` rows instead of `R * M * M`),
  and up to `TRITON_COMPILED_TRAIN_ROWS` = 1024 residue rows it takes the reference composition under inductor (RTX 5090, CUDA graph,
  M = 25: 2.15 / 3.62 / 11.41 ms at L = 64 / 256 / 1024 against 3.08 / 4.62 / 12.17 ms with the kernels; about twice the peak memory).

- **2** (2026-12-08): faster training backward of the ligand-layer message. `_message_bwd_kernel` tiles the flat edge rows (a program owns
  whole groups and carries the sum of a group cut by a tile boundary; whole-group tiles padded 14 of 64 rows at M = 25) and no longer writes
  the edge-input gradient; the new `_message_edge_bwd_kernel` takes `d_pre` to the input gradient and the first projection's weight gradient
  (fp32 accumulators; before: a separate bf16 cuBLAS GEMM). One kernel with both weight accumulators spills, hence two.
  The atom-pair features are handed to the two atom layers as two handles of one tensor, and `_pair_bwd_kernel` sums the two gradients as it
  reads them (before: autograd wrote their `[B, L, M, M, 128]` sum in a pass of its own).
  RTX 5090 launch tables of the two message backward kernels re-tuned. Compiled training step under a CUDA graph, M = 25 (before -> after):
  86.8 -> 74.1 ms at L = 640, B = 15; 18.8 -> 16.7 ms at L = 2048; 36.0 -> 30.6 ms at L = 4096; gradient error against fp64 unchanged.

- Inference, opt-in (`share_ligand_context`, `modules/mpnn/ligand_share.py`): the atom-atom stack (atom-pair features, the two atom layers)
  runs once per distinct SET of context atoms instead of once per residue, and each context layer reads a residue's atom states through an
  index. The atom layers read no residue state and are permutation-equivariant, and a masked slot sends no message and keeps no state, so
  the result is the per-residue one (equal in fp64). `model(**inputs, **share_ligand_context(coordinates, types, mask))`; the helper runs
  outside the compiled / captured region, pads the number of sets to a power of two (at least 8) and returns `{}` when the padded number
  exceeds 0.75 of the residue rows. Ignored in training mode and with grad enabled. No new kernel; without the indices the model runs the
  same operations as before, so no version is bumped.
  RTX 5090, triton bf16, compile + CUDA graph, M = 25 (without -> with sharing, plus the helper's own 0.10 - 0.25 ms on the GPU):
  4GYT 1.13 -> 0.68 ms, 2GFB 6.59 -> 2.60 ms, a 20-atom ligand at L = 256 / 1024 / 4096: 0.84 -> 0.53, 2.27 -> 0.94, 7.17 -> 2.61 ms
  (`tests/tools/ligand_share_bench.py`).

- **3** (2026-12-08): training on the RTX 5090: the shared encoder and decoder layers (K = 32) run the one-kernel node-message backward
  (ProteinMPNN triton 6) where its launch table carries the node bucket.

- **4** (2026-12-08): training: the atom-pair feature backward is two kernels (the `[128, 128]` weight gradient apart: together they spill).
  RTX 5090, the kernel pair alone, 1e4 - 6e6 pair rows: 0.80 - 0.87 of the one-kernel time.

- **5** (2026-12-10): the ligand-layer message kernels use the `tanh.approx` GELU in forward and backward (RTX A5000: forward -24 %,
  error against fp64 unchanged). Opt-in `FOLDJET_LIGAND_SAVE=1|auto` (default off): the forward keeps `pre` / `projected` and the
  backward does not recompute them (6,000-token training step on an A5000: 133 -> 122 ms, 4.9 -> 8.0 GiB). RTX A5000 launch tables of
  the `mpnn_*` families re-tuned for the training cases (264 keys; 10,000-token step 301 -> 241 ms).
