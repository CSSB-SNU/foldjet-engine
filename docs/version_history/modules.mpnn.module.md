# Version history: `foldjet_engine.modules.mpnn.module`

Moved out of the source comments of `src/foldjet_engine/modules/mpnn/module.py` (otherwise as written).
Each entry: `- **N** (date): text`.

## ProteinMPNN

### triton

- **6** (2026-12-08): training on the RTX 5090: the edge-sized backward of the node message of the encoder and decoder layers is one split-K kernel
  (`kernels/mpnn_decoder_preact/triton/message_bwd_fused.py`: both weight gradients, the edge gradient and the node scatters; it stores only the edge gradient),
  in place of the stored-operand kernel and library GEMMs (decoder) and of the reduction / dX / GEMM / scatter chain (encoder). The edge gradient of the next
  consumer of the same edge states (the next decoder layer; the edge update of an encoder layer) is added in the same pass, through an edge handle
  (`pass_edge_states`) instead of autograd's edge-sized add. Enabled per node bucket where
  the launch table carries it (from 256 residue rows for the decoder; also the shortest bucket for the encoder). Other cards and inference are unchanged.
  The node- and weight-sized gradients are fp32 atomic sums: not bit-deterministic (the older kernels run under `torch.use_deterministic_algorithms`).
- **5** (2026-12-08): the encoder edge update in training on the RTX 5090, K = 48, from 16384 edge rows (about 340 residues): one forward kernel and one
  backward dX kernel in place of the seven saved-activation kernels, and the three weight gradients on a split-K Triton kernel that recomputes the GELU
  outputs from the saved pre-activations (`kernels/mpnn_edge_tail/triton/train_fused.py`); the [128, 128] weights are converted to bf16 once per launch.
  Shorter inputs, other K and other cards keep the saved-activation kernels. The weight gradients are fp32 atomic sums: not bit-deterministic.
- **4** (2026-12-07): no-grad evaluation of the encoder on the RTX 5090: the edge update is one no-save kernel (`kernels/mpnn_edge_tail/triton/inference.py`), the node message's
  output projection, residual norm and the transition one kernel (the decoder layers' form), the KNN above 4096 residues a chunked two-kernel selection
  (`knn_chunked`); retuned evaluation launch tables. Other cards keep the saved-activation kernels and the ranking-matrix `topk` until their tables carry the new ops.
- **3** (2026-12-07): the decoder layers run a fused message kernel family and one node-update + transition kernel; the edge features keep their
  projection output for the backward and round it before the LayerNorm; the backbone atoms, the decoding masks and the sequence-embedding
  backward are Triton kernels.
- **2** (2026-12-07): the residual transitions (with the residue mask), the edge input projection (with the structural mask) and the output projection
  (with its log-softmax) run Triton kernels (`kernels/mpnn_transition`, `mpnn_edge_input`, `mpnn_output`); version 1 ran them as PyTorch statements.

### cuda:5090_sm120

- **1** (2026-11-12): the sm_80 sources built for sm_120a (RTX 5090).

### cuda:b200_sm100

- **1** (2026-11-16): the sm_80 sources built for sm_100a (B200, kernels/_sm120.py sm80_load_extension).
