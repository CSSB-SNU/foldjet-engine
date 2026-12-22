# kernels/triangle_attention/cuda/h100_up64.py

## module

- (2026-12-23, k1triattn): new. The H100 fused d_pair = d_hidden = 128, 4-head TriangleAttention training step at a length that is a
  multiple of 64 and not of 128, without padding the pair to the next 128 multiple: front / tail / gate backward / head backward /
  weight gradients (`triattn_front_up_sm90.cu`), the bf16 training forward core (`triattn_t64_up_sm90.cu`) and the backward kernels
  (`triattn_bwd_up_sm90.cu`) with the 64-wide tail tile handled (the sources are the existing front / core / backward sources with
  the tail edits of the len64 training work, kept as separate files; the original .cu files are untouched, so no existing prebuild key
  changes). The native 64-key-step forward and key-side backward of that work measured 1.006-1.020x the tail-tile kernels at the module
  level (L 192 / 320 / 448 / 576): below the 1.05 bar, not kept.
