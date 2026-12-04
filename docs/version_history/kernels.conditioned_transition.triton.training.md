# kernels/conditioned_transition/triton/training.py

## backward (dh + SwiGLU split)

- (2026-10-27): H100 (portable switch on, M = 18432, d = 768): the fused kernel 407 us after its tile search against about
  300 us for the cuBLAS dh plus the flat pass, so the split stays there.
