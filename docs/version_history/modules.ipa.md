# Version history: `foldjet_engine.modules.ipa`

Each entry: `- **N** (date): text`.

## InvariantPointAttention

### version

- **1** (2026-12-14): new module. AlphaFold 2 / AlphaFold-Multimer invariant point attention, forward and backward, with the frames
  (`rotations`, `translations`) as differentiable inputs. `pytorch` reference = AlphaFold-Multimer's own statements term for term
  (released v3 weights load through `load_af2_multimer_state_dict`); `cuda` (H100 sm_90a) and `triton` kernels compute the point logit
  as the bilinear form `w_h (<q, k> - |q|^2 / 2 - |k|^2 / 2)` rather than the pairwise squared difference. Built for BindCraft's binder
  hallucination in PyTorch.

### backend_versions

- **cuda:h100_sm90 = 1** (2026-12-14): the fused path (`kernels/ipa/cuda/ipa_fused.cu`): projections, attention, read-out and their
  backward in a handful of kernels instead of the attention-only kernel plus torch ops. Faster than AF2/XLA at L = 64 / 128 / 215 / 384
  (1.2x to 2.6x, forward and forward+backward); accuracy against fp64 unchanged. `fused = False` is the first release's path.
- **cuda:h100_sm90 = 2** (2026-12-15): the tensor-core fused path (`kernels/ipa/cuda/ipa_tc.cu`, 3xTF32 pair-bias / aggregation / per-head GEMMs, streaming softmax); forward 1.42-2.34x and forward+backward 1.36-2.08x AF2/XLA at L=64..640; accuracy against fp64 unchanged (docs/h100/ipa.md).

### Options (no version change)

- `scalar_bias=True` (2026-12-22): biases on the q/k/v scalar projections (Genie 3's structure IPA carries them; `bias_init="zero"`). Off by default,
  so every existing module's parameters and outputs are unchanged; the `pytorch` and `cuda:h100_sm90` paths both take it (the fused path adds the
  biases to the projection output and returns their gradients; no kernel change). Tested in `tests/gpu/test_ipa_backends.py`.
