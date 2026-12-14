# Version history: `foldjet_engine.modules.ipa`

Each entry: `- **N** (date): text`.

## InvariantPointAttention

### version

- **1** (2026-12-14): new module. AlphaFold 2 / AlphaFold-Multimer invariant point attention, forward and backward, with the frames
  (`rotations`, `translations`) as differentiable inputs. `pytorch` reference = AlphaFold-Multimer's own statements term for term
  (released v3 weights load through `load_af2_multimer_state_dict`); `cuda` (H100 sm_90a) and `triton` kernels compute the point logit
  as the bilinear form `w_h (<q, k> - |q|^2 / 2 - |k|^2 / 2)` rather than the pairwise squared difference. Built for BindCraft's binder
  hallucination in PyTorch.
