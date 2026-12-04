# Version history: `foldjet_engine.measure.config`

Moved out of the source comments; the code keeps the current values.

## `TF32_RULE` (per backend)

- **1** (measurers v1): TF32 for pytorch only.
- **2** (2026-11-10): TF32 for every backend (user decisions 2026-11-10: first the reference and the Triton rung, then "TF32 on for
  all, always").

## Kit stacks (`KIT_STACK_BACKENDS` / `kit_stack_env` / `on_kit_stack`)

- (2026-11-13): the judge plans the kit-stack backends into separate groups, takes their tokens only from records of that stack and
  compares their environment with `kit_stack_env(card)`.
- (2026-11-17): b200_sm100 kit stack `third_party/anthropic/kit_stack_b200.sh`.
- (2026-11-23): `on_kit_stack` tells a card whose kit stack is a CUDA-13 torch build (B200) by its torch build only.
