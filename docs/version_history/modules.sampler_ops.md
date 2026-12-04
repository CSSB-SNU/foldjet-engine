# Version history: `foldjet_engine.modules.sampler_ops`

Moved out of the source comments of `src/foldjet_engine/modules/sampler_ops.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`.

## AugmentNoise

### version

- **1**: current value (no dated entry recorded).

### cuda:a100_sm80 / cuda:5090_sm120

- **(no number)** (2026-11-10): sm_80 paths.
- cuda:a100_sm80 **3** (2026-11-11): small launches (B * C * N <= 2^18 atom reads) as one kernel.
- cuda:5090_sm120 **1** (2026-11-12): the sm_120a build.

### cuda:b200_sm100

- **1** (2026-11-16): the sm_100a build of the H100 source (sampler_ops.cu).
- **2** (2026-11-17, round 3): one thread-block-cluster kernel a call (sampler_ops_sm100.cu augment_noise_cl_k; was 2 kernels).

## AlignEuler

### version

- **1**: current value (no dated entry recorded).

### cuda:a100_sm80 / cuda:5090_sm120

- **(no number)** (2026-11-10): sm_80 paths.
- cuda:5090_sm120 **1** (2026-11-12): their sm_120a build.
- cuda:a100_sm80 **2**: current value (no dated entry recorded).

### cuda:b200_sm100

- **1** (2026-11-16): the sm_100a build of the H100 source (sampler_ops.cu).
- **2** (2026-11-17, round 3): one cluster kernel a call (align_euler_cl_k: one-pass moments, Horn's rotation in one thread's registers;
  was 3 kernels).

## PoolAtoms

### version

- **1**: current value (no dated entry recorded).

### cuda:a100_sm80 / cuda:5090_sm120

- **(no number)** (2026-11-10): sm_80 paths.
- **(no number)** (2026-11-12): their sm_120a build.
- **(no number)** (2026-11-19): fp32 atom features on the sm_80 / sm_120a build (sampler_ops_f32_sm80.cu), forward and backward
  (current values: cuda:a100_sm80 3, cuda:5090_sm120 2).

### cuda:h100_sm90

- **2** (2026-11-12): the wide pooling kernel at 1024+ CTAs takes SUB = 4 (engine 2.4.4's), below SUB = 8 (same bits).

### cuda:b200_sm100

- **1** (2026-11-16): the sm_100a build of the H100 source (sampler_ops.cu).
- **2** (2026-11-17, round 3): the forward with every atom row of a token in flight (pool_atoms_b200_k); the backward without the sort
  (pool_prep_b200_k + pool_bwd_b200_k: 2 kernels, was prep + torch.sort + bwd = 6-13).
