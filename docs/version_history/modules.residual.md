# Version history: `foldjet_engine.modules.residual`

Moved out of the source comments of `src/foldjet_engine/modules/residual.py` (de-duplicated, otherwise as written).
Each entry: `- **N** (date): text`.

## ParallelResidual

### version

- **1**: current value (no dated entry recorded).

### cuda:h100_sm90

- **2** (2026-11-20): ld.global.nc loads on the H100 (the streaming-hinted ones ran 3-4 % under the Triton kernel); same outputs.

### cuda:a100_sm80

- **2** (2026-11-19): plain loads / stores on the A100 (the streaming-hinted ones ran 5-8 % under the Triton kernel); same outputs.

### cuda:5090_sm120

- **1** (2026-11-12): the sm_120a build (RTX 5090).
- **2** (2026-11-22): the sm_120a build with PR_UNROLL=4 (4 vectors a thread and tensor: L 128 3 branches 0.934 -> 1.012 of Triton,
  2 branches 0.986 -> 1.09); same outputs.
- **3** (2026-11-23, thin-margins): PR_UNROLL=8 (2 branches; 4 vectors a thread for 3 branches, PR_UNROLL3) with ld.global.nc loads
  (PR_HINT=2): r162 L128 0.958 -> 1.02 of Triton, r163 0.934 -> 1.034, r164 1.09; L >= 640 ties (HBM wall); same outputs.

### cuda:b200_sm100

- **1** (2026-11-16): the sm_100a build of parallel_residual.cu (B200).
- **2** (2026-11-17): parallel_residual_sm100.cu (the B200 build), tensors past the L2 read through the default cache path (ties Triton at
  the HBM wall).
