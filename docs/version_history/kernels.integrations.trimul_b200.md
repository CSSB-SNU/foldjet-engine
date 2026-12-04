# kernels/integrations/trimul_b200.py

Dates and run labels moved out of the code comments.

## module

- (2026-10-20): the chunking working-set coefficients: measured peaks of one batched call on B200.
- (2026-10-20): ``_LAUNCH_TOKENS``: measured on B200 (CUDA graph, launch size forced over B 4-48 x L128-768).
- (2026-11-17): k3w's LayerNorm-folded forms round bf16(W g) once from the master.
- (S90 part 3): RoseTTAFold3 length factor applied inside the front kernels on the left projection (no per-call forms launch).
