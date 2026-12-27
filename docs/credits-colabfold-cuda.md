# Credits: colabfold-cuda

Kernels and techniques of FoldJet Engine that come from, or were guided by, https://github.com/sokrypton/colabfold-cuda (branch
`opus-55-opt-h100`, Beerware, Sergey Ovchinnikov; licence text in [`licenses/colabfold-cuda-LICENSE.txt`](../licenses/colabfold-cuda-LICENSE.txt),
notice in [`licenses/THIRD_PARTY_NOTICES.md`](../licenses/THIRD_PARTY_NOTICES.md)). Only exact, accuracy-standard-preserving pieces are
taken: nothing gated by colabfold-cuda's `--approx` levels, no FP8 / e4m3, no bit-trimming of weights or activations.

colabfold-cuda's code is written largely by agent sessions under the `sokrypton` account; its commits carry `Co-authored-by:` trailers
for human contributors. The accounts below are read from `git log` of the colabfold-cuda files named in each row.

| engine file | colabfold-cuda source (commit) | what was taken | colabfold-cuda contributors of that source |
|---|---|---|---|
| `src/foldjet_engine/kernels/_pdl.cuh`, `_pdl.py`; PDL hunks of `conditioned_transition/cuda/token_dit_rows.cu`, `gemm_swiglu_sm90.cu` | `dev/opus/TECHNIQUES.md` sec. 2.2 @ 147b299c2480468cd6f58784368d408c1cdc2853 | the technique only ("issue everything independent before `griddepcontrol.wait`": weight stages, tables, residual rows load under the previous kernel's tail). No device code copied: the helper follows this project's own `fjepdl` (`pdl.cuh`, written for colabfold-cuda's AF3 port by this project) | `sokrypton` (TECHNIQUES.md), see its `git log` |

New rows are added at the end by each port, with the colabfold-cuda commit hash the code was taken at.
