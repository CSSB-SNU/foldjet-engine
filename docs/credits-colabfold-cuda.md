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

Code and ideas taken from **sokrypton/colabfold-cuda** (https://github.com/sokrypton/colabfold-cuda, branch `opus-55-opt-h100`;
Beerware, Sergey Ovchinnikov; the notice is in `licenses/colabfold-cuda-LICENSE.txt`). One entry per ported kernel: the upstream
file and symbols, the upstream commit, the contributor accounts of that file's history (`git log --format='%an <%ae>' <commit> -- <file>`
and the `Co-authored-by` trailers of its commits, as in colabfold-cuda's own `CREDITS.md` convention), and the engine file that holds it.
Append only; keep the commit hash, it is what the next upstream diff starts from.

## token DiT GEMM tile forms (bf16)

- upstream: `af3/src/denoisegemm90.cuh` @ 147b299c2480468cd6f58784368d408c1cdc2853 -- `f16ZeroY1WgK`, `f16ZeroY192x96K`,
  `f16Tile192_3WgWsPersistK`, helpers and wgmma atoms
- engine: `src/foldjet_engine/kernels/conditioned_transition/cuda/denoisegemm_bf16_cf.cuh` (device bodies, bf16, f32 accumulate, HACC
  arms removed, bias epilogue added; every changed line is marked `[fje]`), glue `gemm_bf16_persist_sm90.cu` / `gemm_bf16_persist.py`
- contributors of the upstream file's history: sokrypton <so3@mit.edu> (110 commits), bio-rat <etudeofmemories8698@gmail.com> (2);
  `Co-authored-by` trailers: Stanislav S Moroz (s2-m), BIO-RAT, Danial Gharaie, Zhen Cao, Alex Naka, Travis Pinney, and the AI
  agents named in the trailers (Claude, Fable, Gemini, ChatGPT); the colabfold-cuda comments credit further ideas inline (kept in the copied bodies)

New rows are added at the end by each port, with the colabfold-cuda commit hash the code was taken at.

## token DiT attention kernels: C7512 removal (idea only, no code copied)

- upstream: `dev/opus/TECHNIQUES.md` sections 1 and 2.1 @ 147b299c2480468cd6f58784368d408c1cdc2853 -- the audit recipe (`grep C7512` in the
  ptxas log: wgmma serialised for lack of registers, with spills) and the pattern "remove wgmma serialisation by making the live set fit"
- engine: `src/foldjet_engine/kernels/augmented_attention/cuda/attn_{fwd,fwd_rq,dkv,dq,dqb}.cu` -- no upstream device code is used; the live
  set is made to fit by a producer-warpgroup / consumer register split (`setmaxnreg`, build define `RSPLIT`), the same device technique the
  engine's own `anthropic_v5` rows use

## atom DiT row kernels with the atoms as the wgmma N (idea only, no code copied)

- upstream: `af3/src/atomffn90t.cuh` (the transposed atom FFN: weights as the A operand, atoms as N, gate / value products behind the previous
  squeeze) and `af3/src/atomffn90ln.cuh` (`atomQkv90LnK`: one warpgroup per projection, the weights resident in a persistent CTA)
  @ 147b299c2480468cd6f58784368d408c1cdc2853
- engine: `src/foldjet_engine/kernels/augmented_attention/cuda/sm90_atom/{post90t,pre90t}.cu`, `row90t.cuh`, `wg90t.cuh` -- written for this
  engine's weight packs, model options (UP / NOOUT / PARS / RMS / KQLN), saved tensors and bf16 roundings; no upstream device code is used
- contributors of the upstream files' history: sokrypton <so3@mit.edu> (17 + 31 commits), bio-rat <etudeofmemories8698@gmail.com> (2);
  `Co-authored-by` trailers: BIO-RAT, Stanislav S Moroz (s2-m), Zhen Cao, Danial Gharaie, and the AI agents named in the trailers (Claude,
  ChatGPT, Gemini)
