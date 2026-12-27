# Credits: colabfold-cuda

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
