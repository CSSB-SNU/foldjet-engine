# Licence corrections to published releases

Found in a credit and licence audit on 2026-12-09. The repository (`main`) is corrected; the published files cannot be changed,
so this page records what they carry and what applies to them.

## miniworld-engine 2.3.0 - 2.3.12 and 2.4.0: AlphaFold 3 v3.0.1 code under CC BY-NC-SA 4.0

`miniworld_engine/architecture/diffusion/augmentation.py` in these releases holds a dense-layout augmentation derived from
AlphaFold 3 v3.0.1 through xfold (its header: Copyright 2024 xfold authors, Copyright 2024 DeepMind Technologies Limited,
"derived from AlphaFold 3, CC BY-NC-SA 4.0"). That part is under CC BY-NC-SA 4.0 (non-commercial, share-alike), which the
package metadata (`MIT AND Apache-2.0 AND BSD-3-Clause`) and the bundled notices did not say. The same file also holds
Apache-2.0 code of Protenix (Copyright 2024 ByteDance) and OpenDDE (Copyright 2026 Aureka AI Research), and
`miniworld_engine/architecture/tensor_layout.py` Apache-2.0 Protenix code; neither was listed in the bundled notices.
The code was removed in 2.4.2: use 2.4.2 or later, or foldjet-engine.

DeepMind re-licensed the AlphaFold 3 code from CC BY-NC-SA 4.0 to Apache-2.0 in commit `7b197fe` (2026-06-09, first tag
v3.0.3; the weights' terms are unchanged). The AlphaFold 3 source of this part, `random_rotation` and `random_augmentation` in
`src/alphafold3/model/network/diffusion_head.py`, is unchanged from v3.0.1 to v3.0.5, so the same code is now available under
Apache-2.0 from v3.0.3. The copies in these releases came from v3.0.1 and carry its CC BY-NC-SA header.

## miniworld-engine and foldjet-engine 1.0.0 - 1.0.1: notices not bundled

- From miniworld-engine 2.5.0, `modules/mpnn/` implements ProteinMPNN (https://github.com/dauparas/ProteinMPNN, MIT, Copyright (c) 2022 Justas Dauparas).
- The portable Triton attention kernels (`kernels/{augmented_attention,bias_only_attention,triangle_attention}/triton/`) and the
  Triton LayerNorm (`kernels/layernorm/triton/main.py`), in every release, follow the Triton fused-attention and layer-norm tutorials
  (https://github.com/triton-lang/triton, MIT, Copyright 2018-2020 Philippe Tillet, 2020-2022 OpenAI).
- `kernels/integrations/opm_train.py` (in the releases that have it) carries a Triton prologue modified from Anthropic's
  uplifting-biomolecular-modeling (`common/opt_core/opt_core/ops/msa_opm/__init__.py`, Apache-2.0, Copyright 2026 Anthropic,
  PBC); the Apache-2.0 licence text and Anthropic's NOTICE were bundled, the file was not listed.
- `modules/pair_embed.py` (La-Proteina, Apache-2.0, NVIDIA) was not credited.

These releases did not bundle the ProteinMPNN or Triton licence texts, and the kernels wheels carried an older copy of the
notices. Those parts are under their MIT licences (texts: `licenses/ProteinMPNN-LICENSE.txt`, `licenses/Triton-LICENSE.txt`
in the repository); the next release bundles them, and the kernels wheels take the repository's current licence files.
