# Version history: `foldjet_engine.modules.mpnn.ligand`

Each entry: `- **N** (date): text`.

## LigandMPNN

### class version

- **1** (2026-12-07): the teacher-forced scoring path of dauparas/LigandMPNN (`ligandmpnn_v_32_{005,010,020,030}_{25,16}`): ligand-atom
  features, the atom-pair layers (`DecLayerJ`), the residue <- ligand-atom context layers, the shared ProteinMPNN encoder / decoder.
  PyTorch reference equals the original run in fp64 to ~2e-15 (mean |dlogp|) with `distance_epsilon=1e-6`.

### triton

- **1** (2026-12-07): the atom-pair feature chain (`kernels/mpnn_ligand_pair`) and the ligand-layer message (`kernels/mpnn_ligand_message`,
  followed by the existing transition kernel) as Triton kernels; their backward is a PyTorch recompute. The shared encoder, decoder and edge
  features run their existing Triton kernels at 32 neighbours.
