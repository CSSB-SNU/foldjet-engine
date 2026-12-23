# kernels/trimul_inproj/cuda/h100_b200style_unpad_mlp.py

## module

- (2026-12-24, x4ef2): the frozen unpadded D256 backward's three memory-bound row kernels with more bytes in flight, as an additive unit (``FJ_TM_MEMBWD``, default on, ``0`` restores
  ``h100_b200style_unpad._unit_skip``, which is unchanged): gate backward = a warp per live row (key < R), the rows' loads issued before the first is computed, S1 / S2 written by lane 0 in the
  old segmented-shuffle order (no atomics, no S1 / S2 zeroing: ``torch.empty``); LN_out backward = the 8 channel rows of a warp loaded before the first is computed; LN_in backward = a warp
  per live row, 2 rows in flight, a grid of 2 CTAs / SM (the skip unit's 592-block grid was 1.1 waves), reading the saved interleaved [M, 2] (mean, rstd) statistics directly (the
  ``xs.t().contiguous()`` copy kernel is gone). None makes the weight-gradient partial sums the frozen route discards. y / dx bit-identical to the skip route
  (``tests/gpu/test_trimul_unpadded_frozen.py::test_frozen_membwd_is_bit_identical``, L160 / 195 / 201 / 208, both directions, partial masks).
  Isolated at R = 200 / Lp = 256 (CUDA graph, alternating, spread <= 0.1 us): gate 49.4 -> 39.8 us, LN_out 39.0 -> 25.6, LN_in 36.4 -> 30.2 (live bytes 2.4-2.7 TB/s). Real ef2inv step
  (3 process pairs x 3 designs, alternating): 122.12 -> 117.86 ms/step (1.036x; spread 0.03 ms), steady util 99.97 %.
- Tried and dropped (2026-12-24, x4ef2): the dt GEMM with the LN_out backward in its epilogue at D256 (``h100_b200style_dtl`` re-instanced at K = 256, bit-identical): 118.48 vs
  118.97 ms/step against the arm above (3 process pairs, run-to-run drift 1.7 ms), i.e. no measurable gain over cuBLAS dt + the LN_out kernel above; not kept.
- Tried and dropped (2026-12-24, z3ef2), measured on the real ef2inv step, nothing kept (patch of the PDL arm: ``~/kw-z3ef2/pdl_experiment.patch``):
  * programmatic dependent launch (cuLaunchKernelEx serialisation attribute + ``griddepcontrol.wait`` first, the three row kernels as a separate additive unit): profiled 4-replay wall
    439.5 / 433.1 ms (base) vs 440.0 / 433.9 ms (PDL), alternating in one job: no gain. The frozen backward chain is already gapless in the graph (inter-kernel gaps -0.3..0.4 us); its
    predecessors are cuBLAS kernels that never trigger early, so a secondary-only PDL overlaps nothing. Remaining graph gaps (1.8 ms / step) sit in cuDNN SDPA (memset + dot_do_o, ~5 us x 80).
  * dxn GEMM 49 -> 61 us: not an ordering / L2 problem. It reads the live dcat (R*R*1280 bf16 = 102 MB) + writes dxn: 52 us with an L2-warm repeat, 58 us after a 256 MB flush, 57.5 us
    reading a just-written dcat (isolated, kernel durations), 61 us in the step (dirty k1wb lines written back meanwhile): ~2.0 TB/s of live bytes, i.e. HBM-bound.
  * the two contraction GEMMs interleaved in channel chunks so that the dt chunk stays in L2: 56.7 us (2 bmm) vs 61.5 (2 chunks) / 72.2 (4) / 95.3 (8): slower (launch / wave cost); a merged
    custom kernel (shared dt read, ~11 us / call = ~1 ms / step) was not written.
