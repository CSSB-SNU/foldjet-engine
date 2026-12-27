// Programmatic Dependent Launch (PDL) helpers for the H100 (sm_90a) extensions: two device calls and one host launch wrapper.
//
// Concept: colabfold-cuda dev/opus/TECHNIQUES.md sec. 2.2 ("issue everything independent before griddepcontrol.wait"), sokrypton/colabfold-cuda
// @ 147b299c2480468cd6f58784368d408c1cdc2853 (Beerware, Sergey Ovchinnikov; see licenses/colabfold-cuda-LICENSE.txt, contributors per
// docs/credits-colabfold-cuda.md). The launch wrapper follows our own fjepdl::launchIf of ~/ext/cf-wt/pdl af3/src/fje/pdl.cuh (3ad6b3c9;
// written by this project, not third-party code). Nothing is copied from a colabfold-cuda device kernel here.
//
// The contract of a kernel that may be launched with the attribute (a wrong chain is a silent race):
//  - fjepdl::wait() (griddepcontrol.wait: the FULL completion and memory flush of the prerequisite grid) comes before the kernel reads
//    anything an earlier kernel writes AND before it writes anything an earlier kernel may still read. Before it only work independent of
//    the stream's earlier kernels may run: shared-memory / barrier init, tensor-map prefetch, index math, and loads of data that was written
//    before the last ORDINARY launch (or the last kernel whose every thread has passed its own wait) preceding this kernel: weights, tables.
//  - every thread of the grid passes wait() before it can exit having touched global memory (a PDL kernel that never waits would let
//    its successor overtake its predecessor: the chain must stay transitive).
//  - fjepdl::trigger() (griddepcontrol.launch_dependents) only lets the next grid be scheduled earlier. It does not release any memory
//    ordering: the dependent's wait() still blocks until this grid has completed and flushed.
//  - both device calls are no-ops in a grid launched WITHOUT the attribute. A kernel launched with the attribute after a kernel that is not
//    PDL-aware (cuBLAS, a torch op, any ordinary launch) just sees its predecessor's implicit trigger at block exit: it degrades to
//    (nearly) an ordinary launch and stays correct.
// With pdl = false the launch has no attribute: the same kernel, the same values.
#pragma once
#include <cuda_runtime.h>
#include <utility>

namespace fjepdl {

__device__ __forceinline__ void wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// A hint, no value: the line holding p is pulled into L2. Safe before wait() for data an earlier kernel may still be writing
// (L2 is the coherence point; nothing is cached in L1 or in registers).
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// k<<<grid, block, smem, st>>>(args...), with cudaLaunchAttributeProgrammaticStreamSerialization when `pdl`. Returns the launch error.
template <class... KA, class... A>
inline cudaError_t launch(bool pdl, void (*k)(KA...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, A&&... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, k, ((KA)std::forward<A>(args))...);
}

}  // namespace fjepdl
