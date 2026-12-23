// D = 256 inference forward, native 64-row design: launcher of kernels/transition_fwd_d256_t64.cu (two CTAs per SM, persistent over 64-row tiles).
#include "kernels/transition_fwd_d256_t64.cu"
#include "launch_util.cuh"

void wide_d256_t64_launch(const CUtensorMap& mx, const CUtensorMap& mwa, const CUtensorMap& mwb, const CUtensorMap& mwst, const float* gamma,
                          const float* beta, const __nv_bfloat16* xin, __nv_bfloat16* out, int tiles, float eps, cudaStream_t stream) {
  static const bool ready = (wide_smem_optin(reinterpret_cast<const void*>(transition_fwd_t64), SMEM_BYTES, "d256 t64 fwd"), true);
  (void)ready;
  const int grid = tiles < 2 * WIDE_SMS ? tiles : 2 * WIDE_SMS;
  transition_fwd_t64<<<grid, 128, SMEM_BYTES, stream>>>(mx, mwa, mwb, mwst, gamma, beta, xin, out, tiles, eps);
}
