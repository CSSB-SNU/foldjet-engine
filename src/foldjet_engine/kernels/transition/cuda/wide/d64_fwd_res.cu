// D = 64 forward, weights resident in shared memory: one CTA per SM, three warpgroups of 64-row tiles. See kernels/transition_fwd_d64_res.cu.
#include "kernels/transition_fwd_d64_res.cu"
#include "launch_util.cuh"
#include <algorithm>

template <bool SAVE>
static void launch(const CUtensorMap& mx, const CUtensorMap& mwa, const CUtensorMap& mwb, const CUtensorMap& mwst, const CUtensorMap& mout,
                   const CUtensorMap& mxn, const float* gamma, const float* beta, float* rstd, float* c1, int tiles, float eps, cudaStream_t stream) {
  static const bool ready = (wide_smem_optin(reinterpret_cast<const void*>(wide_d64_fwd_res_kernel<SAVE>), R_BYTES<SAVE>, "d64 fwd res"), true);
  (void)ready;
  wide_d64_fwd_res_kernel<SAVE><<<std::min(tiles, WIDE_SMS), 128 * RWG, R_BYTES<SAVE>, stream>>>(mx, mwa, mwb, mwst, mout, mxn, gamma, beta, rstd, c1, tiles, eps);
}

void wide_d64_fwd_res_launch(const CUtensorMap& mx, const CUtensorMap& mwa, const CUtensorMap& mwb, const CUtensorMap& mwst, const CUtensorMap& mout,
                             const CUtensorMap& mxn, const float* gamma, const float* beta, float* rstd, float* c1, int tiles, float eps, bool save,
                             cudaStream_t stream) {
  (save ? launch<true> : launch<false>)(mx, mwa, mwb, mwst, mout, mxn, gamma, beta, rstd, c1, tiles, eps, stream);
}
