// dxln_frozen.cu with a dedicated epilogue warpgroup (kernels/dxn_lnbwd_frozen_epi.cu): 640 threads, 4 stages. Same launch signature and boxes as
// dxln_frozen.cu (bind_d256_frozen.cu binds it unchanged: the x box is the 64 x 64 one, B boxes 128 rows). dx bit-identical.
#define DW WIDE_D
#ifndef EPI_NSTAGE
#define EPI_NSTAGE 4
#endif
#define NSTAGE EPI_NSTAGE
#define TBK 64
#define dxn_lnbwd wide_dxln_frozen_epi_kernel
#include "kernels/dxn_lnbwd_frozen_epi.cu"
#include "launch_util.cuh"

void wide_dxln_frozen_launch(const CUtensorMap& mdab, const CUtensorMap& mwabt, const CUtensorMap& mx, const CUtensorMap& mdx, const __nv_bfloat16* x,
                             const __nv_bfloat16* dy, __nv_bfloat16* dx, const float* gamma, const float* rstd, const float* c1, int M, int ctas,
                             cudaStream_t stream) {
  static const bool ready = (wide_smem_optin(reinterpret_cast<const void*>(wide_dxln_frozen_epi_kernel), SMEM_BYTES, "dxn_lnbwd frozen epi"), true);
  (void)ready;
  wide_dxln_frozen_epi_kernel<<<ctas, 640, SMEM_BYTES, stream>>>(mdab, mwabt, mx, mdx, x, dy, dx, gamma, rstd, c1, M);
}
