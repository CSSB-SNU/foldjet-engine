// D = 256 backward tail for FROZEN weights: dxln.cu's d_xn GEMM + LayerNorm backward + residual without the dgamma / dbeta partials
// (kernels/dxn_lnbwd_frozen.cu). Same tile plan as dxln.cu (COLS 2, 4 stages, dx staged with stmatrix + TMA store); dx bit-identical.
#define DW WIDE_D
#define COLS 2
#define NSTAGE 4
#define STGDX 1
#define TBK 64
#define WAIT0 1
#define dxn_lnbwd wide_dxln_frozen_kernel
#include "kernels/dxn_lnbwd_frozen.cu"
#include "launch_util.cuh"

void wide_dxln_frozen_launch(const CUtensorMap& mdab, const CUtensorMap& mwabt, const CUtensorMap& mx, const CUtensorMap& mdx, const __nv_bfloat16* x,
                             const __nv_bfloat16* dy, __nv_bfloat16* dx, const float* gamma, const float* rstd, const float* c1, int M, int ctas,
                             cudaStream_t stream) {
  static const bool ready = (wide_smem_optin(reinterpret_cast<const void*>(wide_dxln_frozen_kernel), SMEM_BYTES, "dxn_lnbwd frozen"), true);
  (void)ready;
  wide_dxln_frozen_kernel<<<ctas, 384, SMEM_BYTES, stream>>>(mdab, mwabt, mx, mdx, x, dy, dx, gamma, rstd, c1, M);
}
