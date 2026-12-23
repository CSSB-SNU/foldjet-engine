// D >= 384 forward, second half, wave-balanced: out = h Ws^T + x. See kernels/squeeze_gemm_tail.cu (squeeze_gemm.cu with a tile range).
// SPDX-License-Identifier: Apache-2.0
//
// The main instance (output tile SQ_BN wide, 256 where D allows it) runs the tiles that fill whole waves of the persistent grid.
// The r leftover tiles are cut along the output columns into PP = SQ_BN / SQN_BN narrower tiles (a second instance of the same
// kernel) and dealt to the otherwise idle CTAs. Every output element accumulates over K in the same order whatever the tile
// width, so the result is bit-identical to the single-instance schedule (squeeze.cu). When the cut pieces would not fit one
// wave (r * PP > CTAs) the whole tile range runs on the main instance, i.e. exactly squeeze.cu's schedule.
#include "tmn_kernels.cuh"
using namespace tmn; using namespace tmn::sm90;
#include "wgmma_n.cuh"
#include "launch_util.cuh"

#if WIDE_D % 256 == 0                                    // a literal: squeeze_gemm token-pastes it into mma_n<SQ_BN>
#define SQ_BN 256
#define SQN_BN 128
#else
#define SQ_BN 192
#define SQN_BN 64                                          // 192 = 3 x 64 (a tile must be whole 64-column slabs: the staging layout is)
#endif
#define WAIT0 1                                           // slab released as its MMAs retire: -1.3 % / -2.7 %

#define squeeze_gemm wide_squeeze_kernel
#include "kernels/squeeze_gemm_tail.cu"
#undef squeeze_gemm

namespace sqn {                                           // the narrow instance: same kernel, SQ_BN = SQN_BN
#undef SQ_BN
#define SQ_BN SQN_BN
#include "kernels/wgmma_n_narrow.cuh"
#define squeeze_gemm wide_squeeze_narrow_kernel
#define tma_store_2d sqn_tma_store_2d
#define dsc_ sqn_dsc_
#include "kernels/squeeze_gemm_tail.cu"
#undef squeeze_gemm
#undef tma_store_2d
#undef dsc_
}  // namespace sqn

int wide_squeeze_bn() { return 256 * (WIDE_D % 256 == 0) + 192 * (WIDE_D % 256 != 0); }
int wide_squeeze_narrow_bn() { return SQN_BN; }
void wide_squeeze_launch(const CUtensorMap& mh, const CUtensorMap& mws, const CUtensorMap& mwsn, const CUtensorMap& mx,
                         const CUtensorMap& mout, int M, int H, int D, int ctas, cudaStream_t stream) {
  static const bool ready = (wide_smem_optin(reinterpret_cast<const void*>(wide_squeeze_kernel), SMEM_BYTES, "squeeze_gemm"),
                             wide_smem_optin(reinterpret_cast<const void*>(sqn::wide_squeeze_narrow_kernel), sqn::SMEM_BYTES,
                                             "squeeze_gemm (narrow)"),
                             true);
  (void)ready;
  constexpr int BN = 256 * (WIDE_D % 256 == 0) + 192 * (WIDE_D % 256 != 0), PP = BN / SQN_BN;
  const int tiles = (M / 128) * (D / BN);
  int whole = tiles / ctas * ctas;                        // tiles in whole waves
  if ((tiles - whole) * PP > ctas) whole = tiles;         // the cut leftover would not fit one wave: the plain schedule
  if (whole > 0) wide_squeeze_kernel<<<ctas, 384, SMEM_BYTES, stream>>>(mh, mws, mx, mout, M, H, D, 0, whole);
  if (whole < tiles)
    sqn::wide_squeeze_narrow_kernel<<<(tiles - whole) * PP, 384, sqn::SMEM_BYTES, stream>>>(mh, mwsn, mx, mout, M, H, D, whole * PP,
                                                                                           tiles * PP);
}
