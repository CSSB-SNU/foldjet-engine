// SPDX-License-Identifier: Apache-2.0
// Gate / projection preactivation gradients of the wide training backward at L % 128 == 64. The fused contraction kernels
// (contract_gp_*.cu) contract in 128 x 128 tiles of a pair plane, which an odd multiple of 64 does not have; there the two
// plane gradients come from cuBLAS (written into the output planes of W_l and W_r) and this kernel turns them, in place, into
//   dp = (d * m) sigmoid(g),  dg = (d * m) p sigmoid(g) (1 - sigmoid(g))
// with the arithmetic of contract_gp_d384_l384.cu's epilogue. It works on runs of 8 pair tokens of one channel plane: no tile
// of the pair plane appears, so nothing depends on L beyond L^2 % 8 == 0.
#include "tmn_kernels.cuh"
using namespace tmn;using namespace tmn::sm90;using bf=__nv_bfloat16;
#ifndef GP_DIR          // 0 = bidirectional (H = 2D planes per side); 1 = single direction (H = D)
#define GP_DIR 0
#endif
constexpr int H=(GP_DIR ? 1 : 2)*WIDTH;
struct Params {const bf* pre;const bf* mask;bf* gp[4];int M;};

TMN_DEVI void pair2(uint32_t& d,uint32_t& g,uint32_t pr,uint32_t mask){
 uint32_t masked;
 asm("mul.rn.bf16x2 %0,%1,%2;":"=r"(masked):"r"(d),"r"(mask));
 float ga=math::sigmoid(bf16lo(g)),gb=math::sigmoid(bf16hi(g)),pa=bf16lo(pr),pb=bf16hi(pr);
 d=pack_bf16(bf16lo(masked)*ga,bf16hi(masked)*gb);
 g=pack_bf16(((bf16lo(masked)*pa)*ga)*(1.f-ga),((bf16hi(masked)*pb)*gb)*(1.f-gb));
}

extern "C" __global__ __launch_bounds__(256)
void mw_wide_gp_epilogue(__grid_constant__ const Params p){
 const int plane=blockIdx.y,side=plane/H,c=plane%H,runs=p.M/8;
 const size_t M=p.M,row=size_t(side*(H/32)+c/32)*64+c%32;
 const uint4* gate=reinterpret_cast<const uint4*>(p.pre+row*M);
 const uint4* proj=reinterpret_cast<const uint4*>(p.pre+(row+32)*M);
 const uint4* mask=reinterpret_cast<const uint4*>(p.mask);
 uint4* dp=reinterpret_cast<uint4*>(p.gp[2*side]+size_t(c)*M);
 uint4* dg=reinterpret_cast<uint4*>(p.gp[2*side+1]+size_t(c)*M);
 for(int i=blockIdx.x*256+threadIdx.x;i<runs;i+=gridDim.x*256){
  uint4 d=dp[i],g=__ldcs(gate+i),q=__ldcs(proj+i),m=__ldg(mask+i);
  pair2(d.x,g.x,q.x,m.x);pair2(d.y,g.y,q.y,m.y);pair2(d.z,g.z,q.z,m.z);pair2(d.w,g.w,q.w,m.w);
  dp[i]=d;dg[i]=g;
 }
}
