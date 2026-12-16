// SPDX-License-Identifier: Apache-2.0
// Fused plane contraction + gate / projection preactivation gradients of the wide training backward, with a 64 x 64 output tile:
// the form of contract_gp_*.cu (128 x 128 tiles) for L % 128 == 64. One warpgroup (one CTA) owns one 64 x 64 tile of one channel
// plane of dl or dr, contracts over L in 64-token steps out of a CONTRACT_SLOTS-deep TMA ring, and turns the accumulator d into
//   dp = (d * m) sigmoid(g),  dg = (d * m) p sigmoid(g) (1 - sigmoid(g))
// in shared memory (the arithmetic of contract_gp_d384_l384.cu's epilogue), so dl / dr are never written. The tile's gate, projection
// and mask boxes are requested before the contraction and land behind it. Several CTAs share an SM and cover each other's loads.
#include "tmn_kernels.cuh"
using namespace tmn;using namespace tmn::sm90;using bf=__nv_bfloat16;
#include "wgmma_off.cuh"  // mma64_off

#ifndef GP_DIR          // 0 = bidirectional (H = 2D, both halves); 1 / 2 = single-direction outgoing / incoming (H = D)
#define GP_DIR 0
#endif
#ifndef CONTRACT_SLOTS
#define CONTRACT_SLOTS 3
#endif
#ifndef MIN_BLOCKS
#define MIN_BLOCKS 3
#endif
constexpr int D=WIDTH,H=(GP_DIR ? 1 : 2)*D,STAGE=16384,SLOTS=CONTRACT_SLOTS,EPI=STAGE*SLOTS,BAR=EPI+24576;
constexpr int HALF_CH=GP_DIR ? 0 : D;   // channel offset of the incoming half in pre / gp
struct Params {CUtensorMap a[4],b[4],premap,maskmap,outmap[4];int N;};

template<int MODE> TMN_DEVI void load_input(const Params& p,uint8_t* sm,uint64_t* bar,int ch,int mi,int ni,int it){
 constexpr int TA=MODE==1,TB=MODE!=2;
 const int slot=it%SLOTS,ki=it*64;
 mbar_arrive_expect_tx(bar+slot,STAGE);
 tma_load_2d(sm+slot*STAGE,p.a+MODE,bar+slot,TA?mi:ki,ch*p.N+(TA?ki:mi));
 tma_load_2d(sm+slot*STAGE+8192,p.b+MODE,bar+slot,TB?ni:ki,ch*p.N+(TB?ki:ni));
}

template<int MODE> TMN_DEVI void run(const Params& p,uint8_t* sm,uint64_t* bar,int ch,int mi,int ni){
 constexpr int TA=MODE==1,TB=MODE!=2,SIDE=(MODE==1||MODE==3),HALF=(MODE>=2);
 const int tid=threadIdx.x,lane=tid%32,warp=tid/32,steps=p.N/64,outch=ch+HALF*HALF_CH;
 if(tid==0){
  for(int it=0;it<SLOTS && it<steps;++it)load_input<MODE>(p,sm,bar,ch,mi,ni,it);
  const int rank=SIDE*(H/32)+outch/32,pc=outch%32;
  mbar_arrive_expect_tx(bar+SLOTS,24576);
  tma_load_2d(sm+EPI,&p.premap,bar+SLOTS,ni,(rank*64+pc)*p.N+mi);
  tma_load_2d(sm+EPI+8192,&p.premap,bar+SLOTS,ni,(rank*64+pc+32)*p.N+mi);
  tma_load_2d(sm+EPI+16384,&p.maskmap,bar+SLOTS,ni,mi);
 }
 float v[32]={};
 int slot=0,phase=0;
 for(int it=0;it<steps;++it){
  mbar_wait(bar+slot,phase);
  fence_regs(v);wgmma_fence();
  static_for<4>([&](auto kk){constexpr int k=decltype(kk)::value;
   mma64_off<k*(TA?2048:32),k*(TB?2048:32),TA,TB>(v,smem_desc(smem_u32(sm+slot*STAGE),TA?8192:16,1024,1),smem_desc(smem_u32(sm+slot*STAGE+8192),TB?8192:16,1024,1),it>0||k>0);
  });
  wgmma_commit();wgmma_wait<1>();fence_regs(v);
  if(it>0){   // step it - 1 has retired in every warp: its slot takes step it - 1 + SLOTS
   __syncthreads();
   if(tid==0 && it-1+SLOTS<steps)load_input<MODE>(p,sm,bar,ch,mi,ni,it-1+SLOTS);
  }
  if(++slot==SLOTS){slot=0;phase^=1;}
 }
 wgmma_wait<0>();fence_regs(v);
 mbar_wait(bar+SLOTS,0);__syncthreads();
 uint8_t* e=sm+EPI;
 static_for<16>([&](auto jj){constexpr int j=decltype(jj)::value*2;
  int r=warp*16+lane/4+8*((j/2)&1),c=(j/8)*16+2*(lane%4)+8*((j/2)%4/2);
  uint32_t off=swz128(r,c*2);
  uint32_t raw=pack_bf16(v[j],v[j+1]),masked,mask=*reinterpret_cast<uint32_t*>(e+16384+off);
  asm("mul.rn.bf16x2 %0,%1,%2;":"=r"(masked):"r"(raw),"r"(mask));
  uint32_t gr=*reinterpret_cast<uint32_t*>(e+off),pr=*reinterpret_cast<uint32_t*>(e+8192+off);
  float ga=math::sigmoid(bf16lo(gr)),gb=math::sigmoid(bf16hi(gr)),pa=bf16lo(pr),pb=bf16hi(pr);
  *reinterpret_cast<uint32_t*>(e+off)=pack_bf16(bf16lo(masked)*ga,bf16hi(masked)*gb);
  *reinterpret_cast<uint32_t*>(e+8192+off)=pack_bf16(((bf16lo(masked)*pa)*ga)*(1.f-ga),((bf16hi(masked)*pb)*gb)*(1.f-gb));
 });
 fence_proxy_async();__syncthreads();
 if(tid==0){
  for(int g=0;g<2;++g)
   asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%2,%3}],[%1];"::"l"(p.outmap+2*SIDE+g),"r"(smem_u32(e+g*8192)),"r"(ni),"r"(outch*p.N+mi):"memory");
  tma_store_commit();tma_store_wait_all();
 }
}
extern "C" __global__ __launch_bounds__(128,MIN_BLOCKS)
void mw_wide_gp_t64(__grid_constant__ const Params p){
 extern __shared__ __align__(1024) uint8_t sm[];auto bar=reinterpret_cast<uint64_t*>(sm+BAR);
 const int tiles=p.N/64,per=2*D*tiles*tiles;
 const int half=GP_DIR ? GP_DIR-1 : blockIdx.x/per,rem=blockIdx.x%per,ch=rem/(2*tiles*tiles),mode=2*half+rem%2,tile=(rem/2)%(tiles*tiles);
 const int mi=(tile/tiles)*64,ni=(tile%tiles)*64;
 if(threadIdx.x==0){for(int i=0;i<=SLOTS;++i)mbar_init(bar+i,1);fence_barrier_init();}__syncthreads();
 if(mode==0)run<0>(p,sm,bar,ch,mi,ni);
 else if(mode==1)run<1>(p,sm,bar,ch,mi,ni);
 else if(mode==2)run<2>(p,sm,bar,ch,mi,ni);
 else run<3>(p,sm,bar,ch,mi,ni);
}
