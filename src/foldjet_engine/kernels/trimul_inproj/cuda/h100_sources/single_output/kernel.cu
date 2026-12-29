// SPDX-License-Identifier: Apache-2.0
// Single-direction training extension of Anthropic Hopper TMA/WGMMA primitives.
// A CTA owns 64 rows and accumulates both parameter gradients on chip.
// Only dGate (B7 consumer) and dTri (contraction consumer) leave the CTA.
#include "common_recompute.cuh"
using bf=__nv_bfloat16;
constexpr int XN=0,TRI=16384,NORM=32768,DY=49152,DP=65536,DG=81920,DN=98304,WP=114688,WG=147456;
// second input set (xn, tri, dy of the next tile, TMA-prefetched while the current tile computes): 49152 B behind mu / rs
#ifndef B1_LNI
#define B1_LNI 2
#endif
#ifndef B1_VEC
#define B1_VEC 1
#endif
#ifndef B1_PK
#define B1_PK 1
#endif
// B1_LNCF: the LayerNorm passes of the transposed tri tile (TMA 128B swizzle, row = channel, 64 tokens = 128 B per row) without bank conflicts.
// Old mapping: lane = channel (c = lane + 32 k) of ONE token per instruction: the 32 rows of that access share one 16-byte granule position
// after the swizzle xor, so the lanes cover only 8 banks (4-way conflict, also on the transposed write-back). New mapping, same channels
// per lane (so the dgamma / dbeta accumulators stay 4 + 4 registers): lane (g = lane / 8, cl = lane % 8) reads, for its channel
// c = lane + 32 m, the token PAIR T = (g + u) % 4 of the warp's 8 tokens in step u, as one 32-bit word. The four groups of a warp hit four
// different words of the granule and the eight lanes of a group eight different granules: 32 distinct banks. The per-token sums are formed
// as 4 terms per lane and reduced over the 8 lanes of a group, then over the four groups (red_slots): the same fp32 sums in another order.
#ifndef B1_LNCF
#define B1_LNCF 3  // bit 0: forward LayerNorm pass, bit 1: backward LayerNorm pass (ablation switches; 0 = the lane = channel passes)
#endif
constexpr int XN2=181248,TRI2=XN2+16384,DY2=TRI2+16384;
constexpr int SMEM=DY2+16384;
#if MASTER_FP32
using MasterDW=float;
TMN_DEVI float master_value(float v){return v;}
#else
using MasterDW=bf;
TMN_DEVI bf master_value(float v){return __float2bfloat16_rn(v);}
#endif
// Per-CTA partial: 16384 dW_og + 16384 dW_o + 128 dgamma_out + 128 dbeta_out, and for the AlphaFold 2 (_c1) kernels 128 db_og +
// 128 db_o -- the column sums of the two preactivation gradients, which ARE the bias gradients.
constexpr int PART_PLAIN=33024,PART_BIAS=33280;
struct Params {
 CUtensorMap xn,tri,dy,wp,wg,dg,dt,dsm;  // dsm: the dropout scale rows [B L, 128] (single_b1_split)
 const bf* x;const bf* ds;const float* gamma;const float* beta;
 bf* y;MasterDW* dwg;MasterDW* dwp;float* dgamma;float* dbeta;float* partial;int M,L;
 // AlphaFold 2 (_c1 kernels only; null elsewhere): the gating-linear and output-projection constants [128] fp32 added to the
 // recomputed preactivations, and the two gradients their column sums are.
 const float *bias_og,*bias_o;float *dbias_og,*dbias_o;
};
TMN_DEVI int pos(int r,int c){return (c/64)*8192+swz128(r,(c%64)*2);}
TMN_DEVI float val(uint8_t* sm,int r,int c){return __bfloat162float(*reinterpret_cast<bf*>(sm+pos(r,c)));}
TMN_DEVI void set(uint8_t* sm,int r,int c,float v){*reinterpret_cast<bf*>(sm+pos(r,c))=__float2bfloat16_rn(v);}
// two adjacent columns (c even) as one 32-bit shared access: the same bytes as two scalar accesses
TMN_DEVI uint32_t val2(uint8_t* sm,int r,int c){return *reinterpret_cast<uint32_t*>(sm+pos(r,c));}
TMN_DEVI void set2(uint8_t* sm,int r,int c,float a,float b){__nv_bfloat162 v=__floats2bfloat162_rn(a,b);*reinterpret_cast<__nv_bfloat162*>(sm+pos(r,c))=v;}
// P[u][h]: this lane's partial for token (8 warp + 2 ((g + u) % 4) + h) of the warp; after the call every lane holds the full 32-lane sums of its slots
TMN_DEVI void red_slots(float (&P)[4][2],int g){
#pragma unroll
 for(int k=1;k<=4;k<<=1){
#pragma unroll
  for(int u=0;u<4;++u){P[u][0]+=__shfl_xor_sync(0xffffffff,P[u][0],k);P[u][1]+=__shfl_xor_sync(0xffffffff,P[u][1],k);}}
 // group g ^ 1: its slot u' holds the token my slot u holds when u' = u - 1 (g even) / u + 1 (g odd); the sender sorts by the receiver's slot
 float R[4][2];const bool odd=g&1;
#pragma unroll
 for(int r=0;r<4;++r){R[r][0]=odd?P[(r+3)&3][0]:P[(r+1)&3][0];R[r][1]=odd?P[(r+3)&3][1]:P[(r+1)&3][1];}
#pragma unroll
 for(int r=0;r<4;++r){P[r][0]+=__shfl_xor_sync(0xffffffff,R[r][0],8);P[r][1]+=__shfl_xor_sync(0xffffffff,R[r][1],8);}
 // group g ^ 2: slot u' = u + 2
#pragma unroll
 for(int r=0;r<4;++r){R[r][0]=P[(r+2)&3][0];R[r][1]=P[(r+2)&3][1];}
#pragma unroll
 for(int r=0;r<4;++r){P[r][0]+=__shfl_xor_sync(0xffffffff,R[r][0],16);P[r][1]+=__shfl_xor_sync(0xffffffff,R[r][1],16);}
}
// pos(r, lane + 32 m) for compile-time m, g = lane / 8, cl = lane % 8: only the granule xor depends on the token
TMN_DEVI int lpos(int tok,int g,int cl,int m){return (m>>1)*8192+tok*128+(((g+4*(m&1))^(tok&7))<<4)+cl*2;}
template<int N> TMN_DEVI void sum_n(float (&a)[N]){
#pragma unroll
 for(int k=16;k;k>>=1){
#pragma unroll
  for(int q=0;q<N;++q)a[q]+=__shfl_xor_sync(0xffffffff,a[q],k);}}
TMN_DEVI float sum(float v){for(int k=16;k;k>>=1)v+=__shfl_xor_sync(0xffffffff,v,k);return v;}
TMN_DEVI int rr(int j){return (threadIdx.x/32%4)*16+threadIdx.x%32/4+8*((j/2)&1);}
TMN_DEVI int cc(int j){return j/8*16+2*(threadIdx.x%4)+8*(j/2%4/2)+j%2;}
TMN_DEVI void project(float (&v)[32],uint8_t* a,uint8_t* b){
 int wi=threadIdx.x/128;fence_regs(v);wgmma_fence();
 static_for<8>([&](auto kk){constexpr int k=decltype(kk)::value;
 mma_dgrad(v,smem_desc(smem_u32(a+(k/4)*8192+(k%4)*32),16,1024,1),smem_desc(smem_u32(b+wi*16384+(k/4)*8192+(k%4)*32),16,1024,1),k>0);
 });wgmma_commit();wgmma_wait<0>();fence_regs(v);
}
TMN_DEVI void weight(float (&v)[64],uint8_t* a,uint8_t* b,bool add){
 int wi=threadIdx.x/128;fence_regs(v);wgmma_fence();
 static_for<4>([&](auto kk){constexpr int k=decltype(kk)::value;
 mma_ss128(v,smem_desc(smem_u32(a+wi*8192+k*2048),16,1024,1),smem_desc(smem_u32(b+k*2048),8192,1024,1),add||k>0);
 });wgmma_commit();wgmma_wait<0>();fence_regs(v);
}
TMN_DEVI void stmap(const CUtensorMap* map,const void* src,int c,int r){asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%2,%3}],[%1];"::"l"(map),"r"(smem_u32(src)),"r"(c),"r"(r):"memory");}
// BIAS: AlphaFold 2's gating-linear / output-projection constants on the recomputed preactivations, and (backward) their column sums.
// A separate instantiation, so the bias-free kernels keep their instruction stream.
// RES=false (``residual=False``): the forward writes the UPDATE, not x + update, so it is rounded once to its own magnitude; the
// caller keeps the pair stream in fp32 and adds there.  A separate instantiation, so the residual member is unchanged.
template<bool FWD,bool BIAS=false,int PART=PART_PLAIN,bool RES=true> TMN_DEVI void body(const Params& p,uint8_t* sm,uint64_t* bar){
 int tid=threadIdx.x,wi=tid/128,lane=tid%32,warp=tid/32;
 float* mu=reinterpret_cast<float*>(sm+180224);float* rs=mu+64;
 float dwg[64]={},dwp[64]={},gg[4]={},bb[4]={};
 float dbog=0.f,dbo=0.f;   // BIAS, backward: this thread's running column sums of dG / dP
 // BIAS: the two [128] constants staged once per CTA past the kernel's shared memory (the host asks for the extra kilobyte on a _c1
 // launch and on nothing else), so the recompute reads them from shared on every row tile instead of from global
 float* sBiasO=reinterpret_cast<float*>(sm+SMEM);float* sBiasOG=sBiasO+128;
 if constexpr(BIAS){if(tid<128){sBiasO[tid]=p.bias_o[tid];sBiasOG[tid]=p.bias_og[tid];}}
 if(tid==0){mbar_init(bar,1);mbar_init(bar+1,1);mbar_init(bar+2,1);fence_barrier_init();}__syncthreads();
 if(tid==0){mbar_arrive_expect_tx(bar,65536);for(int n=0;n<2;++n)for(int k=0;k<2;++k){
 tma_load_2d(sm+WP+n*16384+k*8192,&p.wp,bar,k*64,n*64);
 tma_load_2d(sm+WG+n*16384+k*8192,&p.wg,bar,k*64,n*64);}}
 mbar_wait(bar,0);__syncthreads();
 // first tile of this CTA into input set 0
 if(tid==0&&(int)blockIdx.x<p.M/64){mbar_arrive_expect_tx(bar+1,FWD?32768:49152);
  for(int k=0;k<2;++k){tma_load_2d(sm+XN+k*8192,&p.xn,bar+1,k*64,blockIdx.x*64);if constexpr(!FWD)tma_load_2d(sm+DY+k*8192,&p.dy,bar+1,k*64,blockIdx.x*64);}
  tma_load_2d(sm+TRI,&p.tri,bar+1,blockIdx.x*64,0);}
 int iteration=0;
 for(int tile=blockIdx.x;tile<p.M/64;tile+=gridDim.x,++iteration){int row=tile*64;
  uint8_t* const sXN=sm+((iteration&1)?XN2:XN);uint8_t* const sTRI=sm+((iteration&1)?TRI2:TRI);uint8_t* const sDY=sm+((iteration&1)?DY2:DY);
  // the next tile's xn / tri / dy go to the other input set now; its previous user (tile iteration - 1) finished (end of its loop body)
  if(tid==0&&tile+(int)gridDim.x<p.M/64){const int nb=(iteration+1)&1,nrow=(tile+gridDim.x)*64;uint64_t* nbar=bar+1+nb;
   mbar_arrive_expect_tx(nbar,FWD?32768:49152);
   for(int k=0;k<2;++k){tma_load_2d(sm+(nb?XN2:XN)+k*8192,&p.xn,nbar,k*64,nrow);if constexpr(!FWD)tma_load_2d(sm+(nb?DY2:DY)+k*8192,&p.dy,nbar,k*64,nrow);}
   tma_load_2d(sm+(nb?TRI2:TRI),&p.tri,nbar,nrow,0);}
  mbar_wait(bar+1+(iteration&1),(iteration>>1)&1);__syncthreads();
  // batched samples (M = B L L, tokens b-major): the 64-row tile lies in
  // sample s = row / L^2, whose dropout scale is rows s L .. s L + L - 1
  const bf* const ds_rows=p.ds+((size_t)(row/(p.L*p.L))*p.L+(row%p.L))*128;  // (row + r) % L = row % L + r: L % 64 == 0, r < 64
#if (B1_LNCF&1)
  {const int g=lane>>3,cl=lane&7;
   const uint8_t* const tb=sTRI+lane*128+((warp^cl)<<4);  // + 4096 m + 4 T: word of the token pair T of the channel lane + 32 m
   uint32_t w[4][4];float P[4][2]={};
   #pragma unroll
   for(int m=0;m<4;++m){
    #pragma unroll
    for(int u=0;u<4;++u){w[m][u]=*reinterpret_cast<const uint32_t*>(tb+m*4096+((g+u)&3)*4);P[u][0]+=__uint_as_float(w[m][u]<<16);P[u][1]+=__uint_as_float(w[m][u]&0xffff0000u);}}
   red_slots(P,g);
   float mean[4][2],Q[4][2]={};
   #pragma unroll
   for(int u=0;u<4;++u){mean[u][0]=P[u][0]/128.f;mean[u][1]=P[u][1]/128.f;}
   #pragma unroll
   for(int m=0;m<4;++m){
    #pragma unroll
    for(int u=0;u<4;++u){float a=__uint_as_float(w[m][u]<<16)-mean[u][0],b=__uint_as_float(w[m][u]&0xffff0000u)-mean[u][1];Q[u][0]+=a*a;Q[u][1]+=b*b;}}
   red_slots(Q,g);
   float inv[4][2];
   #pragma unroll
   for(int u=0;u<4;++u){inv[u][0]=rsqrtf(Q[u][0]/128.f+1e-5f);inv[u][1]=rsqrtf(Q[u][1]/128.f+1e-5f);}
   if(lane==0){  // group 0: slot u = token pair u
    #pragma unroll
    for(int u=0;u<4;++u){mu[warp*8+2*u]=mean[u][0];rs[warp*8+2*u]=inv[u][0];mu[warp*8+2*u+1]=mean[u][1];rs[warp*8+2*u+1]=inv[u][1];}}
   #pragma unroll
   for(int m=0;m<4;++m){const float ga=p.gamma[lane+m*32],be=p.beta[lane+m*32];
    #pragma unroll
    for(int u=0;u<4;++u){const int t=warp*8+2*((g+u)&3);
     *reinterpret_cast<bf*>(sm+NORM+lpos(t,g,cl,m))=__float2bfloat16_rn((__uint_as_float(w[m][u]<<16)-mean[u][0])*inv[u][0]*ga+be);
     *reinterpret_cast<bf*>(sm+NORM+lpos(t+1,g,cl,m))=__float2bfloat16_rn((__uint_as_float(w[m][u]&0xffff0000u)-mean[u][1])*inv[u][1]*ga+be);}}
  }
  __syncthreads();fence_proxy_async();__syncthreads();
#elif B1_LNI>1
  // B1_LNI independent rows (r, r + 8, ...) of this warp per pass: the same per-row arithmetic and shuffle order, the chains interleaved
  for(int r0=warp;r0<64;r0+=8*B1_LNI){float v[B1_LNI][4],s[B1_LNI],mean[B1_LNI],vv[B1_LNI],inv[B1_LNI];
   #pragma unroll
   for(int q=0;q<B1_LNI;++q){s[q]=0;
    #pragma unroll
    for(int k=0;k<4;++k){v[q][k]=get(sTRI,lane+k*32,r0+8*q);s[q]+=v[q][k];}}
   sum_n<B1_LNI>(s);
   #pragma unroll
   for(int q=0;q<B1_LNI;++q){mean[q]=s[q]/128.f;vv[q]=0;
    #pragma unroll
    for(int k=0;k<4;++k){float z=v[q][k]-mean[q];vv[q]+=z*z;}}
   sum_n<B1_LNI>(vv);
   #pragma unroll
   for(int q=0;q<B1_LNI;++q){inv[q]=rsqrtf(vv[q]/128.f+1e-5f);if(lane==0){mu[r0+8*q]=mean[q];rs[r0+8*q]=inv[q];}
    #pragma unroll
    for(int k=0;k<4;++k){int c=lane+k*32;set(sm+NORM,r0+8*q,c,(v[q][k]-mean[q])*inv[q]*p.gamma[c]+p.beta[c]);}}
  }
  __syncthreads();fence_proxy_async();__syncthreads();
#else
  for(int r=warp;r<64;r+=8){float v[4],s=0;
   #pragma unroll
   for(int k=0;k<4;++k){v[k]=get(sTRI,lane+k*32,r);s+=v[k];}
   float mean=sum(s)/128.f;float vv=0;
   #pragma unroll
   for(int k=0;k<4;++k){float z=v[k]-mean;vv+=z*z;}
   float inv=rsqrtf(sum(vv)/128.f+1e-5f);if(lane==0){mu[r]=mean;rs[r]=inv;}
   #pragma unroll
   for(int k=0;k<4;++k){int c=lane+k*32;set(sm+NORM,r,c,(v[k]-mean)*inv*p.gamma[c]+p.beta[c]);}
  }__syncthreads();fence_proxy_async();__syncthreads();
#endif
  float gate[32]={},proj[32]={};project(gate,sXN,sm+WG);project(proj,sm+NORM,sm+WP);
  // AlphaFold 2: the recomputed preactivations carry the gating-linear / output-projection constants of their own channel
  // (element j of this thread lies at output channel wi * 64 + cc(j), as the dG / dP stores below use).
  if constexpr(BIAS){
#pragma unroll
   for(int j=0;j<32;++j){const int c=wi*64+cc(j);gate[j]+=sBiasOG[c];proj[j]+=sBiasO[c];}
  }
#if B1_VEC
  if constexpr(!FWD){
   // the same per-element arithmetic, two adjacent columns per shared access and per dropout-scale load
   #pragma unroll
   for(int j=0;j<32;j+=2){int r=rr(j),c=wi*64+cc(j);
#if B1_PK
    // packed: one cvt.rn.bf16x2 per pair of roundings, one bf16x2 multiply for dy *
    // dropout scale (the product of two bf16 is exact in fp32: one rounding, as before)
    const __nv_bfloat162 gb=__floats2bfloat162_rn(gate[j],gate[j+1]),vb=__floats2bfloat162_rn(proj[j],proj[j+1]);
    float g0=math::sigmoid(__bfloat162float(gb.x)),g1=math::sigmoid(__bfloat162float(gb.y));
    float v0=__bfloat162float(vb.x),v1=__bfloat162float(vb.y);
    __nv_bfloat162 dd=*reinterpret_cast<const __nv_bfloat162*>(ds_rows+r*128+c);const uint32_t yy=val2(sDY,r,c);
    const __nv_bfloat162 dyp=__hmul2(*reinterpret_cast<const __nv_bfloat162*>(&yy),dd);
    float dy0=__bfloat162float(dyp.x),dy1=__bfloat162float(dyp.y);
#else
    float g0=math::sigmoid(math::round_bf16(gate[j])),v0=math::round_bf16(proj[j]),g1=math::sigmoid(math::round_bf16(gate[j+1])),v1=math::round_bf16(proj[j+1]);
    const __nv_bfloat162 dd=*reinterpret_cast<const __nv_bfloat162*>(ds_rows+r*128+c);const uint32_t yy=val2(sDY,r,c);
    float dy0=math::round_bf16(__bfloat162float(__ushort_as_bfloat16(yy&0xffffu))*__bfloat162float(dd.x));
    float dy1=math::round_bf16(__bfloat162float(__ushort_as_bfloat16(yy>>16))*__bfloat162float(dd.y));
#endif
    set2(sm+DP,r,c,dy0*g0,dy1*g1);set2(sm+DG,r,c,((dy0*v0)*g0)*(1-g0),((dy1*v1)*g1)*(1-g1));
   }
  } else
#endif
  {
  #pragma unroll
  for(int j=0;j<32;++j){int r=rr(j),c=wi*64+cc(j);float g=math::sigmoid(math::round_bf16(gate[j])),v=math::round_bf16(proj[j]);float ds=__bfloat162float(ds_rows[(r)*128+(c)]);
   if constexpr(FWD){size_t ix=size_t(row+r)*128+c;p.y[ix]=__float2bfloat16_rn(RES?__bfloat162float(p.x[ix])+v*g*ds:v*g*ds);}
   else {float dy=math::round_bf16(val(sDY,r,c)*ds);set(sm+DP,r,c,dy*g);set(sm+DG,r,c,((dy*v)*g)*(1-g));}
  }}
  __syncthreads();
  if constexpr(!FWD){
   fence_proxy_async();__syncthreads();
   // Full-precision dW accumulators persist over the CTA's row tiles.
   weight(dwg,sm+DG,sXN,iteration>0);weight(dwp,sm+DP,sm+NORM,iteration>0);
   // AlphaFold 2: db_og / db_o are the column sums of the same two staged planes dW_og / dW_o contract -- 2 threads per column,
   // 32 of the tile's 64 rows each, in the plane's own bf16 (what the weight gradients read as well).
   if constexpr(BIAS){const int cb=tid&127,hb=tid>>7;float sp=0.f,sg=0.f;
#pragma unroll
    for(int r=0;r<32;++r){sp+=val(sm+DP,hb*32+r,cb);sg+=val(sm+DG,hb*32+r,cb);}
    dbo+=sp;dbog+=sg;}
   float dn[32];recompute_gemm<128,16384>(dn,sm+DP,sm+WP+wi*8192);
   #pragma unroll
#if B1_VEC && !SINGLE_DEBUG
   for(int j=0;j<32;j+=2)set2(sm+DN,rr(j),wi*64+cc(j),dn[j],dn[j+1]);
#else
   for(int j=0;j<32;++j){set(sm+DN,rr(j),wi*64+cc(j),dn[j]);
#if SINGLE_DEBUG
    p.y[size_t(row+rr(j))*128+wi*64+cc(j)]=__float2bfloat16_rn(dn[j]);
#endif
   }
#endif
   __syncthreads();
#if (B1_LNCF&2)
   {const int g=lane>>3,cl=lane&7;
    uint8_t* const tb=sTRI+lane*128+((warp^cl)<<4);
    float mr[4][2],rr_[4][2];
    #pragma unroll
    for(int u=0;u<4;++u){const int t=warp*8+2*((g+u)&3);mr[u][0]=mu[t];mr[u][1]=mu[t+1];rr_[u][0]=rs[t];rr_[u][1]=rs[t+1];}
    float P0[4][2]={},P1[4][2]={};
    #pragma unroll
    for(int m=0;m<4;++m){const float ga=p.gamma[lane+m*32];
     #pragma unroll
     for(int u=0;u<4;++u){const uint32_t w=*reinterpret_cast<const uint32_t*>(tb+m*4096+((g+u)&3)*4);const int t=warp*8+2*((g+u)&3);
      #pragma unroll
      for(int h=0;h<2;++h){float z=(__uint_as_float(h?(w&0xffff0000u):(w<<16))-mr[u][h])*rr_[u][h];
       float grad=__bfloat162float(*reinterpret_cast<const bf*>(sm+DN+lpos(t+h,g,cl,m)));float v=grad*ga;
       P0[u][h]+=v;P1[u][h]+=v*z;gg[m]+=grad*z;bb[m]+=grad;}}}
    red_slots(P0,g);red_slots(P1,g);
    #pragma unroll
    for(int m=0;m<4;++m){const float ga=p.gamma[lane+m*32];
     #pragma unroll
     for(int u=0;u<4;++u){const uint32_t w=*reinterpret_cast<const uint32_t*>(tb+m*4096+((g+u)&3)*4);const int t=warp*8+2*((g+u)&3);
      float x[2];
      #pragma unroll
      for(int h=0;h<2;++h){float z=(__uint_as_float(h?(w&0xffff0000u):(w<<16))-mr[u][h])*rr_[u][h];
       float v=__bfloat162float(*reinterpret_cast<const bf*>(sm+DN+lpos(t+h,g,cl,m)))*ga;
       x[h]=(v-P0[u][h]/128.f-z*(P1[u][h]/128.f))*rr_[u][h];}
      *reinterpret_cast<__nv_bfloat162*>(tb+m*4096+((g+u)&3)*4)=__floats2bfloat162_rn(x[0],x[1]);}}
   }
   __syncthreads();fence_proxy_async();__syncthreads();
#elif B1_LNI>1
   for(int r0=warp;r0<64;r0+=8*B1_LNI){float z[B1_LNI][4],v[B1_LNI][4],grad[B1_LNI][4],s0[B1_LNI],s1[B1_LNI];
    #pragma unroll
    for(int q=0;q<B1_LNI;++q){int r=r0+8*q;s0[q]=0;s1[q]=0;
     #pragma unroll
     for(int k=0;k<4;++k){int c=lane+k*32;z[q][k]=(get(sTRI,c,r)-mu[r])*rs[r];grad[q][k]=val(sm+DN,r,c);v[q][k]=grad[q][k]*p.gamma[c];s0[q]+=v[q][k];s1[q]+=v[q][k]*z[q][k];gg[k]+=grad[q][k]*z[q][k];bb[k]+=grad[q][k];}}
    sum_n<B1_LNI>(s0);sum_n<B1_LNI>(s1);
    #pragma unroll
    for(int q=0;q<B1_LNI;++q){int r=r0+8*q;float a0=s0[q]/128.f,a1=s1[q]/128.f;
     #pragma unroll
     for(int k=0;k<4;++k)put(sTRI,lane+k*32,r,(v[q][k]-a0-z[q][k]*a1)*rs[r]);}
   }
   __syncthreads();fence_proxy_async();__syncthreads();
#else
   for(int r=warp;r<64;r+=8){float z[4],v[4],grad[4],s0=0,s1=0;
    #pragma unroll
    for(int k=0;k<4;++k){int c=lane+k*32;z[k]=(get(sTRI,c,r)-mu[r])*rs[r];grad[k]=val(sm+DN,r,c);v[k]=grad[k]*p.gamma[c];s0+=v[k];s1+=v[k]*z[k];gg[k]+=grad[k]*z[k];bb[k]+=grad[k];}
    s0=sum(s0)/128.f;s1=sum(s1)/128.f;
    #pragma unroll
    for(int k=0;k<4;++k)put(sTRI,lane+k*32,r,(v[k]-s0-z[k]*s1)*rs[r]);
   }__syncthreads();fence_proxy_async();__syncthreads();
#endif
   if(tid==0){for(int k=0;k<2;++k)stmap(&p.dg,sm+DG+k*8192,k*64,row);for(int k=0;k<8;++k)stmap(&p.dt,sTRI+k*2048,row,k*16);tma_store_commit();tma_store_wait_all();}
   __syncthreads();
  }
 }
 if constexpr(!FWD){
  // One compact FP32 partial per CTA; final reduction runs after this kernel.
  #pragma unroll
  for(int q=0;q<16;++q){int r=(tid/32%4)*16+lane/4+wi*64,c=q*8+2*(lane%4);float* base=p.partial+(size_t)blockIdx.x*PART;
   stg64f(base+r*128+c,dwg[q*4],dwg[q*4+1]);stg64f(base+(r+8)*128+c,dwg[q*4+2],dwg[q*4+3]);
   stg64f(base+16384+r*128+c,dwp[q*4],dwp[q*4+1]);stg64f(base+16384+(r+8)*128+c,dwp[q*4+2],dwp[q*4+3]);
  }
  float* tmp=reinterpret_cast<float*>(sm);
  #pragma unroll
  for(int k=0;k<4;++k){tmp[warp*256+lane+k*32]=gg[k];tmp[warp*256+128+lane+k*32]=bb[k];}
  __syncthreads();float s=0;for(int w=0;w<8;++w)s+=tmp[w*256+tid];p.partial[(size_t)blockIdx.x*PART+32768+tid]=s;
  if constexpr(BIAS){
   __syncthreads();tmp[2048+tid]=dbog;tmp[2304+tid]=dbo;__syncthreads();
   if(tid<128)p.partial[(size_t)blockIdx.x*PART+33024+tid]=tmp[2048+tid]+tmp[2048+128+tid];
   else p.partial[(size_t)blockIdx.x*PART+33152+tid-128]=tmp[2304+tid-128]+tmp[2304+tid];
  }
 }
}
extern "C" __global__ __launch_bounds__(256,1) void single_output(__grid_constant__ const Params p){extern __shared__ __align__(1024) uint8_t sm[];__shared__ uint64_t bar[3];body<true>(p,sm,bar);}
extern "C" __global__ __launch_bounds__(256,1) void single_b1(__grid_constant__ const Params p){extern __shared__ __align__(1024) uint8_t sm[];__shared__ uint64_t bar[3];body<false>(p,sm,bar);}
#include "b1_split.cuh"  // single_b1_split: the served B1; single_b1 stays as its bit-identity reference
// AlphaFold 2 (_c1): the same kernels with the two output constants on the recomputed preactivations and their column sums appended
// to the partial.
extern "C" __global__ __launch_bounds__(256,1) void single_output_c1(__grid_constant__ const Params p){extern __shared__ __align__(1024) uint8_t sm[];__shared__ uint64_t bar[3];body<true,true,PART_BIAS>(p,sm,bar);}
// AlphaFold 2, update only (_c1u): y is the UPDATE, with no residual read and no residual add.
extern "C" __global__ __launch_bounds__(256,1) void single_output_c1u(__grid_constant__ const Params p){extern __shared__ __align__(1024) uint8_t sm[];__shared__ uint64_t bar[3];body<true,true,PART_BIAS,false>(p,sm,bar);}
extern "C" __global__ __launch_bounds__(256,1) void single_b1_c1(__grid_constant__ const Params p){extern __shared__ __align__(1024) uint8_t sm[];__shared__ uint64_t bar[3];body<false,true,PART_BIAS>(p,sm,bar);}
template<int PART,bool BIAS> TMN_DEVI void reduce_body(const Params& p,int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=PART)return;float s=0;
 int c=0;constexpr int U=33;  // U loads in flight, added in the same order
 for(;c+U<=count;c+=U){float v[U];
  #pragma unroll
  for(int k=0;k<U;++k)v[k]=__ldg(p.partial+(size_t)(c+k)*PART+i);
  #pragma unroll
  for(int k=0;k<U;++k)s+=v[k];}
 for(;c<count;++c)s+=p.partial[(size_t)c*PART+i];
 if(i<16384)p.dwg[i]=master_value(s);else if(i<32768)p.dwp[i-16384]=master_value(s);else if(i<32896)p.dgamma[i-32768]=s;
 else if(i<33024)p.dbeta[i-32896]=s;
 else if constexpr(BIAS){if(i<33152)p.dbias_og[i-33024]=s;else p.dbias_o[i-33152]=s;}
}
extern "C" __global__ void single_reduce(__grid_constant__ const Params p,int count){reduce_body<PART_PLAIN,false>(p,count);}
extern "C" __global__ void single_reduce_c1(__grid_constant__ const Params p,int count){reduce_body<PART_BIAS,true>(p,count);}
