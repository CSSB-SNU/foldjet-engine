// SPDX-License-Identifier: Apache-2.0
// B1_LNCF: the LayerNorm passes of the transposed tri tile (TMA 128B swizzle, row = channel, 64 tokens = 128 B per row) without bank
// conflicts, shared by the four single_output bodies (kernel.cu, kernel_unpad.cu and the two kernel_nowg*.cu): the row-padded and
// frozen variants must read and write the same bits as the plain one, so they run the same passes.
// Old mapping: lane = channel (c = lane + 32 k) of ONE token per instruction: the 32 rows of that access share one 16-byte granule
// position after the swizzle xor, so the lanes cover only 8 banks (4-way conflict, also on the transposed write-back). New mapping, same
// channels per lane (so the dgamma / dbeta accumulators stay 4 + 4 registers): lane (g = lane / 8, cl = lane % 8) reads, for its channel
// c = lane + 32 m, the token PAIR T = (g + u) % 4 of the warp's 8 tokens in step u, as one 32-bit word. The four groups of a warp hit four
// different words of the granule and the eight lanes of a group eight different granules: 32 distinct banks. The per-token sums are formed
// as 4 terms per lane and reduced over the 8 lanes of a group, then over the four groups (red_slots): the same fp32 sums in another order.
#ifndef B1_LNCF
#define B1_LNCF 3  // bit 0: forward LayerNorm pass, bit 1: backward LayerNorm pass (ablation switches; 0 = the lane = channel passes)
#endif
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
// LN_in of the tri tile -> sm + NORM (``P``: the body's Params type, which only gamma / beta are read from)
template<class P> TMN_DEVI void ln_cf_fwd(const P& p,uint8_t* sm,const uint8_t* sTRI,float* mu,float* rs,int lane,int warp,int NORM){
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
}
// its backward: dn (sm + DN) -> the tri tile in place, with this thread's dgamma / dbeta terms added to gg / bb
template<class P> TMN_DEVI void ln_cf_bwd(const P& p,uint8_t* sm,uint8_t* sTRI,const float* mu,const float* rs,int lane,int warp,int DN,float (&gg)[4],float (&bb)[4]){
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
}
