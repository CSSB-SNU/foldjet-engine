// SPDX-License-Identifier: Apache-2.0
// single_b1 with overlapped phases (warp specialisation). Included by kernel.cu, which holds the serial body (one tile, six phases one after the
// other) and the helpers. Same tiles, same arithmetic, same accumulation orders: every output is bit-identical to the serial body's.
//   warpgroups 0, 1 (GEMM role, B1S_GEMM_REGS registers): gate / projection wgmma, gate epilogue, dWg / dWp / dn wgmma; they own the two fp32 dW
//                    accumulators and move xn / dy / dropout scale in and dGate out;
//   warpgroups 2, 3 (LayerNorm role, B1S_LN_REGS registers): input-LN recompute of tile n + 1, then output-LN backward of tile n; it owns dgamma / dbeta
//                    and moves tri in and dTri out.
// Two tile slots of five 16 KB buffers. Buffers are reused in place: dy -> dy * scale * gate, dropout scale (TMA) -> dGate, xhat -> dn, tri -> dTri.
// Hand-offs are mbarriers (phase = (tile index >> 1) & 1 of the slot): IN (TMA: xn, dy, scale), TR (TMA: tri), NM (xhat written), DNB (dn written).
#ifndef B1S_GEMM_REGS
#define B1S_GEMM_REGS 192
#endif
#ifndef B1S_LN_REGS
#define B1S_LN_REGS 64
#endif
static_assert(B1S_GEMM_REGS+B1S_LN_REGS<=256,"512 threads launch with 128 registers");
constexpr int S_WP=0,S_WG=32768,S_SLOT=65536,S_STRIDE=5*16384,S_XN=0,S_TRI=16384,S_NM=32768,S_DY=49152,S_DG=65536;
constexpr int S_STAT=S_SLOT+2*S_STRIDE,S_AFF=S_STAT+1024,S_BAR=S_AFF+1024;  // mu / rs [2][64] each; gamma / beta [128] each; 9 mbarriers
constexpr int SMEM_SPLIT=S_BAR+128;
constexpr int BW=0,BIN=1,BTR=3,BNM=5,BDN=7;
#ifdef B1S_CLK  // debug: cycles by section, written to p.y (unused by B1) as int32 [CTA][4 warpgroups][8]
#define CK(i) {const int t_=clock();ck[i]+=t_-tk;tk=t_;}
#define CKI int ck[8]={},tk=clock();
#define CKP(name) if(threadIdx.x%128==0){int* o_=reinterpret_cast<int*>(p.y)+(blockIdx.x*4+threadIdx.x/128)*8;for(int i=0;i<8;++i)o_[i]=ck[i];}
#else
#define CK(i)
#define CKI
#define CKP(name)
#endif
TMN_DEVI void pair_sync(){named_bar_sync(1,256);}
TMN_DEVI void ln_sync(){named_bar_sync(2,256);}
// an opaque copy: what is computed from it stays inside the tile loop (ptxas otherwise hoists the invariant offsets and spills them)
TMN_DEVI int hide(int v){asm volatile("":"+r"(v));return v;}
TMN_DEVI float vf(const float* q){return *reinterpret_cast<const volatile float*>(q);}
// element offset of the column pair (j, j + 1) of a wgmma accumulator: pos(rr(j), wi * 64 + cc(j)) with r0 = warp * 16 + lane / 4
TMN_DEVI int frag_off(int r0,int lo,int wi,int j){return wi*8192+(r0+8*((j/2)&1))*128+(((j/8*2+(j/2%4/2))^(r0&7))<<4)+lo*4;}
struct SplitTiles{int first,step,n;TMN_DEVI int row(int it)const{return (first+it*step)*64;}};
TMN_DEVI void split_load_in(const Params& p,uint8_t* slot,uint64_t* bar,int row){  // bar must already expect 49152 bytes
 const int dr=(row/(p.L*p.L))*p.L+row%p.L;  // the tile's rows of the dropout scale (see the serial body)
 for(int k=0;k<2;++k){tma_load_2d(slot+S_XN+k*8192,&p.xn,bar,k*64,row);tma_load_2d(slot+S_DY+k*8192,&p.dy,bar,k*64,row);tma_load_2d(slot+S_DG+k*8192,&p.dsm,bar,k*64,dr);}
}
TMN_DEVI void split_load_tri(const Params& p,uint8_t* slot,uint64_t* bar,int row){mbar_arrive_expect_tx(bar,16384);tma_load_2d(slot+S_TRI,&p.tri,bar,row,0);}

// The two LayerNorm passes of the serial body (B1_LNCF = 3) for the 8 tokens 8 v .. 8 v + 7; v = the serial body's warp index
TMN_DEVI void split_ln_fwd(const float* aff,const uint8_t* tri,uint8_t* nm,float* mu,float* rs,int v){
 const int lane=hide(threadIdx.x%32),g=lane>>3,cl=lane&7;const uint8_t* const tb=tri+lane*128+((v^cl)<<4);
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
 if(lane==0){
  #pragma unroll
  for(int u=0;u<4;++u){mu[v*8+2*u]=mean[u][0];rs[v*8+2*u]=inv[u][0];mu[v*8+2*u+1]=mean[u][1];rs[v*8+2*u+1]=inv[u][1];}}
 #pragma unroll
 for(int m=0;m<4;++m){const float ga=vf(aff+lane+m*32),be=vf(aff+128+lane+m*32);
  #pragma unroll
  for(int u=0;u<4;++u){const int t=v*8+2*((g+u)&3);
   *reinterpret_cast<bf*>(nm+lpos(t,g,cl,m))=__float2bfloat16_rn((__uint_as_float(w[m][u]<<16)-mean[u][0])*inv[u][0]*ga+be);
   *reinterpret_cast<bf*>(nm+lpos(t+1,g,cl,m))=__float2bfloat16_rn((__uint_as_float(w[m][u]&0xffff0000u)-mean[u][1])*inv[u][1]*ga+be);}}
}
// token pairs outside, channels inside: one pair's statistics live at a time; every accumulator adds its terms in the serial body's order
TMN_DEVI void split_ln_bwd(const float* aff,uint8_t* tri,const uint8_t* dnb,const float* mu,const float* rs,int v,float (&gg)[4],float (&bb)[4]){
 const int lane=hide(threadIdx.x%32),g=lane>>3,cl=lane&7;uint8_t* const tb=tri+lane*128+((v^cl)<<4);
 float P0[4][2]={},P1[4][2]={};
 #pragma unroll
 for(int u=0;u<4;++u){const int T=hide((g+u)&3),t=v*8+2*T;const float mr[2]={vf(mu+t),vf(mu+t+1)},ri[2]={vf(rs+t),vf(rs+t+1)};
  #pragma unroll
  for(int m=0;m<4;++m){const float ga=vf(aff+lane+m*32);const uint32_t w=*reinterpret_cast<const uint32_t*>(tb+m*4096+T*4);
   #pragma unroll
   for(int h=0;h<2;++h){float z=(__uint_as_float(h?(w&0xffff0000u):(w<<16))-mr[h])*ri[h];
    float grad=__bfloat162float(*reinterpret_cast<const bf*>(dnb+lpos(t+h,g,cl,m)));float x=grad*ga;
    P0[u][h]+=x;P1[u][h]+=x*z;gg[m]+=grad*z;bb[m]+=grad;}}}
 red_slots(P0,g);red_slots(P1,g);
 #pragma unroll
 for(int u=0;u<4;++u){const int T=hide((g+u)&3),t=v*8+2*T;const float mr[2]={vf(mu+t),vf(mu+t+1)},ri[2]={vf(rs+t),vf(rs+t+1)};
  #pragma unroll
  for(int m=0;m<4;++m){const float ga=vf(aff+lane+m*32);const uint32_t w=*reinterpret_cast<const uint32_t*>(tb+m*4096+T*4);
   float x[2];
   #pragma unroll
   for(int h=0;h<2;++h){float z=(__uint_as_float(h?(w&0xffff0000u):(w<<16))-mr[h])*ri[h];
    float y=__bfloat162float(*reinterpret_cast<const bf*>(dnb+lpos(t+h,g,cl,m)))*ga;
    x[h]=(y-P0[u][h]/128.f-z*(P1[u][h]/128.f))*ri[h];}
   *reinterpret_cast<__nv_bfloat162*>(tb+m*4096+T*4)=__floats2bfloat162_rn(x[0],x[1]);}}
}
TMN_DEVI void split_gemm(const Params& p,uint8_t* sm,uint64_t* bar,const SplitTiles& T){
 const int tid=threadIdx.x,wi=tid/128,lane=tid%32;
 float* const mu=reinterpret_cast<float*>(sm+S_STAT);float* const rs=mu+128;const float* const aff=reinterpret_cast<const float*>(sm+S_AFF);
 float dwg[64]={},dwp[64]={};
 mbar_wait(bar+BW,0);
 CKI
 for(int it=0;it<T.n;++it){
  const int s=it&1;const uint32_t ph=(it>>1)&1;uint8_t* const sl=sm+S_SLOT+s*S_STRIDE;const int row=T.row(it);
  uint8_t* const xn=sl+S_XN;uint8_t* const nm=sl+S_NM;uint8_t* const dy=sl+S_DY;uint8_t* const dg=sl+S_DG;
  mbar_wait(bar+BTR+s,ph);
  CK(2)  // wait: tri
  split_ln_fwd(aff,sl+S_TRI,nm,mu+s*64,rs+s*64,tid/32);
  fence_proxy_async();pair_sync();
  CK(7)  // forward LN
  float acc[32]={};  // one projection accumulator at a time: 128 of this role's registers hold dW
  mbar_wait(bar+BIN+s,ph);
  CK(0)  // wait: inputs
  fence_regs(acc);wgmma_fence();
  static_for<8>([&](auto kk){constexpr int k=decltype(kk)::value;
   mma_dgrad(acc,smem_desc(smem_u32(xn+(k/4)*8192+(k%4)*32),16,1024,1),smem_desc(smem_u32(sm+S_WG+wi*16384+(k/4)*8192+(k%4)*32),16,1024,1),k>0);});
  wgmma_commit();wgmma_wait<0>();fence_regs(acc);
  const int r1=hide(tid/32%4*16+lane/4),lo1=hide(lane&3);
  #pragma unroll
  for(int j=0;j<32;j+=2){const int o=frag_off(r1,lo1,wi,j);  // dy *= dropout scale; the scale buffer then parks the rounded gate logits
   *reinterpret_cast<__nv_bfloat162*>(dy+o)=__hmul2(*reinterpret_cast<const __nv_bfloat162*>(dy+o),*reinterpret_cast<const __nv_bfloat162*>(dg+o));
   *reinterpret_cast<__nv_bfloat162*>(dg+o)=__floats2bfloat162_rn(acc[j],acc[j+1]);}
  CK(1)  // gate wgmma
  fence_regs(acc);wgmma_fence();
  static_for<8>([&](auto kk){constexpr int k=decltype(kk)::value;
   mma_dgrad(acc,smem_desc(smem_u32(nm+(k/4)*8192+(k%4)*32),16,1024,1),smem_desc(smem_u32(sm+S_WP+wi*16384+(k/4)*8192+(k%4)*32),16,1024,1),k>0);});
  wgmma_commit();wgmma_wait<0>();fence_regs(acc);
  CK(3)  // projection wgmma
  // gate epilogue: two adjacent columns per access (B1_VEC / B1_PK of the serial body); dy and the scale are overwritten in place
  const int r2=hide(tid/32%4*16+lane/4),lo2=hide(lane&3);
  #pragma unroll
  for(int j=0;j<32;j+=2){const int o=frag_off(r2,lo2,wi,j);
   const __nv_bfloat162 gb=*reinterpret_cast<const __nv_bfloat162*>(dg+o),vb=__floats2bfloat162_rn(acc[j],acc[j+1]);
   const float g0=math::sigmoid(__bfloat162float(gb.x)),g1=math::sigmoid(__bfloat162float(gb.y));
   const float v0=__bfloat162float(vb.x),v1=__bfloat162float(vb.y);
   const __nv_bfloat162 dyp=*reinterpret_cast<const __nv_bfloat162*>(dy+o);
   const float dy0=__bfloat162float(dyp.x),dy1=__bfloat162float(dyp.y);
   *reinterpret_cast<__nv_bfloat162*>(dy+o)=__floats2bfloat162_rn(dy0*g0,dy1*g1);
   *reinterpret_cast<__nv_bfloat162*>(dg+o)=__floats2bfloat162_rn(((dy0*v0)*g0)*(1-g0),((dy1*v1)*g1)*(1-g1));}
  fence_proxy_async();pair_sync();
  CK(4)  // epilogue
  if(tid==0){for(int k=0;k<2;++k)stmap(&p.dg,dg+k*8192,k*64,row);tma_store_commit();}
  // dWg += dGate^T xn, dWp += dP^T xhat (fp32 accumulators persist over the CTA's tiles), dn = dP Wp^T: three independent accumulators in flight
  float dn[32]={};
  fence_regs(dwg);fence_regs(dwp);fence_regs(dn);wgmma_fence();
  static_for<4>([&](auto kk){constexpr int k=decltype(kk)::value;
   mma_ss128(dwg,smem_desc(smem_u32(dg+wi*8192+k*2048),16,1024,1),smem_desc(smem_u32(xn+k*2048),8192,1024,1),it>0||k>0);});
  static_for<4>([&](auto kk){constexpr int k=decltype(kk)::value;
   mma_ss128(dwp,smem_desc(smem_u32(dy+wi*8192+k*2048),16,1024,1),smem_desc(smem_u32(nm+k*2048),8192,1024,1),it>0||k>0);});
  static_for<8>([&](auto kk){constexpr int k=decltype(kk)::value;
   mma_recompute(dn,smem_desc(smem_u32(dy+(k/4)*8192+(k%4)*32),16,1024,1),smem_desc(smem_u32(sm+S_WP+wi*8192+(k/4)*16384+(k%4)*2048),8192,1024,1),k>0);});
  wgmma_commit();wgmma_wait<0>();fence_regs(dwg);fence_regs(dwp);fence_regs(dn);
  pair_sync();  // both warpgroups have read xn, dP, dGate and xhat
  CK(5)  // dW, dn wgmma
  if(tid==0&&it+2<T.n){mbar_arrive_expect_tx(bar+BIN+s,49152);tma_store_wait_read<0>();split_load_in(p,sl,bar+BIN+s,T.row(it+2));}
  const int r3=hide(tid/32%4*16+lane/4),lo3=hide(lane&3);
  #pragma unroll
  for(int j=0;j<32;j+=2)*reinterpret_cast<__nv_bfloat162*>(nm+frag_off(r3,lo3,wi,j))=__floats2bfloat162_rn(dn[j],dn[j+1]);
  mbar_arrive(bar+BDN+s);
  CK(6)  // dn store
 }
 #pragma unroll
 for(int q=0;q<16;++q){int r=(tid/32%4)*16+lane/4+wi*64,c=q*8+2*(lane%4);float* base=p.partial+blockIdx.x*33024;
  stg64f(base+r*128+c,dwg[q*4],dwg[q*4+1]);stg64f(base+(r+8)*128+c,dwg[q*4+2],dwg[q*4+3]);
  stg64f(base+16384+r*128+c,dwp[q*4],dwp[q*4+1]);stg64f(base+16384+(r+8)*128+c,dwp[q*4+2],dwp[q*4+3]);}
 if(tid==0)tma_store_wait_all();
 CKP("gemm waitIN gate waitNM proj epi mma dnst")
}

TMN_DEVI void split_ln(const Params& p,uint8_t* sm,uint64_t* bar,const SplitTiles& T){
 const int tid=threadIdx.x-256,lane=tid&31,warp=tid>>5;
 float* const mu=reinterpret_cast<float*>(sm+S_STAT);float* const rs=mu+128;
 const float* const aff=reinterpret_cast<const float*>(sm+S_AFF);
 float gg[4]={},bb[4]={};
 CKI
 for(int it=0;it<T.n;++it){
  {const int s=it&1;uint8_t* const sl=sm+S_SLOT+s*S_STRIDE;
   mbar_wait(bar+BDN+s,(it>>1)&1);
   CK(2)  // wait: dn
   split_ln_bwd(aff,sl+S_TRI,sl+S_NM,mu+s*64,rs+s*64,warp,gg,bb);
   fence_proxy_async();ln_sync();
   CK(3)  // backward LN
   if(tid==0){for(int k=0;k<8;++k)stmap(&p.dt,sl+S_TRI+k*2048,T.row(it),k*16);tma_store_commit();
    if(it+2<T.n){tma_store_wait_read<0>();split_load_tri(p,sl,bar+BTR+s,T.row(it+2));}}}
  CK(4)  // dTri store, tri load issue
 }
 if(tid==0)tma_store_wait_all();
 ln_sync();
 CKP("ln - - waitDN bwd store")
 float* const tmp=reinterpret_cast<float*>(sm+S_SLOT+S_TRI);  // the tri buffer of slot 0: stored and not reloaded
  #pragma unroll
 for(int k=0;k<4;++k){tmp[warp*256+lane+k*32]=gg[k];tmp[warp*256+128+lane+k*32]=bb[k];}
 ln_sync();
 {float s=0;for(int w=0;w<8;++w)s+=tmp[w*256+tid];p.partial[blockIdx.x*33024+32768+tid]=s;}
}
extern "C" __global__ __launch_bounds__(512,1) void single_b1_split(__grid_constant__ const Params p){
 extern __shared__ __align__(1024) uint8_t sm[];uint64_t* const bar=reinterpret_cast<uint64_t*>(sm+S_BAR);
 const int tid=threadIdx.x,tiles=p.M/64,first=blockIdx.x,step=gridDim.x;
 const SplitTiles T{first,step,first<tiles?(tiles-first+step-1)/step:0};
 const bool ln_role=__shfl_sync(0xffffffffu,tid>>7,0)>=2;  // warp-uniform: ptxas budgets each side by its setmaxnreg value only then
 if(tid==0){
  mbar_init(bar+BW,1);for(int s=0;s<2;++s){mbar_init(bar+BIN+s,1);mbar_init(bar+BTR+s,1);mbar_init(bar+BNM+s,256);mbar_init(bar+BDN+s,256);}
  fence_barrier_init();
  mbar_arrive_expect_tx(bar+BW,65536);
  for(int n=0;n<2;++n)for(int k=0;k<2;++k){tma_load_2d(sm+S_WP+n*16384+k*8192,&p.wp,bar+BW,k*64,n*64);tma_load_2d(sm+S_WG+n*16384+k*8192,&p.wg,bar+BW,k*64,n*64);}
  for(int s=0;s<2&&s<T.n;++s){uint8_t* const sl=sm+S_SLOT+s*S_STRIDE;
   mbar_arrive_expect_tx(bar+BIN+s,49152);split_load_in(p,sl,bar+BIN+s,T.row(s));split_load_tri(p,sl,bar+BTR+s,T.row(s));}}
 if(tid<256)reinterpret_cast<float*>(sm+S_AFF)[tid]=tid<128?p.gamma[tid]:p.beta[tid-128];
 __syncthreads();
 if(ln_role){setmaxnreg_dec<B1S_LN_REGS>();split_ln(p,sm,bar,T);return;}
 setmaxnreg_inc<B1S_GEMM_REGS>();
 split_gemm(p,sm,bar,T);
}
