// AlphaProtein-Novo denoiser step kernels. One transformer block = 3 modulation kernels + 2 attention kernels + 1 SwiGLU kernel around the GEMMs;
// the embeddings / heads use the row LayerNorm.
//
//   mod_ln     act += delta (in place, optional);  h = sigmoid(m[:, 0:C]) * LN(act) + m[:, C:2C]       (one warp per row, fp32; LN with
//              upstream's fast variance  var = E[x^2] - E[x]^2  clipped at 0)
//   ln_rows    y = LN(x) [* scale + bias]  with the same fast variance, any C (one warp per row)
//   swiglu     y = silu(t[:, :n]) * t[:, n:]
//   attn       o[b, i, h*32 + d] = sigmoid(g) * bf16( sum_j softmax_j(scale * q.k_j + bias[b, h, i, j]) v_j[d] )
//              q, k, v rounded to bfloat16 on load (as upstream's bf16 attention), logits / softmax / weighted sum in fp32, the weighted
//              average rounded to bfloat16 and then gated in fp32 -- the numerics of the reference ``attention`` (tokamax XLA) of model.py.
//              attn_k (the shapes the tensor-core kernel does not take: L < 128, L not a multiple of 32, the cross attention over the motif rows):
//              one block = 4 query rows of one (b, h); its K / V rows are staged once in shared memory; one warp per query row: lane j owns
//              keys j, j + 32, ... for the logits, lane d owns head dim d for the weighted sum.
//              attn_tc_k (self attention, L = 128 .. 512 in steps of 32): the same numerics on the tensor cores, see its comment below.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <type_traits>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int kD = 32;  // head dim
constexpr int kMaxKeys = 512;

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// ---------------------------------------------------------------------------------------------------------------- modulation
template <int CH>
__global__ void mod_ln_k(float* __restrict__ act, const float* __restrict__ delta, const float* __restrict__ m, float* __restrict__ h, long rows, int c,
                         long m_stride, bool has_delta) {
  const int lane = threadIdx.x & 31;
  const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const int chunks = c >> 2;
  const float* mr = m + row * m_stride;
  float4 v[CH], sc[CH], bi[CH], dl[CH];
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      v[k] = reinterpret_cast<const float4*>(act + row * c)[i];
      if (has_delta) dl[k] = reinterpret_cast<const float4*>(delta + row * c)[i];
      sc[k] = reinterpret_cast<const float4*>(mr)[i];
      bi[k] = reinterpret_cast<const float4*>(mr + c)[i];
    }
  }
  float s = 0.f, s2 = 0.f;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      float4 a = v[k];
      if (has_delta) {
        const float4 t = dl[k];
        a.x += t.x; a.y += t.y; a.z += t.z; a.w += t.w;
        reinterpret_cast<float4*>(act + row * c)[i] = a;
        v[k] = a;
      }
      s += (a.x + a.y) + (a.z + a.w);
      s2 += (a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
  }
  const float mean = s / c;
  const float var = fmaxf(s2 / c - mean * mean, 0.f);
  const float rstd = rsqrtf(var + 1e-5f);
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int i = lane + 32 * k;
    if (i < chunks) {
      float4 o;
      o.x = sigm(sc[k].x) * ((v[k].x - mean) * rstd) + bi[k].x;
      o.y = sigm(sc[k].y) * ((v[k].y - mean) * rstd) + bi[k].y;
      o.z = sigm(sc[k].z) * ((v[k].z - mean) * rstd) + bi[k].z;
      o.w = sigm(sc[k].w) * ((v[k].w - mean) * rstd) + bi[k].w;
      reinterpret_cast<float4*>(h + row * c)[i] = o;
    }
  }
}

__global__ void ln_rows_k(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y, long rows, int c) {
  const int lane = threadIdx.x & 31;
  const long row = (long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const float* xr = x + row * c;
  float s = 0.f, s2 = 0.f;
  for (int i = lane; i < c; i += 32) {
    const float a = xr[i];
    s += a;
    s2 += a * a;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
    s2 += __shfl_xor_sync(0xffffffffu, s2, o);
  }
  const float mean = s / c;
  const float rstd = rsqrtf(fmaxf(s2 / c - mean * mean, 0.f) + 1e-5f);
  for (int i = lane; i < c; i += 32) {
    float o = (xr[i] - mean) * rstd;
    if (w) o = o * w[i];
    if (b) o = o + b[i];
    y[row * c + i] = o;
  }
}

__global__ void swiglu_k(const float* __restrict__ t, float* __restrict__ y, long rows, int n) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = n >> 2;
  if (idx >= rows * n4) return;
  const long r = idx / n4;
  const int i = idx - r * n4;
  const float4 a = reinterpret_cast<const float4*>(t + r * 2 * n)[i], b = reinterpret_cast<const float4*>(t + r * 2 * n + n)[i];
  float4 o;
  o.x = a.x * sigm(a.x) * b.x; o.y = a.y * sigm(a.y) * b.y; o.z = a.z * sigm(a.z) * b.z; o.w = a.w * sigm(a.w) * b.w;
  reinterpret_cast<float4*>(y)[idx] = o;
}

// ---------------------------------------------------------------------------------------------------------------- attention
__device__ __forceinline__ void load4(const float* p, float (&r)[4]) {  // fp32, rounded to bf16
  const float4 t = *reinterpret_cast<const float4*>(p);
  r[0] = bf(t.x); r[1] = bf(t.y); r[2] = bf(t.z); r[3] = bf(t.w);
}
__device__ __forceinline__ void load4(const __nv_bfloat16* p, float (&r)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x)), b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  r[0] = a.x; r[1] = a.y; r[2] = b.x; r[3] = b.y;
}

struct AttnArgs {
  const float* q;          // [B, Lq, ...]: q row at q + (b * Lq + i) * q_row + h * 32; gate at the same row + g_off
  long q_row;
  int g_off;
  const void* k;           // key row j of (b, h) at k + b * k_b + j * k_j + h * k_h
  const void* v;
  long k_b, k_j, k_h, v_b, v_j, v_h;
  const __nv_bfloat16* bias;  // bias[b, h, i, j] at bias + b * bb + h * bh + i * bi + j
  long bb, bh, bi;
  float* out;              // [B, Lq, H * 32]
  int heads, lq, lk;
  float scale;
  int tile;                 // query rows per block (a multiple of 4): the K / V rows are staged once for all of them
};

constexpr int kAttnBlocks = 264;  // 4-warp-block equivalents
constexpr int kKStrideBf = kD + 8;  // K rows padded to 40 bf16 (80 B: 16-byte aligned, avoids bank conflicts; <= 72 KiB at lk = 512 for sm_86 99 KiB opt-in limit)

static int device_smem_optin() {
  static int cache[16] = {};
  int dev = 0;
  AT_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 16 && cache[dev] > 0) return cache[dev];
  int lim = 0;
  AT_CUDA_CHECK(cudaDeviceGetAttribute(&lim, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  if (dev >= 0 && dev < 16) cache[dev] = lim;
  return lim;
}

template <typename KV, int NJ>
__global__ void __launch_bounds__(256) attn_k(AttnArgs a) {
  extern __shared__ __align__(16) __nv_bfloat16 smem[];
  __nv_bfloat16* ks = smem;                       // [lk][40]
  __nv_bfloat16* vs = smem + a.lk * kKStrideBf;   // [lk][32]
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int h = blockIdx.y, b = blockIdx.z;
  const KV* kb = static_cast<const KV*>(a.k) + b * a.k_b + h * a.k_h;
  const KV* vb = static_cast<const KV*>(a.v) + b * a.v_b + h * a.v_h;
  // the block's query rows [first, last): warp w takes first + w, first + w + warps, ... over the once-staged K / V
  const int first = blockIdx.x * a.tile, last = min(first + a.tile, a.lq);
  float4 qf[kD / 4];
  float g;
  float bj[NJ];
  auto load_row = [&](int i) {
    const float* qrow = a.q + ((long)b * a.lq + i) * a.q_row + h * kD;
#pragma unroll
    for (int t = 0; t < kD / 4; ++t) qf[t] = reinterpret_cast<const float4*>(qrow)[t];
    g = qrow[a.g_off + lane];
    const __nv_bfloat16* br = a.bias + b * a.bb + h * a.bh + (long)i * a.bi;
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) bj[jj] = (lane + 32 * jj < a.lk) ? __bfloat162float(br[lane + 32 * jj]) : 0.f;
  };
  // what only this warp's first row needs is requested before the K / V staging: its loads overlap the staging's latency
  if (first + wid < last) load_row(first + wid);
  const int nchunk = a.lk * (kD / 4);
  if constexpr (std::is_same<KV, float>::value) {
#pragma unroll 4
    for (int idx = threadIdx.x; idx < nchunk; idx += blockDim.x) {
      const int j = idx / (kD / 4), c = idx % (kD / 4);
      const float4 kf = *reinterpret_cast<const float4*>(kb + (long)j * a.k_j + 4 * c);
      const float4 vf = *reinterpret_cast<const float4*>(vb + (long)j * a.v_j + 4 * c);
      __nv_bfloat162* kp = reinterpret_cast<__nv_bfloat162*>(ks + j * kKStrideBf + 4 * c);
      __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(vs + j * kD + 4 * c);
      kp[0] = __floats2bfloat162_rn(kf.x, kf.y);
      kp[1] = __floats2bfloat162_rn(kf.z, kf.w);
      vp[0] = __floats2bfloat162_rn(vf.x, vf.y);
      vp[1] = __floats2bfloat162_rn(vf.z, vf.w);
    }
  } else {
#pragma unroll 4
    for (int idx = threadIdx.x; idx < nchunk; idx += blockDim.x) {
      const int j = idx / (kD / 4), c = idx % (kD / 4);
      *reinterpret_cast<uint2*>(ks + j * kKStrideBf + 4 * c) = *reinterpret_cast<const uint2*>(kb + (long)j * a.k_j + 4 * c);
      *reinterpret_cast<uint2*>(vs + j * kD + 4 * c) = *reinterpret_cast<const uint2*>(vb + (long)j * a.v_j + 4 * c);
    }
  }
  __syncthreads();
  for (int i = first + wid; i < last; i += blockDim.x >> 5) {
    if (i != first + wid) load_row(i);
    float q[kD];
#pragma unroll
    for (int t = 0; t < kD / 4; ++t) {
      q[4 * t] = bf(qf[t].x); q[4 * t + 1] = bf(qf[t].y); q[4 * t + 2] = bf(qf[t].z); q[4 * t + 3] = bf(qf[t].w);
    }
    float lg[NJ];
    float mx = -INFINITY;
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
      const int j = lane + 32 * jj;
      float l = -INFINITY;
      if (j < a.lk) {
        const __nv_bfloat162* kr = reinterpret_cast<const __nv_bfloat162*>(ks + j * kKStrideBf);
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < kD / 4; ++c) {
          const float2 k0 = __bfloat1622float2(kr[2 * c]);
          const float2 k1 = __bfloat1622float2(kr[2 * c + 1]);
          acc = fmaf(q[4 * c], k0.x, acc);
          acc = fmaf(q[4 * c + 1], k0.y, acc);
          acc = fmaf(q[4 * c + 2], k1.x, acc);
          acc = fmaf(q[4 * c + 3], k1.y, acc);
        }
        l = acc * a.scale + bj[jj];
        mx = fmaxf(mx, l);
      }
      lg[jj] = l;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.f;
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
      const float e = (lane + 32 * jj < a.lk) ? expf(lg[jj] - mx) : 0.f;
      lg[jj] = e;
      sum += e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = 1.f / sum;
    float acc = 0.f;
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
      const float w = lg[jj] * inv;
      const int jmax = min(32, a.lk - 32 * jj);
#pragma unroll 8
      for (int l = 0; l < jmax; ++l) acc = fmaf(__shfl_sync(0xffffffffu, w, l), __bfloat162float(vs[(32 * jj + l) * kD + lane]), acc);
    }
    a.out[((long)b * a.lq + i) * a.heads * kD + h * kD + lane] = bf(acc) * sigm(g);
  }
}

template <typename KV, int NJ>
void launch_attn
(const AttnArgs& a, int batch) {
  const size_t smem = (size_t)a.lk * (kKStrideBf + kD) * sizeof(__nv_bfloat16);
  if (smem > 48 * 1024) AT_CUDA_CHECK(cudaFuncSetAttribute(attn_k<KV, NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  // one design: 4-warp blocks of 4 rows (2 per SM). More rows: 8-warp blocks over ~kAttnBlocks tiles, so the K / V of a (b, h) are not restaged per 4 rows
  AttnArgs t = a;
  const long rows = (long)batch * a.heads * a.lq;
  const int warps = rows > 2048 ? 8 : 4;
  const long want = (rows + kAttnBlocks * warps / 4 - 1) / (kAttnBlocks * warps / 4);
  t.tile = (int)std::min<long>((std::max<long>(warps, want) + warps - 1) / warps * warps, (a.lq + warps - 1) / warps * warps);
  dim3 grid((a.lq + t.tile - 1) / t.tile, a.heads, batch);
  attn_k<KV, NJ><<<grid, warps * 32, smem, at::cuda::getCurrentCUDAStream()>>>(t);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename KV>
void dispatch(const AttnArgs& a, int batch) {
  TORCH_CHECK(a.lk >= 1 && a.lk <= kMaxKeys, "attention: 1 <= keys <= ", kMaxKeys);
  if (a.lk <= 32) launch_attn<KV, 1>(a, batch);
  else if (a.lk <= 64) launch_attn<KV, 2>(a, batch);
  else if (a.lk <= 128) launch_attn<KV, 4>(a, batch);
  else if (a.lk <= 256) launch_attn<KV, 8>(a, batch);
  else launch_attn<KV, 16>(a, batch);
}

// ---------------------------------------------------------------------------------------------------------------- tensor-core self attention
// The numerics of attn_k (q, k, v rounded to bfloat16, logits = exact products accumulated in fp32 * scale + bias, softmax in fp32, fp32 weights times v,
// the average rounded to bfloat16, then gated), on the tensor cores: one warp = 16 query rows of one (b, h) over the K / V rows staged once per block as
// bfloat16. Q K^T is mma.m16n8k16 bf16 (exact products, fp32 accumulation); the fp32 softmax weights are split into two bfloat16 (hi + lo, 16 mantissa bits
// in all) so that P V keeps fp32-weight accuracy at two mmas.
constexpr int kTS = 40;  // bf16 elements per staged K / V row (80 B: the fragment reads of a warp hit 32 distinct banks)
constexpr int kCS = 36;  // floats per merged row (padded)

__device__ __forceinline__ unsigned pack_bf(float x, float y) {
  const __nv_bfloat162 t = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<const unsigned*>(&t);
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// KS warps split the keys of one tile of MT * 16 query rows (each warp a contiguous 1 / KS of them, online softmax over chunks of 8 * NT keys) and the
// block merges their (max, sum, weighted values) through shared memory.
template <int KS, int NT, int MT, int NCH>
__global__ void __launch_bounds__(KS * 32) attn_tc_k(AttnArgs a) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* ks = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [lk][kTS]
  __nv_bfloat16* vs = ks + a.lk * kTS;
  float* cm = reinterpret_cast<float*>(vs + a.lk * kTS);  // [KS][MT * 16] row max, [KS][MT * 16] row sum, [KS][MT * 16][kCS] weighted values
  float* cl = cm + KS * MT * 16;
  float* co = cl + KS * MT * 16;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int h = blockIdx.y, b = blockIdx.z;
  const float* kb = static_cast<const float*>(a.k) + b * a.k_b + h * a.k_h;
  const float* vb = static_cast<const float*>(a.v) + b * a.v_b + h * a.v_h;
  const int nchunk = a.lk * (kD / 4);
  constexpr int PER = 8 * NT * NCH;  // keys of one warp (a.lk == KS * PER)
  // what only this warp's rows and keys need -- the query fragments and every bias pair of its key range -- is requested before the staging: the loads
  // overlap its latency
  const int i0 = blockIdx.x * MT * 16;
  unsigned qa[MT][2][4], bp[MT][2][NT * NCH];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const float* q0 = a.q + ((long)b * a.lq + i0 + 16 * mt + g) * a.q_row + h * kD + 16 * s + 2 * t;
      const float* q1 = q0 + 8 * a.q_row;
      const float2 l0 = *reinterpret_cast<const float2*>(q0), h0 = *reinterpret_cast<const float2*>(q0 + 8);
      const float2 l1 = *reinterpret_cast<const float2*>(q1), h1 = *reinterpret_cast<const float2*>(q1 + 8);
      qa[mt][s][0] = pack_bf(l0.x, l0.y); qa[mt][s][1] = pack_bf(l1.x, l1.y); qa[mt][s][2] = pack_bf(h0.x, h0.y); qa[mt][s][3] = pack_bf(h1.x, h1.y);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const __nv_bfloat16* br = a.bias + b * a.bb + h * a.bh + (long)(i0 + 16 * mt + g + 8 * r) * a.bi + wid * PER + 2 * t;
#pragma unroll
      for (int k = 0; k < NT * NCH; ++k) bp[mt][r][k] = *reinterpret_cast<const unsigned*>(br + 8 * k);
    }
  }
#pragma unroll 4
  for (int idx = threadIdx.x; idx < nchunk; idx += blockDim.x) {
    const int j = idx / (kD / 4), c = idx % (kD / 4);
    const float4 x = *reinterpret_cast<const float4*>(kb + (long)j * a.k_j + 4 * c);
    const float4 y = *reinterpret_cast<const float4*>(vb + (long)j * a.v_j + 4 * c);
    uint2 kx, vy;
    kx.x = pack_bf(x.x, x.y); kx.y = pack_bf(x.z, x.w);
    vy.x = pack_bf(y.x, y.y); vy.y = pack_bf(y.z, y.w);
    *reinterpret_cast<uint2*>(ks + j * kTS + 4 * c) = kx;
    *reinterpret_cast<uint2*>(vs + j * kTS + 4 * c) = vy;
  }
  __syncthreads();
  float o[MT][4][4], m[MT][2], l[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    m[mt][0] = m[mt][1] = -INFINITY;
    l[mt][0] = l[mt][1] = 0.f;
#pragma unroll
    for (int n = 0; n < 4; ++n) o[mt][n][0] = o[mt][n][1] = o[mt][n][2] = o[mt][n][3] = 0.f;
  }
#pragma unroll
  for (int cc = 0; cc < NCH; ++cc) {
    const int c0 = wid * PER + cc * 8 * NT;
    float s[MT][NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) s[mt][n][0] = s[mt][n][1] = s[mt][n][2] = s[mt][n][3] = 0.f;
      const __nv_bfloat16* kr = ks + (c0 + 8 * n + g) * kTS + 2 * t;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const unsigned b0 = *reinterpret_cast<const unsigned*>(kr + 16 * u), b1 = *reinterpret_cast<const unsigned*>(kr + 16 * u + 8);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma_bf16(s[mt][n], qa[mt][u], b0, b1);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const unsigned u0 = bp[mt][0][cc * NT + n], u1 = bp[mt][1][cc * NT + n];
        s[mt][n][0] = s[mt][n][0] * a.scale + __uint_as_float(u0 << 16);
        s[mt][n][1] = s[mt][n][1] * a.scale + __uint_as_float(u0 & 0xffff0000u);
        s[mt][n][2] = s[mt][n][2] * a.scale + __uint_as_float(u1 << 16);
        s[mt][n][3] = s[mt][n][3] * a.scale + __uint_as_float(u1 & 0xffff0000u);
        mx0 = fmaxf(mx0, fmaxf(s[mt][n][0], s[mt][n][1]));
        mx1 = fmaxf(mx1, fmaxf(s[mt][n][2], s[mt][n][3]));
      }
#pragma unroll
      for (int d = 1; d <= 2; d <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, d));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, d));
      }
      const float n0 = fmaxf(m[mt][0], mx0), n1 = fmaxf(m[mt][1], mx1);
      const float f0 = expf(m[mt][0] - n0), f1 = expf(m[mt][1] - n1);
      m[mt][0] = n0; m[mt][1] = n1;
      l[mt][0] *= f0; l[mt][1] *= f1;
#pragma unroll
      for (int n = 0; n < 4; ++n) { o[mt][n][0] *= f0; o[mt][n][1] *= f0; o[mt][n][2] *= f1; o[mt][n][3] *= f1; }
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        s[mt][n][0] = expf(s[mt][n][0] - n0); s[mt][n][1] = expf(s[mt][n][1] - n0);
        s[mt][n][2] = expf(s[mt][n][2] - n1); s[mt][n][3] = expf(s[mt][n][3] - n1);
        l[mt][0] += s[mt][n][0] + s[mt][n][1];
        l[mt][1] += s[mt][n][2] + s[mt][n][3];
      }
    }
#pragma unroll
    for (int u = 0; u < NT / 2; ++u) {  // 16 keys per step
      unsigned ph[MT][4], pl[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {  // a0: (row g, tile 2u), a1: (row g + 8, tile 2u), a2: (row g, tile 2u + 1), a3: (row g + 8, tile 2u + 1)
          const int n = 2 * u + (e >> 1), rr = (e & 1) * 2;
          const float x = s[mt][n][rr], y = s[mt][n][rr + 1];
          const __nv_bfloat162 hi = __floats2bfloat162_rn(x, y);
          const float2 hf = __bfloat1622float2(hi);
          ph[mt][e] = *reinterpret_cast<const unsigned*>(&hi);
          pl[mt][e] = pack_bf(x - hf.x, y - hf.y);
        }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const __nv_bfloat16* vr = vs + (c0 + 16 * u + 2 * t) * kTS + 8 * n + g;
        const unsigned b0 = (unsigned)__bfloat16_as_ushort(vr[0]) | ((unsigned)__bfloat16_as_ushort(vr[kTS]) << 16);
        const unsigned b1 = (unsigned)__bfloat16_as_ushort(vr[8 * kTS]) | ((unsigned)__bfloat16_as_ushort(vr[9 * kTS]) << 16);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma_bf16(o[mt][n], ph[mt], b0, b1);
          mma_bf16(o[mt][n], pl[mt], b0, b1);
        }
      }
    }
  }
  // merge the KS partial softmaxes of the tile
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int d = 1; d <= 2; d <<= 1) {
      l[mt][0] += __shfl_xor_sync(0xffffffffu, l[mt][0], d);
      l[mt][1] += __shfl_xor_sync(0xffffffffu, l[mt][1], d);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = 16 * mt + g + 8 * r;
      if (t == 0) {
        cm[wid * MT * 16 + row] = m[mt][r];
        cl[wid * MT * 16 + row] = l[mt][r];
      }
#pragma unroll
      for (int n = 0; n < 4; ++n)
        *reinterpret_cast<float2*>(co + ((wid * MT * 16 + row) * kCS + 8 * n + 2 * t)) = make_float2(o[mt][n][2 * r], o[mt][n][2 * r + 1]);
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * 16 * kD; idx += KS * 32) {
    const int row = idx / kD, d = idx % kD;
    float mm = cm[row];
#pragma unroll
    for (int w = 1; w < KS; ++w) mm = fmaxf(mm, cm[w * MT * 16 + row]);
    float num = 0.f, den = 0.f;
#pragma unroll
    for (int w = 0; w < KS; ++w) {
      const float f = expf(cm[w * MT * 16 + row] - mm);
      den += cl[w * MT * 16 + row] * f;
      num += co[(w * MT * 16 + row) * kCS + d] * f;
    }
    const long grow = (long)b * a.lq + i0 + row;
    const float gate = a.q[grow * a.q_row + h * kD + a.g_off + d];
    a.out[grow * a.heads * kD + h * kD + d] = bf(num / den) * sigm(gate);
  }
}

template <int KS, int NT, int MT, int NCH>
bool launch_attn_tc_t(const AttnArgs& a, int batch) {
  static_assert(KS * 8 * NT * NCH <= kMaxKeys, "keys");
  if (a.lk != KS * 8 * NT * NCH || a.lq % (16 * MT)) return false;
  const size_t smem = (size_t)a.lk * kTS * 2 * sizeof(__nv_bfloat16) + (size_t)KS * MT * 16 * (2 + kCS) * sizeof(float);
  if ((int)smem > device_smem_optin()) return false;
  if (smem > 48 * 1024) AT_CUDA_CHECK(cudaFuncSetAttribute(attn_tc_k<KS, NT, MT, NCH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  dim3 grid(a.lq / (16 * MT), a.heads, batch);
  attn_tc_k<KS, NT, MT, NCH><<<grid, KS * 32, smem, at::cuda::getCurrentCUDAStream()>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

// The key count picks the kernel: KS warps split the keys of a tile of MT * 16 rows. ``cfg`` 0 is the default (8 warps on the long key counts, 4 on the others);
// 1 / 2 / 3 are the alternatives of the tuning (4 warps, two row tiles per warp, 16 warps). False: no instantiation for these shapes (the caller takes the CUDA-core
// kernel).
bool launch_attn_tc(const AttnArgs& a, int batch, int cfg) {
  const int lk = a.lk;
  if (cfg == 1) {
    switch (lk) {
      case 128: return launch_attn_tc_t<4, 4, 1, 1>(a, batch);
      case 192: return launch_attn_tc_t<2, 4, 1, 3>(a, batch);
      case 256: return launch_attn_tc_t<4, 8, 1, 1>(a, batch);
      case 320: return launch_attn_tc_t<2, 4, 1, 5>(a, batch);
      case 384: return launch_attn_tc_t<4, 4, 1, 3>(a, batch);
      case 448: return launch_attn_tc_t<2, 4, 1, 7>(a, batch);
      case 512: return launch_attn_tc_t<4, 8, 1, 2>(a, batch);
      default: return false;
    }
  }
  if (cfg == 2) {
    switch (lk) {
      case 256: return launch_attn_tc_t<4, 8, 2, 1>(a, batch);
      case 384: return launch_attn_tc_t<4, 4, 2, 3>(a, batch);
      case 512: return launch_attn_tc_t<4, 8, 2, 2>(a, batch);
      default: break;
    }
  } else if (cfg == 3) {
    switch (lk) {
      case 256: return launch_attn_tc_t<16, 2, 1, 1>(a, batch);
      case 512: return launch_attn_tc_t<16, 4, 1, 1>(a, batch);
      default: break;
    }
  }
  switch (lk) {
    case 128: return launch_attn_tc_t<8, 2, 1, 1>(a, batch);
    case 192: return launch_attn_tc_t<4, 2, 1, 3>(a, batch);
    case 256: return launch_attn_tc_t<8, 4, 1, 1>(a, batch);
    case 320: return launch_attn_tc_t<4, 2, 1, 5>(a, batch);
    case 384: return launch_attn_tc_t<8, 2, 1, 3>(a, batch);
    case 448: return launch_attn_tc_t<4, 2, 1, 7>(a, batch);
    case 512: return launch_attn_tc_t<8, 8, 1, 1>(a, batch);
    default: return false;
  }
}

// ---------------------------------------------------------------------------------------------------------------- pair attention logits
// The conditioning pair stream of the denoiser (one row per (b, i, j), 16 channels) and its attention logits in ONE launch, fp32 throughout:
//   x   = pair_in(LayerNorm(features))                 the features are sparse one-hots (a relative-position bin, up to two distance bins; MODE 1: a
//                                                      neighbour flag and one distance bin), so the LayerNorm and the Dense collapse to a gather of
//                                                      <= 3 rows of the table T = scale * W:  rstd * (sum T[active] - mean * S) + C
//   x  += down(gelu(up(LN(x))))  twice                 the two residual MLP layers
//   y   = sigmoid(sc[b, j]) * LN(x) + bi[b, j]         the adaptive LayerNorm (conditioning on the key row j)
//   out = bf16(y W_l + b_l), masked keys at the lowest bfloat16   [B, 8, L, L]
// MODE 0: 160 features (130 relative bins | 15 | 15 distance bins); MODE 1: 18 (3 neighbour | 15), the MLP output is zeroed where a row is padding.
constexpr int kPairC = 16, kHid = 64, kPairHeads = 8;
constexpr int kMlpFloats = kPairC + kPairC + kPairC * kHid + kHid + kHid * kPairC + kPairC;  // g, b, W1, b1, W2, b2

template <int MODE, int SPLIT>
__global__ void __launch_bounds__(128) pair_logits_k(const long* __restrict__ res, const long* __restrict__ chain, const float* __restrict__ c1, const float* __restrict__ c2,
                                                     const float* __restrict__ pm, const float* __restrict__ km, const float* __restrict__ P, const float* __restrict__ sc, const float* __restrict__ bi,
                                                     __nv_bfloat16* __restrict__ out, int B, int L, int max_rel) {
  constexpr int F = MODE == 0 ? 160 : 18;
  const float* T = P;
  const float* S = T + F * kPairC;
  const float* Cc = S + kPairC;
  const float* mlp = Cc + kPairC;
  const float* wl = mlp + 2 * kMlpFloats;
  const float* bl = wl + kPairC * kPairHeads;
  const float* lo = bl + kPairHeads;
  const float* hi = lo + 15;
  // SPLIT consecutive threads share one row: each computes the row's (cheap) features and LayerNorms redundantly and 64 / SPLIT of the MLP's hidden units
  const int sub = threadIdx.x % SPLIT;
  const long total_rows = (long)B * L * L;
  const long r_raw = (long)blockIdx.x * (128 / SPLIT) + threadIdx.x / SPLIT;
  const bool live = r_raw < total_rows;
  const long r = live ? r_raw : total_rows - 1;
  const int b = r / ((long)L * L), ij = r - (long)b * L * L, i = ij / L, j = ij - i * L;
  const long ri = (long)b * L + i, rj = (long)b * L + j;
  const bool on = pm[ri] * pm[rj] > 0.f;
  int act[3];
  int n = 0;
  if (on) {
    auto dbin = [&](const float* c) -> int {
      const float dx = c[ri * 3] - c[rj * 3], dy = c[ri * 3 + 1] - c[rj * 3 + 1], dz = c[ri * 3 + 2] - c[rj * 3 + 2];
      const float d2 = __fadd_rn(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)), __fmul_rn(dz, dz));
#pragma unroll
      for (int k = 0; k < 15; ++k)
        if (d2 > lo[k] && d2 < hi[k]) return k;
      return -1;
    };
    const bool same = chain[ri] == chain[rj];
    const long off = res[ri] - res[rj];
    if (MODE == 0) {
      const long m = max_rel;
      act[n++] = same ? (int)min(max(off + m, 0L), 2 * m) : (int)(2 * m + 1);
      int k = dbin(c1);
      if (k >= 0) act[n++] = 130 + k;
      k = dbin(c2);
      if (k >= 0) act[n++] = 145 + k;
    } else {
      if (same && off >= -1 && off <= 1) act[n++] = (int)(off + 1);
      const int k = dbin(c1);
      if (k >= 0) act[n++] = 3 + k;
    }
  }
  float x[kPairC];
  {
    const float mean = n / (float)F;
    const float var = fmaxf(n / (float)F - mean * mean, 0.f);
    const float rstd = rsqrtf(var + 1e-5f);
#pragma unroll
    for (int o = 0; o < kPairC; ++o) {
      float s = 0.f;
      for (int a = 0; a < n; ++a) s += T[act[a] * kPairC + o];
      x[o] = rstd * (s - mean * S[o]) + Cc[o];
    }
  }
  auto ln16 = [&](const float* v, float* y, const float* g, const float* bt) {
    float s = 0.f, s2 = 0.f;
#pragma unroll
    for (int o = 0; o < kPairC; ++o) { s += v[o]; s2 += v[o] * v[o]; }
    const float mean = s / kPairC;
    const float rstd = rsqrtf(fmaxf(s2 / kPairC - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int o = 0; o < kPairC; ++o) {
      float t = (v[o] - mean) * rstd;
      if (g) t = t * g[o] + bt[o];
      y[o] = t;
    }
  };
  for (int l = 0; l < 2; ++l) {
    const float* g = mlp + l * kMlpFloats;
    const float* bt = g + kPairC;
    const float* w1 = bt + kPairC;
    const float* b1 = w1 + kPairC * kHid;
    const float* w2 = b1 + kHid;
    const float* b2 = w2 + kHid * kPairC;
    float xn[kPairC], acc[kPairC];
    ln16(x, xn, g, bt);
#pragma unroll
    for (int o = 0; o < kPairC; ++o) acc[o] = 0.f;
    for (int u = sub; u < kHid; u += SPLIT) {
      float h = b1[u];
#pragma unroll
      for (int k = 0; k < kPairC; ++k) h = fmaf(xn[k], w1[k * kHid + u], h);
      const float gl = 0.5f * h * (1.f + tanhf(0.7978845608028654f * (h + 0.044715f * h * h * h)));
#pragma unroll
      for (int o = 0; o < kPairC; ++o) acc[o] = fmaf(gl, w2[u * kPairC + o], acc[o]);
    }
#pragma unroll
    for (int o = 0; o < kPairC; ++o) {
      float v = acc[o];
      for (int d = SPLIT / 2; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
      x[o] += v + b2[o];
    }
  }
  if (MODE == 1) {
#pragma unroll
    for (int o = 0; o < kPairC; ++o) x[o] = on ? x[o] : 0.f;
  }
  float y[kPairC];
  ln16(x, y, nullptr, nullptr);
  const float* scr = sc + rj * kPairC;
  const float* bir = bi + rj * kPairC;
#pragma unroll
  for (int o = 0; o < kPairC; ++o) y[o] = sigm(scr[o]) * y[o] + bir[o];
  const bool key_on = km[rj] > 0.f;
  const __nv_bfloat16 low = __float2bfloat16_rn(-3.3895313892515355e38f);
  for (int h = sub; h < kPairHeads; h += SPLIT) {
    float v = bl[h];
#pragma unroll
    for (int k = 0; k < kPairC; ++k) v = fmaf(y[k], wl[k * kPairHeads + h], v);
    if (live) out[(((long)b * kPairHeads + h) * L + i) * L + j] = key_on ? __float2bfloat16_rn(v) : low;
  }
}

// ---------------------------------------------------------------------------------------------------------------- layout kernels of the SDPA route
// (many rows: cuDNN's flash kernel does the attention; these two replace the head-major casts and the output gate around it)
//   split_heads  y[n, b, h, i, d] = bf16(p[b, i, n, h, d])     for the first n_out of the N projections of p [B, L, N, H, 32]
//   gate_merge   out[b, i, h*32 + d] = o[b, h, i, d] * sigmoid(p[b, i, gate, h, d])
__global__ void split_heads_k(const float* __restrict__ p, __nv_bfloat16* __restrict__ y, int B, int L, int N, int H, int n_out) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;  // one bf16 x 8 chunk of the output
  if (idx >= (long)n_out * B * H * L * (kD / 8)) return;
  const int c = idx % (kD / 8);
  long r = idx / (kD / 8);
  const int i = r % L;
  r /= L;
  const int h = r % H;
  r /= H;
  const int b = r % B, n = r / B;
  const float* src = p + (((long)b * L + i) * N + n) * H * kD + h * kD + 8 * c;
  const float4 a = reinterpret_cast<const float4*>(src)[0], e = reinterpret_cast<const float4*>(src)[1];
  __nv_bfloat162 v[4] = {__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w), __floats2bfloat162_rn(e.x, e.y), __floats2bfloat162_rn(e.z, e.w)};
  reinterpret_cast<uint4*>(y)[idx] = *reinterpret_cast<const uint4*>(v);
}
__global__ void gate_merge_k(const __nv_bfloat16* __restrict__ o, const float* __restrict__ p, float* __restrict__ out, int B, int L, int N, int H, int gate) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;  // one float4 of the output
  if (idx >= (long)B * L * H * (kD / 4)) return;
  const int c = idx % (kD / 4);
  long r = idx / (kD / 4);
  const int h = r % H;
  r /= H;
  const int i = r % L, b = r / L;
  const uint2 u = reinterpret_cast<const uint2*>(o + (((long)b * H + h) * L + i) * kD)[c];
  const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x)), hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  const float4 g = reinterpret_cast<const float4*>(p + (((long)b * L + i) * N + gate) * H * kD + h * kD)[c];
  reinterpret_cast<float4*>(out)[idx] = make_float4(lo.x * sigm(g.x), lo.y * sigm(g.y), hi.x * sigm(g.z), hi.y * sigm(g.w));
}

template <int CH>
void launch_mod(at::Tensor& act, const float* delta, const at::Tensor& m, int64_t off, at::Tensor& h, long rows, int c, bool has, int warps) {
  mod_ln_k<CH><<<(rows + warps - 1) / warps, warps * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      act.data_ptr<float>(), delta, m.data_ptr<float>() + off, h.data_ptr<float>(), rows, c, m.stride(0), has);
}

}  // namespace

// act [R, C] fp32 (updated in place when delta is given), delta [R, C] fp32 or empty, m [R, >= off + 2C] fp32 (row stride m.stride(0)); uses m[:, off:off+2C].
at::Tensor mod_ln(at::Tensor act, at::Tensor delta, at::Tensor m, int64_t off, int64_t warps) {
  TORCH_CHECK(act.is_cuda() && act.scalar_type() == at::kFloat && act.is_contiguous() && act.dim() == 2, "act: contiguous fp32 [R, C]");
  const int c = act.size(1);
  const long rows = act.size(0);
  TORCH_CHECK(c % 4 == 0 && c <= 1024, "C: a multiple of 4, at most 1024");
  TORCH_CHECK(m.scalar_type() == at::kFloat && m.dim() == 2 && m.size(0) == rows && m.stride(1) == 1 && m.size(1) >= off + 2 * c, "m: fp32 [R, >= off + 2C]");
  TORCH_CHECK(m.stride(0) % 4 == 0 && off % 4 == 0 && (reinterpret_cast<uintptr_t>(m.data_ptr()) % 16) == 0, "m: 16-byte aligned rows");
  TORCH_CHECK(warps >= 1 && warps <= 32, "warps per block: 1..32");
  const bool has = delta.numel() > 0;
  if (has) TORCH_CHECK(delta.scalar_type() == at::kFloat && delta.is_contiguous() && delta.sizes() == act.sizes(), "delta: contiguous fp32, the shape of act");
  const c10::cuda::CUDAGuard guard(act.device());
  at::Tensor h = at::empty(act.sizes(), act.options());
  const float* dp = has ? delta.data_ptr<float>() : nullptr;
  const int ch = (c / 4 + 31) / 32;
  if (ch <= 1) launch_mod<1>(act, dp, m, off, h, rows, c, has, warps);
  else if (ch <= 2) launch_mod<2>(act, dp, m, off, h, rows, c, has, warps);
  else if (ch <= 4) launch_mod<4>(act, dp, m, off, h, rows, c, has, warps);
  else launch_mod<8>(act, dp, m, off, h, rows, c, has, warps);
  return h;
}

// mode 0: the denoiser's token pair (160 features), mode 1: the unindexed motif rows' pair (18). res, chain [B, L] long; c1, c2 [B, L, 3] fp32 (c2 unused in
// mode 1); pm [B, L] fp32 (1 = a row with atoms: gates the features), km [B, L] fp32 (the key mask of the logits); P the packed parameters (see apnovo_step/__init__.py); sc, bi [B, L, 16] fp32.
at::Tensor pair_logits(int64_t mode, at::Tensor res, at::Tensor chain, at::Tensor c1, at::Tensor c2, at::Tensor pm, at::Tensor km, at::Tensor P, at::Tensor sc, at::Tensor bi, int64_t max_rel) {
  TORCH_CHECK(mode == 0 || mode == 1, "mode");
  TORCH_CHECK(res.is_cuda() && res.scalar_type() == at::kLong && chain.scalar_type() == at::kLong && res.is_contiguous() && chain.is_contiguous(), "res, chain: contiguous long [B, L]");
  TORCH_CHECK(c1.scalar_type() == at::kFloat && c1.is_contiguous() && c2.scalar_type() == at::kFloat && c2.is_contiguous() && pm.scalar_type() == at::kFloat && pm.is_contiguous() && km.scalar_type() == at::kFloat && km.is_contiguous(), "c1, c2, pm, km: contiguous fp32");
  TORCH_CHECK(sc.scalar_type() == at::kFloat && sc.is_contiguous() && bi.scalar_type() == at::kFloat && bi.is_contiguous() && P.scalar_type() == at::kFloat && P.is_contiguous(), "sc, bi, P: contiguous fp32");
  const int B = res.size(0), L = res.size(1);
  const int F = mode == 0 ? 160 : 18;
  const long total = (long)F * kPairC + 2 * kPairC + 2 * kMlpFloats + kPairC * kPairHeads + kPairHeads + 30;
  TORCH_CHECK(P.numel() == total, "P: ", total, " floats");
  const c10::cuda::CUDAGuard guard(res.device());
  at::Tensor out = at::empty({B, kPairHeads, L, L}, res.options().dtype(at::kBFloat16));
  const long rows = (long)B * L * L;
  const int split = mode == 0 ? 4 : 16;
  const dim3 grid((rows * split + 127) / 128);
  auto s = at::cuda::getCurrentCUDAStream();
  if (mode == 0) pair_logits_k<0, 4><<<grid, 128, 0, s>>>(res.data_ptr<long>(), chain.data_ptr<long>(), c1.data_ptr<float>(), c2.data_ptr<float>(), pm.data_ptr<float>(), km.data_ptr<float>(), P.data_ptr<float>(), sc.data_ptr<float>(), bi.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), B, L, (int)max_rel);
  else pair_logits_k<1, 16><<<grid, 128, 0, s>>>(res.data_ptr<long>(), chain.data_ptr<long>(), c1.data_ptr<float>(), c2.data_ptr<float>(), pm.data_ptr<float>(), km.data_ptr<float>(), P.data_ptr<float>(), sc.data_ptr<float>(), bi.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), B, L, (int)max_rel);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// p [B, L, N, H, 32] fp32 -> [n_out, B, H, L, 32] bf16
at::Tensor split_heads(at::Tensor p, int64_t n_out) {
  TORCH_CHECK(p.is_cuda() && p.scalar_type() == at::kFloat && p.is_contiguous() && p.dim() == 5 && p.size(4) == kD && n_out >= 1 && n_out <= p.size(2), "p: contiguous fp32 [B, L, N, H, 32]");
  const int B = p.size(0), L = p.size(1), N = p.size(2), H = p.size(3);
  const c10::cuda::CUDAGuard guard(p.device());
  at::Tensor y = at::empty({n_out, B, H, L, kD}, p.options().dtype(at::kBFloat16));
  const long total = n_out * B * H * L * (kD / 8);
  split_heads_k<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(p.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), B, L, N, H, (int)n_out);
  return y;
}
// o [B, H, L, 32] bf16 (an SDPA output), p [B, L, N, H, 32] fp32 -> [B, L, H * 32] fp32 = o * sigmoid(p[:, :, gate])
at::Tensor gate_merge(at::Tensor o, at::Tensor p, int64_t gate) {
  TORCH_CHECK(o.is_cuda() && o.scalar_type() == at::kBFloat16 && o.is_contiguous() && o.dim() == 4 && o.size(3) == kD, "o: contiguous bf16 [B, H, L, 32]");
  TORCH_CHECK(p.scalar_type() == at::kFloat && p.is_contiguous() && p.dim() == 5 && gate >= 0 && gate < p.size(2) && p.size(0) == o.size(0) && p.size(1) == o.size(2) && p.size(3) == o.size(1), "p: [B, L, N, H, 32] of the same B, L, H");
  const int B = o.size(0), H = o.size(1), L = o.size(2), N = p.size(2);
  const c10::cuda::CUDAGuard guard(o.device());
  at::Tensor out = at::empty({B, L, H * kD}, p.options());
  const long total = (long)B * L * H * (kD / 4);
  gate_merge_k<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()), p.data_ptr<float>(), out.data_ptr<float>(), B, L, N, H, (int)gate);
  return out;
}

// x [..., C] fp32 contiguous; scale, bias [C] fp32 or empty. y = LN(x) (fast variance) [* scale] [+ bias].
at::Tensor ln_rows(at::Tensor x, at::Tensor scale, at::Tensor bias) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous() && x.dim() >= 1, "x: contiguous fp32");
  const int c = x.size(-1);
  const long rows = x.numel() / c;
  if (scale.numel()) TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.is_contiguous() && scale.numel() == c, "scale: fp32 [C]");
  if (bias.numel()) TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.is_contiguous() && bias.numel() == c, "bias: fp32 [C]");
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor y = at::empty(x.sizes(), x.options());
  const int warps = 4;
  ln_rows_k<<<(rows + warps - 1) / warps, warps * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), scale.numel() ? scale.data_ptr<float>() : nullptr, bias.numel() ? bias.data_ptr<float>() : nullptr, y.data_ptr<float>(), rows, c);
  return y;
}

at::Tensor swiglu(at::Tensor t) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous() && t.dim() == 2 && t.size(1) % 8 == 0, "t: contiguous fp32 [R, 2n], n % 4 == 0");
  const c10::cuda::CUDAGuard guard(t.device());
  const long rows = t.size(0);
  const int n = t.size(1) / 2;
  at::Tensor y = at::empty({rows, n}, t.options());
  const long total = rows * (n / 4);
  swiglu_k<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(t.data_ptr<float>(), y.data_ptr<float>(), rows, n);
  return y;
}

// Self attention: p [B, L, 4, H, 32] fp32 (q, k, v, gate of one GEMM); bias [B, H, L, L] bf16 (any strides with a unit last stride).
at::Tensor attn_self(at::Tensor p, at::Tensor bias, double scale, int tc) {
  TORCH_CHECK(p.is_cuda() && p.scalar_type() == at::kFloat && p.is_contiguous() && p.dim() == 5 && p.size(2) == 4 && p.size(4) == kD, "p: contiguous fp32 [B, L, 4, H, 32]");
  TORCH_CHECK(bias.scalar_type() == at::kBFloat16 && bias.dim() == 4 && bias.stride(3) == 1, "bias: bf16 [B, H, L, L], unit last stride");
  const int B = p.size(0), L = p.size(1), H = p.size(3);
  const c10::cuda::CUDAGuard guard(p.device());
  at::Tensor out = at::empty({B, L, H * kD}, p.options());
  const long row = 4L * H * kD;
  AttnArgs a{p.data_ptr<float>(), row, 3 * H * kD, p.data_ptr<float>() + H * kD, p.data_ptr<float>() + 2 * H * kD,
             L * row, row, kD, L * row, row, kD, reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr()),
             bias.stride(0), bias.stride(1), bias.stride(2), out.data_ptr<float>(), H, L, L, (float)scale, 4};
  const bool tc_ok = tc > 0 && L >= 128 && L % 32 == 0 && L <= kMaxKeys && bias.stride(0) % 2 == 0 && bias.stride(1) % 2 == 0 && bias.stride(2) % 2 == 0 && reinterpret_cast<uintptr_t>(bias.data_ptr()) % 4 == 0;
  if (!(tc_ok && launch_attn_tc(a, B, tc - 1))) dispatch<float>(a, B);
  return out;
}

// Cross attention: p [B, L, 2, H, 32] fp32 (q, gate); kv [2, B, H, K, 32] bf16 (keys, values of the motif rows); bias [B, H, L, K] bf16 (strides may be 0).
at::Tensor attn_cross(at::Tensor p, at::Tensor kv, at::Tensor bias, double scale) {
  TORCH_CHECK(p.is_cuda() && p.scalar_type() == at::kFloat && p.is_contiguous() && p.dim() == 5 && p.size(2) == 2 && p.size(4) == kD, "p: contiguous fp32 [B, L, 2, H, 32]");
  TORCH_CHECK(kv.scalar_type() == at::kBFloat16 && kv.is_contiguous() && kv.dim() == 5 && kv.size(0) == 2 && kv.size(4) == kD, "kv: contiguous bf16 [2, B, H, K, 32]");
  TORCH_CHECK(bias.scalar_type() == at::kBFloat16 && bias.dim() == 4 && bias.stride(3) == 1, "bias: bf16 [B, H, L, K], unit last stride");
  const int B = p.size(0), L = p.size(1), H = p.size(3), K = kv.size(3);
  const c10::cuda::CUDAGuard guard(p.device());
  at::Tensor out = at::empty({B, L, H * kD}, p.options());
  const long row = 2L * H * kD;
  const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr());
  const __nv_bfloat16* vp = kp + kv.stride(0);
  AttnArgs a{p.data_ptr<float>(), row, H * kD, kp, vp, (long)H * K * kD, kD, (long)K * kD, (long)H * K * kD, kD, (long)K * kD,
             reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr()), bias.stride(0), bias.stride(1), bias.stride(2), out.data_ptr<float>(), H, L, K, (float)scale, 4};
  dispatch<__nv_bfloat16>(a, B);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mod_ln", &mod_ln, "act += delta; h = sigmoid(m[:, off:off+C]) * LN(act) + m[:, off+C:off+2C]", py::arg("act"), py::arg("delta"), py::arg("m"), py::arg("off"), py::arg("warps") = 1);
  m.def("ln_rows", &ln_rows, "row LayerNorm with the fast variance, optional affine", py::arg("x"), py::arg("scale"), py::arg("bias"));
  m.def("pair_logits", &pair_logits, "the conditioning pair stream and its attention logits, one launch", py::arg("mode"), py::arg("res"), py::arg("chain"), py::arg("c1"), py::arg("c2"), py::arg("pm"), py::arg("km"), py::arg("P"), py::arg("sc"), py::arg("bi"), py::arg("max_rel"));
  m.def("split_heads", &split_heads, "the first n_out projections of p as head-major bf16", py::arg("p"), py::arg("n_out"));
  m.def("gate_merge", &gate_merge, "o * sigmoid(gate projection of p), heads merged", py::arg("o"), py::arg("p"), py::arg("gate"));
  m.def("swiglu", &swiglu, "silu(t[:, :n]) * t[:, n:]", py::arg("t"));
  m.def("attn_self", &attn_self, "gated bf16 self attention with a pair-logit bias", py::arg("p"), py::arg("bias"), py::arg("scale"), py::arg("tc") = 1);
  m.def("attn_cross", &attn_cross, "gated bf16 cross attention over the motif rows", py::arg("p"), py::arg("kv"), py::arg("bias"), py::arg("scale"));
}
