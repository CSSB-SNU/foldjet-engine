// embed.cu -- RFD4-Proteina initial pair representation (PairReprBuilder) as one pass forward and one pass backward, H100.
//
// Upstream builds the pair features as dense [B, N, N, K] tensors (one-hot distance bins, one-hot bond orders and path lengths,
// 0/1 equality flags, plain values), concatenates them, masks them, projects K -> H with a bias-free Linear, RMSNorms the result
// (weight), masks it, and applies the AdaLN of the per-example conditioning (RMSNorm without weight, x * gamma[b] + beta[b]) and
// the mask again: about 60 kernels forward and as many backward, each reading or writing the whole pair tensor.
// Every feature channel is one-hot or a single value, so the projection is a sum of a few weight columns: here every pair row
// (b, i, j) reads its feature indices, sums those columns of the bf16-rounded weight (what autocast feeds the GEMM) in fp32, and
// runs the two RMSNorms and the AdaLN in registers, with the bf16 roundings upstream's kernels make at the same places:
//   y  = bf16(sum_k x_k W[:, k])                     (the Linear, bf16 output)
//   n1 = bf16(y rsqrt(mean(y^2) + eps1) w)            (ln_out, fp32 inside, bf16 output)
//   n2 = bf16(n1 rsqrt(mean(n1^2) + eps2))            (the AdaLN norm, no weight)
//   z  = bf16(bf16(n2 gamma[b]) + beta[b])            (two bf16 operations), z = 0 where the pair is masked.
// Backward (fp32): with r1, r2 the two rsqrt and the unrounded normalized rows y^ = y r1, n2^ = n1 r2,
//   dbeta[b] += dz, dgamma[b] += dz n2, dn2 = dz gamma;  dn1 = r2 (dn2 - n2^ mean(dn2 n2^));  dw += dn1 y^;  dy^ = dn1 w;
//   dy = r1 (dy^ - y^ mean(dy^ y^));  dW[:, k] += x_k dy  (only the active channels of the row).
// The weight-gradient sum runs per block in shared memory, each thread owning one output channel (no atomics, a fixed order),
// then one reduce kernel adds the per-block partials in block order: the result does not depend on the schedule.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;
#define DEVI __device__ __forceinline__
#define MAXF 16

// feature kinds
enum { F_DIST = 0, F_ONEHOT = 1, F_VALUE = 2, F_EQUAL = 3 };

struct Feat {
  const void* src;  // F_DIST: coordinates [B, N, 3]; F_ONEHOT / F_VALUE: [B, N, N]; F_EQUAL: [B, N]
  int kind, col, dim, code;  // code: 0 uint8/bool, 1 int32, 2 int64, 3 fp32, 4 bf16, 5 fp16, 6 int16, 7 int8
};
struct Feats {
  Feat f[MAXF];
  float lim[64];  // F_DIST bin limits (upstream's torch.linspace values)
  int nf, nlim, B, N;
};

DEVI float ldv(const void* p, int code, long i) {
  switch (code) {
    case 0: return (float)reinterpret_cast<const uint8_t*>(p)[i];
    case 1: return (float)reinterpret_cast<const int*>(p)[i];
    case 2: return (float)reinterpret_cast<const long long*>(p)[i];
    case 3: return reinterpret_cast<const float*>(p)[i];
    case 4: return __bfloat162float(reinterpret_cast<const bf16*>(p)[i]);
    case 5: return __half2float(reinterpret_cast<const __half*>(p)[i]);
    case 6: return (float)reinterpret_cast<const int16_t*>(p)[i];
    default: return (float)reinterpret_cast<const int8_t*>(p)[i];
  }
}
DEVI long ldi(const void* p, int code, long i) {
  switch (code) {
    case 0: return (long)reinterpret_cast<const uint8_t*>(p)[i];
    case 1: return (long)reinterpret_cast<const int*>(p)[i];
    case 2: return (long)reinterpret_cast<const long long*>(p)[i];
    case 6: return (long)reinterpret_cast<const int16_t*>(p)[i];
    case 7: return (long)reinterpret_cast<const int8_t*>(p)[i];
    default: return (long)ldv(p, code, i);
  }
}
DEVI float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// the active channels of pair (b, i, j): column and value; returns how many
DEVI int active(const Feats& F, int b, int i, int j, int* col, float* val) {
  const int N = F.N;
  const long bij = ((long)b * N + i) * N + j, bi = (long)b * N + i, bj = (long)b * N + j;
  int n = 0;
  for (int f = 0; f < F.nf; f++) {
    const Feat& d = F.f[f];
    if (d.kind == F_DIST) {
      float xi = ldv(d.src, d.code, bi * 3), yi = ldv(d.src, d.code, bi * 3 + 1), zi = ldv(d.src, d.code, bi * 3 + 2);
      float xj = ldv(d.src, d.code, bj * 3), yj = ldv(d.src, d.code, bj * 3 + 1), zj = ldv(d.src, d.code, bj * 3 + 2);
      float dx = xi - xj, dy = yi - yj, dz = zi - zj;
      float dist = sqrtf(dx * dx + dy * dy + dz * dz);
      int k = 0;  // torch.bucketize(right=False): the number of limits below the value
      for (int l = 0; l < F.nlim; l++) k += F.lim[l] < dist;
      col[n] = d.col + k; val[n] = 1.f; n++;
    } else if (d.kind == F_ONEHOT) {
      long k = ldi(d.src, d.code, bij);
      if (k > d.dim - 1) k = d.dim - 1;
      col[n] = d.col + (int)k; val[n] = 1.f; n++;
    } else if (d.kind == F_VALUE) {
      float v = ldv(d.src, d.code, bij);
      if (v != 0.f) { col[n] = d.col; val[n] = v; n++; }
    } else {
      if (ldi(d.src, d.code, bi) == ldi(d.src, d.code, bj)) { col[n] = d.col; val[n] = 1.f; n++; }
    }
  }
  return n;
}

template <int CH>
DEVI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// lane channels: c = q * 128 + lane * 4 + e, q < CH = H / 128, e < 4
template <int CH>
DEVI void gather(const bf16* Wt, int H, const int* col, const float* val, int n, int lane, float* y) {
#pragma unroll
  for (int t = 0; t < CH * 4; t++) y[t] = 0.f;
  for (int a = 0; a < n; a++) {
    const bf16* w = Wt + (long)col[a] * H + lane * 4;
    float v = val[a];
#pragma unroll
    for (int q = 0; q < CH; q++) {
      uint2 u = *reinterpret_cast<const uint2*>(w + q * 128);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
      float2 f0 = __bfloat1622float2(h[0]), f1 = __bfloat1622float2(h[1]);
      y[q * 4 + 0] += v * f0.x; y[q * 4 + 1] += v * f0.y; y[q * 4 + 2] += v * f1.x; y[q * 4 + 3] += v * f1.y;
    }
  }
}

// forward rows: y (bf16-rounded), r1, n1 (bf16-rounded), r2
template <int CH>
DEVI void norms(float* y, const float* lw, float inv_h, float eps1, float eps2, float& r1, float& r2, float* n1) {
  float s = 0.f;
#pragma unroll
  for (int t = 0; t < CH * 4; t++) { y[t] = rbf(y[t]); s += y[t] * y[t]; }
  r1 = rsqrtf(warp_sum<CH>(s) * inv_h + eps1);
  float s2 = 0.f;
#pragma unroll
  for (int t = 0; t < CH * 4; t++) { n1[t] = rbf(y[t] * r1 * lw[t]); s2 += n1[t] * n1[t]; }
  r2 = rsqrtf(warp_sum<CH>(s2) * inv_h + eps2);
}

template <int CH>
__global__ void __launch_bounds__(256) k_pair_fwd(Feats F, const float* __restrict__ W, int K, const float* __restrict__ lnw,
                                                  const bf16* __restrict__ gamma, const bf16* __restrict__ beta,
                                                  const uint8_t* __restrict__ mask, bf16* __restrict__ out, bf16* __restrict__ wt_out,
                                                  float eps1, float eps2) {
  constexpr int H = CH * 128;
  extern __shared__ __align__(16) unsigned char smem[];
  bf16* Wt = reinterpret_cast<bf16*>(smem);  // [K][H], the bf16-rounded weight, transposed
  for (int idx = threadIdx.x; idx < K * H; idx += blockDim.x) {
    int k = idx / H, c = idx - k * H;
    bf16 v = __float2bfloat16_rn(W[(long)c * K + k]);
    Wt[idx] = v;
    if (blockIdx.x == 0 && wt_out != nullptr) wt_out[idx] = v;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  const int N = F.N;
  const long rows = (long)F.B * N * N;
  float lw[CH * 4];
#pragma unroll
  for (int q = 0; q < CH; q++)
#pragma unroll
    for (int e = 0; e < 4; e++) lw[q * 4 + e] = lnw[q * 128 + lane * 4 + e];
  const float inv_h = 1.f / H;
  for (long row = (long)blockIdx.x * warps + (threadIdx.x >> 5); row < rows; row += (long)gridDim.x * warps) {
    int b = (int)(row / ((long)N * N)); int ij = (int)(row - (long)b * N * N); int i = ij / N, j = ij - i * N;
    bf16* o = out + row * H + lane * 4;
    if (!(mask[(long)b * N + i] && mask[(long)b * N + j])) {
#pragma unroll
      for (int q = 0; q < CH; q++) *reinterpret_cast<uint2*>(o + q * 128) = make_uint2(0u, 0u);
      continue;
    }
    int col[MAXF]; float val[MAXF];
    int n = active(F, b, i, j, col, val);
    float y[CH * 4], n1[CH * 4], r1, r2;
    gather<CH>(Wt, H, col, val, n, lane, y);
    norms<CH>(y, lw, inv_h, eps1, eps2, r1, r2, n1);
#pragma unroll
    for (int q = 0; q < CH; q++) {
      float z[4];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        int c = q * 128 + lane * 4 + e;
        float n2 = rbf(n1[q * 4 + e] * r2);
        z[e] = rbf(rbf(n2 * __bfloat162float(gamma[(long)b * H + c])) + __bfloat162float(beta[(long)b * H + c]));
      }
      __nv_bfloat162 h0 = __floats2bfloat162_rn(z[0], z[1]), h1 = __floats2bfloat162_rn(z[2], z[3]);
      uint2 u; u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(o + q * 128) = u;
    }
  }
}

// one block per (chunk, b); H threads, each owning output channel c in the weight-gradient sum
template <int CH, int T>
__global__ void __launch_bounds__(CH * 128) k_pair_bwd(Feats F, const bf16* __restrict__ Wt, int K, const float* __restrict__ lnw,
                                                       const bf16* __restrict__ gamma, const uint8_t* __restrict__ mask,
                                                       const bf16* __restrict__ dz, float* __restrict__ part_w, float* __restrict__ part_v,
                                                       float eps1, float eps2) {
  constexpr int H = CH * 128, NW = H / 32;
  extern __shared__ __align__(16) unsigned char smem[];
  float* acc = reinterpret_cast<float*>(smem);   // [K][H]
  float* dyt = acc + (long)K * H;                // [T][H]
  int* tcol = reinterpret_cast<int*>(dyt + T * H);  // [T][MAXF]
  float* tval = reinterpret_cast<float*>(tcol + T * MAXF);
  int* tcnt = reinterpret_cast<int*>(tval + T * MAXF);  // [T]
  const int c = threadIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int b = blockIdx.y, N = F.N;
  for (int k = 0; k < K; k++) acc[k * H + c] = 0.f;
  const long per_b = (long)N * N, chunk = (per_b + gridDim.x - 1) / gridDim.x;
  const long r0 = (long)blockIdx.x * chunk, r1e = min(per_b, r0 + chunk);
  float lw[CH * 4], g[CH * 4], ag[CH * 4], ab[CH * 4], aw[CH * 4];
#pragma unroll
  for (int q = 0; q < CH; q++)
#pragma unroll
    for (int e = 0; e < 4; e++) {
      int ch = q * 128 + lane * 4 + e;
      lw[q * 4 + e] = lnw[ch]; g[q * 4 + e] = __bfloat162float(gamma[(long)b * H + ch]);
      ag[q * 4 + e] = ab[q * 4 + e] = aw[q * 4 + e] = 0.f;
    }
  const float inv_h = 1.f / H;
  __syncthreads();
  for (long base = r0; base < r1e; base += T) {
    for (int t = w; t < T; t += NW) {
      long ij = base + t;
      int n = 0;
      float dy[CH * 4];
#pragma unroll
      for (int u = 0; u < CH * 4; u++) dy[u] = 0.f;
      int col[MAXF]; float val[MAXF];
      if (ij < r1e) {
        int i = (int)(ij / N), j = (int)(ij - (long)i * N);
        if (mask[(long)b * N + i] && mask[(long)b * N + j]) {
          n = active(F, b, i, j, col, val);
          float y[CH * 4], n1[CH * 4], r1, r2;
          gather<CH>(Wt, H, col, val, n, lane, y);
          norms<CH>(y, lw, inv_h, eps1, eps2, r1, r2, n1);
          const bf16* d = dz + ((long)b * per_b + ij) * H + lane * 4;
          float dn2[CH * 4], n2h[CH * 4], s = 0.f;
#pragma unroll
          for (int q = 0; q < CH; q++) {
            uint2 u = *reinterpret_cast<const uint2*>(d + q * 128);
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
            float2 f0 = __bfloat1622float2(h[0]), f1 = __bfloat1622float2(h[1]);
            float dd[4] = {f0.x, f0.y, f1.x, f1.y};
#pragma unroll
            for (int e = 0; e < 4; e++) {
              int t2 = q * 4 + e;
              float n2 = rbf(n1[t2] * r2);
              ab[t2] += dd[e]; ag[t2] += dd[e] * n2;
              dn2[t2] = dd[e] * g[t2];
              n2h[t2] = n1[t2] * r2;
              s += dn2[t2] * n2h[t2];
            }
          }
          float m2 = warp_sum<CH>(s) * inv_h, s1 = 0.f;
          float yh[CH * 4], dyh[CH * 4];
#pragma unroll
          for (int t2 = 0; t2 < CH * 4; t2++) {
            float dn1 = r2 * (dn2[t2] - n2h[t2] * m2);
            yh[t2] = y[t2] * r1;
            aw[t2] += dn1 * yh[t2];
            dyh[t2] = dn1 * lw[t2];
            s1 += dyh[t2] * yh[t2];
          }
          float m1 = warp_sum<CH>(s1) * inv_h;
#pragma unroll
          for (int t2 = 0; t2 < CH * 4; t2++) dy[t2] = r1 * (dyh[t2] - yh[t2] * m1);
        }
      }
      float* dst = dyt + t * H + lane * 4;
#pragma unroll
      for (int q = 0; q < CH; q++) *reinterpret_cast<float4*>(dst + q * 128) = make_float4(dy[q * 4], dy[q * 4 + 1], dy[q * 4 + 2], dy[q * 4 + 3]);
      if (lane == 0) {
        tcnt[t] = n;
        for (int a = 0; a < n; a++) { tcol[t * MAXF + a] = col[a]; tval[t * MAXF + a] = val[a]; }
      }
    }
    __syncthreads();
    for (int t = 0; t < T; t++) {
      float v = dyt[t * H + c];
      int n = tcnt[t];
      for (int a = 0; a < n; a++) acc[tcol[t * MAXF + a] * H + c] += tval[t * MAXF + a] * v;
    }
    __syncthreads();
  }
  const long blk = (long)b * gridDim.x + blockIdx.x;
  float* pw = part_w + blk * K * H;
  for (int k = 0; k < K; k++) pw[k * H + c] = acc[k * H + c];
  // the per-warp sums of dgamma, dbeta, dw: through shared memory, added in warp order
  float* red = dyt;  // reuses [NW][H] of the tile (T >= NW)
  float* pv = part_v + blk * 3 * H;
  for (int qn = 0; qn < 3; qn++) {
    const float* src = qn == 0 ? ag : qn == 1 ? ab : aw;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < CH; q++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[w * H + q * 128 + lane * 4 + e] = src[q * 4 + e];
    __syncthreads();
    float s = 0.f;
    for (int u = 0; u < NW; u++) s += red[u * H + c];
    pv[qn * H + c] = s;
  }
}

// dW [H][K] (the Linear's layout) = sum over all blocks; dgamma, dbeta [B][H] over b's blocks; dw [H] over all
__global__ void k_pair_reduce(const float* __restrict__ part_w, const float* __restrict__ part_v, int nb, int B, int K, int H,
                              float* __restrict__ dW, float* __restrict__ dg, float* __restrict__ db, float* __restrict__ dw) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long KH = (long)K * H;
  if (idx < KH) {
    int k = (int)(idx / H), c = (int)(idx - (long)k * H);
    float s = 0.f;
    for (int blk = 0; blk < nb * B; blk++) s += part_w[blk * KH + idx];
    dW[(long)c * K + k] = s;
  } else if (idx < KH + (long)B * H) {
    long r = idx - KH; int b = (int)(r / H), c = (int)(r - (long)b * H);
    float sg = 0.f, sb = 0.f;
    for (int blk = 0; blk < nb; blk++) {
      const float* pv = part_v + ((long)b * nb + blk) * 3 * H;
      sg += pv[c]; sb += pv[H + c];
    }
    dg[(long)b * H + c] = sg; db[(long)b * H + c] = sb;
  } else if (idx < KH + (long)B * H + H) {
    int c = (int)(idx - KH - (long)B * H);
    float s = 0.f;
    for (int blk = 0; blk < nb * B; blk++) s += part_v[(long)blk * 3 * H + 2 * H + c];
    dw[c] = s;
  }
}

static int code_of(const at::Tensor& t) {
  switch (t.scalar_type()) {
    case at::kBool: case at::kByte: return 0;
    case at::kInt: return 1;
    case at::kLong: return 2;
    case at::kFloat: return 3;
    case at::kBFloat16: return 4;
    case at::kHalf: return 5;
    case at::kShort: return 6;
    case at::kChar: return 7;
    default: TORCH_CHECK(false, "pair feature dtype ", t.scalar_type()); return -1;
  }
}

static Feats make_feats(const std::vector<at::Tensor>& srcs, const std::vector<int64_t>& kinds, const std::vector<int64_t>& cols,
                        const std::vector<int64_t>& dims, const std::vector<double>& limits, int64_t B, int64_t N) {
  Feats F;
  TORCH_CHECK((int)srcs.size() <= MAXF && srcs.size() == kinds.size() && kinds.size() == cols.size() && cols.size() == dims.size());
  TORCH_CHECK((int)limits.size() <= 64);
  F.nf = (int)srcs.size(); F.nlim = (int)limits.size(); F.B = (int)B; F.N = (int)N;
  for (int l = 0; l < F.nlim; l++) F.lim[l] = (float)limits[l];
  for (int f = 0; f < F.nf; f++) {
    TORCH_CHECK(srcs[f].is_cuda() && srcs[f].is_contiguous(), "pair feature ", f, " must be a contiguous CUDA tensor");
    F.f[f].src = srcs[f].data_ptr(); F.f[f].kind = (int)kinds[f]; F.f[f].col = (int)cols[f]; F.f[f].dim = (int)dims[f];
    F.f[f].code = code_of(srcs[f]);
  }
  return F;
}

#define DISPATCH_CH(H, ...)                          \
  if (H == 384) { constexpr int CH = 3; __VA_ARGS__ } \
  else if (H == 256) { constexpr int CH = 2; __VA_ARGS__ } \
  else if (H == 128) { constexpr int CH = 1; __VA_ARGS__ } \
  else TORCH_CHECK(false, "pair width ", H, ": 128, 256 or 384");

std::vector<at::Tensor> pair_fwd(std::vector<at::Tensor> srcs, std::vector<int64_t> kinds, std::vector<int64_t> cols, std::vector<int64_t> dims,
                                 std::vector<double> limits, at::Tensor W, at::Tensor lnw, at::Tensor gamma, at::Tensor beta, at::Tensor mask,
                                 double eps1, double eps2) {
  const int64_t B = mask.size(0), N = mask.size(1), H = W.size(0), K = W.size(1);
  TORCH_CHECK(W.scalar_type() == at::kFloat && W.is_contiguous() && lnw.scalar_type() == at::kFloat && lnw.numel() == H);
  TORCH_CHECK(gamma.scalar_type() == at::kBFloat16 && beta.scalar_type() == at::kBFloat16 && gamma.is_contiguous() && beta.is_contiguous());
  TORCH_CHECK(gamma.numel() == B * H && beta.numel() == B * H && mask.scalar_type() == at::kBool && mask.is_contiguous());
  Feats F = make_feats(srcs, kinds, cols, dims, limits, B, N);
  auto out = at::empty({B, N, N, H}, W.options().dtype(at::kBFloat16));
  auto wt = at::empty({K, H}, W.options().dtype(at::kBFloat16));
  const size_t smem = (size_t)K * H * 2;
  auto s = at::cuda::getCurrentCUDAStream();
  int dev; cudaGetDevice(&dev); int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  long rows = B * N * N; int blocks = (int)std::min<long>((rows + 7) / 8, (long)sms * 2);
  DISPATCH_CH(H, {
    cudaFuncSetAttribute(k_pair_fwd<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    k_pair_fwd<CH><<<blocks, 256, smem, s>>>(F, W.data_ptr<float>(), (int)K, lnw.data_ptr<float>(),
        reinterpret_cast<const bf16*>(gamma.data_ptr()), reinterpret_cast<const bf16*>(beta.data_ptr()),
        reinterpret_cast<const uint8_t*>(mask.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), reinterpret_cast<bf16*>(wt.data_ptr()),
        (float)eps1, (float)eps2);
  })
  return {out, wt};
}

std::vector<at::Tensor> pair_bwd(std::vector<at::Tensor> srcs, std::vector<int64_t> kinds, std::vector<int64_t> cols, std::vector<int64_t> dims,
                                 std::vector<double> limits, at::Tensor wt, at::Tensor lnw, at::Tensor gamma, at::Tensor mask, at::Tensor dz,
                                 double eps1, double eps2) {
  const int64_t B = mask.size(0), N = mask.size(1), K = wt.size(0), H = wt.size(1);
  TORCH_CHECK(dz.scalar_type() == at::kBFloat16 && dz.is_contiguous() && dz.numel() == B * N * N * H);
  Feats F = make_feats(srcs, kinds, cols, dims, limits, B, N);
  int dev; cudaGetDevice(&dev); int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const int nb = (int)std::max<int64_t>(1, sms / B);
  auto opt = lnw.options();
  auto part_w = at::empty({(int64_t)nb * B, K, H}, opt);
  auto part_v = at::empty({(int64_t)nb * B, 3, H}, opt);
  auto dW = at::empty({H, K}, opt), dg = at::empty({B, H}, opt), db = at::empty({B, H}, opt), dw = at::empty({H}, opt);
  auto s = at::cuda::getCurrentCUDAStream();
  constexpr int T = 24;
  DISPATCH_CH(H, {
    const size_t smem = (size_t)K * H * 4 + (size_t)T * H * 4 + (size_t)T * MAXF * 8 + T * 4;
    TORCH_CHECK(smem <= 227 * 1024, "pair embedding backward: ", K, " feature channels need ", smem, " bytes of shared memory");
    cudaFuncSetAttribute(k_pair_bwd<CH, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    k_pair_bwd<CH, T><<<dim3(nb, B), CH * 128, smem, s>>>(F, reinterpret_cast<const bf16*>(wt.data_ptr()), (int)K, lnw.data_ptr<float>(),
        reinterpret_cast<const bf16*>(gamma.data_ptr()), reinterpret_cast<const uint8_t*>(mask.data_ptr()),
        reinterpret_cast<const bf16*>(dz.data_ptr()), part_w.data_ptr<float>(), part_v.data_ptr<float>(), (float)eps1, (float)eps2);
  })
  long total = K * H + B * H + H;
  k_pair_reduce<<<(int)((total + 255) / 256), 256, 0, s>>>(part_w.data_ptr<float>(), part_v.data_ptr<float>(), nb, (int)B, (int)K, (int)H,
                                                         dW.data_ptr<float>(), dg.data_ptr<float>(), db.data_ptr<float>(), dw.data_ptr<float>());
  return {dW, dw, dg, db};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pair_fwd", &pair_fwd);
  m.def("pair_bwd", &pair_bwd);
}
