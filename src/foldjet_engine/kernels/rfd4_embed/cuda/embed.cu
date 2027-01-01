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
// dy is written in bf16 (upstream's Linear backward reads a bf16 output gradient under autocast) with the dense feature rows x (bf16,
// exact), and dW = dy^T x is one cuBLAS GEMM with fp32 accumulation, as upstream's. dgamma, dbeta, dw: per-block sums added in
// block order by a small reduce kernel (no atomics: the result does not depend on the schedule).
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

// the feature slots of pair (b, i, j): per feature f one word, its active column (high 16 bits; 0xFFFF: none) and value (low 16
// bits, bf16: what autocast feeds the Linear). A warp computes the slots of 32 rows at once (one row per lane) and broadcasts them
// row by row (shuffles), so no load is made twice.
#define NONE 0xFFFF0000u
DEVI uint32_t pack_slot(int col, float v) {
  const bf16 h = __float2bfloat16_rn(v);
  return ((uint32_t)col << 16) | (uint32_t)(*reinterpret_cast<const uint16_t*>(&h));
}
DEVI int slot_col(uint32_t s) { const int c = (int)(s >> 16); return c == 0xFFFF ? -1 : c; }
DEVI float slot_val(uint32_t s) { const uint16_t u = (uint16_t)(s & 0xFFFFu); return __bfloat162float(*reinterpret_cast<const bf16*>(&u)); }

DEVI void slots(const Feats& F, int b, int i, int j, uint32_t* p) {
  const int N = F.N;
  const long bij = ((long)b * N + i) * N + j, bi = (long)b * N + i, bj = (long)b * N + j;
#pragma unroll
  for (int f = 0; f < MAXF; f++) {
    p[f] = NONE;
    if (f < F.nf) {
      const Feat& d = F.f[f];
      if (d.kind == F_DIST) {
        float xi = ldv(d.src, d.code, bi * 3), yi = ldv(d.src, d.code, bi * 3 + 1), zi = ldv(d.src, d.code, bi * 3 + 2);
        float xj = ldv(d.src, d.code, bj * 3), yj = ldv(d.src, d.code, bj * 3 + 1), zj = ldv(d.src, d.code, bj * 3 + 2);
        float dx = xi - xj, dy = yi - yj, dz = zi - zj;
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        int k = 0;  // torch.bucketize(right=False): the number of limits below the value
        for (int l = 0; l < F.nlim; l++) k += F.lim[l] < dist;
        p[f] = pack_slot(d.col + k, 1.f);
      } else if (d.kind == F_ONEHOT) {
        long k = ldi(d.src, d.code, bij);
        if (k > d.dim - 1) k = d.dim - 1;
        p[f] = pack_slot(d.col + (int)k, 1.f);
      } else if (d.kind == F_VALUE) {
        float v = ldv(d.src, d.code, bij);
        if (v != 0.f) p[f] = pack_slot(d.col, v);
      } else if (ldi(d.src, d.code, bi) == ldi(d.src, d.code, bj)) {
        p[f] = pack_slot(d.col, 1.f);
      }
    }
  }
}

template <int CH>
DEVI float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// lane channels: c = q * 128 + lane * 4 + e, q < CH = H / 128, e < 4; Wt [K][H] bf16 in shared memory
template <int CH>
DEVI void gather(const bf16* Wt, int nf, const uint32_t* p, int r, int lane, float* y) {
  constexpr int H = CH * 128;
#pragma unroll
  for (int t = 0; t < CH * 4; t++) y[t] = 0.f;
#pragma unroll
  for (int f = 0; f < MAXF; f++) {
    if (f >= nf) break;
    const uint32_t s = __shfl_sync(0xffffffffu, p[f], r);   // row r's slot f, from lane r
    const int col = slot_col(s);
    if (col < 0) continue;
    const bf16* w = Wt + col * H + lane * 4;
    const float v = slot_val(s);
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

DEVI uint2 pack4(float a, float b, float c, float d) {
  __nv_bfloat162 h0 = __floats2bfloat162_rn(a, b), h1 = __floats2bfloat162_rn(c, d);
  uint2 u; u.x = *reinterpret_cast<uint32_t*>(&h0); u.y = *reinterpret_cast<uint32_t*>(&h1);
  return u;
}

// the rows of batch b this block owns: a multiple of 32 per block
DEVI void block_rows(int N, long& r0, long& r1) {
  const long per_b = (long)N * N;
  long chunk = (per_b + gridDim.x - 1) / gridDim.x;
  chunk = (chunk + 31) / 32 * 32;
  r0 = min(per_b, (long)blockIdx.x * chunk); r1 = min(per_b, r0 + chunk);
}

// wt [K][H] = bf16(W [H][K])^T once per call, through 32 x 32 shared tiles (both sides coalesced, no bank conflicts)
__global__ void k_wt(const float* __restrict__ W, int H, int K, bf16* __restrict__ wt) {
  __shared__ float tile[32][33];
  const int c0 = blockIdx.y * 32, k0 = blockIdx.x * 32;
  for (int y = threadIdx.y; y < 32; y += blockDim.y) {
    const int c = c0 + y, k = k0 + threadIdx.x;
    tile[y][threadIdx.x] = (c < H && k < K) ? W[(long)c * K + k] : 0.f;
  }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += blockDim.y) {
    const int k = k0 + y, c = c0 + threadIdx.x;
    if (k < K && c < H) wt[(long)k * H + c] = __float2bfloat16_rn(tile[threadIdx.x][y]);
  }
}

// grid (blocks per example, B), 256 threads: a warp takes 32 rows at a time
template <int CH>
__global__ void __launch_bounds__(256) k_pair_fwd(Feats F, const bf16* __restrict__ wt, int K, const float* __restrict__ lnw,
                                                  const bf16* __restrict__ gamma, const bf16* __restrict__ beta,
                                                  const uint8_t* __restrict__ mask, bf16* __restrict__ out, float eps1, float eps2) {
  constexpr int H = CH * 128;
  extern __shared__ __align__(16) unsigned char smem[];
  bf16* Wt = reinterpret_cast<bf16*>(smem);  // [K][H], the bf16-rounded weight, transposed (k_wt)
  for (int idx = threadIdx.x; idx < K * H / 8; idx += blockDim.x)
    reinterpret_cast<uint4*>(Wt)[idx] = reinterpret_cast<const uint4*>(wt)[idx];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int b = blockIdx.y, N = F.N;
  const long per_b = (long)N * N;
  long r0, r1e; block_rows(N, r0, r1e);
  float lw[CH * 4], g[CH * 4], be[CH * 4];
#pragma unroll
  for (int q = 0; q < CH; q++)
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int ch = q * 128 + lane * 4 + e;
      lw[q * 4 + e] = lnw[ch];
      g[q * 4 + e] = __bfloat162float(gamma[(long)b * H + ch]); be[q * 4 + e] = __bfloat162float(beta[(long)b * H + ch]);
    }
  const float inv_h = 1.f / H;
  for (long base = r0 + warp * 32; base < r1e; base += nw * 32) {
    const long my = base + lane;
    uint32_t p[MAXF];
    bool live = false;
    int i = 0, j = 0;
    if (my < r1e) { i = (int)(my / N); j = (int)(my - (long)i * N); live = mask[(long)b * N + i] && mask[(long)b * N + j]; }
    slots(F, b, i, j, p);
    const unsigned lm = __ballot_sync(0xffffffffu, live);
    const int nr = (int)min(32L, r1e - base);
    for (int r = 0; r < nr; r++) {
      bf16* o = out + ((long)b * per_b + base + r) * H + lane * 4;
      if (!((lm >> r) & 1u)) {
#pragma unroll
        for (int q = 0; q < CH; q++) *reinterpret_cast<uint2*>(o + q * 128) = make_uint2(0u, 0u);
        continue;
      }
      float y[CH * 4], n1[CH * 4], s1, s2;
      gather<CH>(Wt, F.nf, p, r, lane, y);
      norms<CH>(y, lw, inv_h, eps1, eps2, s1, s2, n1);
#pragma unroll
      for (int q = 0; q < CH; q++) {
        float z[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int t = q * 4 + e;
          const float n2 = rbf(n1[t] * s2);
          z[e] = rbf(rbf(n2 * g[t]) + be[t]);
        }
        *reinterpret_cast<uint2*>(o + q * 128) = pack4(z[0], z[1], z[2], z[3]);
      }
    }
  }
}

// backward rows: dy = d(Linear output) in bf16 (what upstream's Linear backward reads under autocast) and the feature row x (bf16,
// [Kp] per row, exact: 0 / 1 / small integers) for one GEMM dW = dy^T x; dgamma, dbeta, dw as per-block partials (register sums
// per lane, added over the warps in order). Masked rows: dy = 0, x = 0.
template <int CH>
__global__ void __launch_bounds__(256) k_pair_bwd(Feats F, const bf16* __restrict__ wt, int K, int Kp, const float* __restrict__ lnw,
                                                  const bf16* __restrict__ gamma, const uint8_t* __restrict__ mask,
                                                  const bf16* __restrict__ dz, bf16* __restrict__ dy_out, bf16* __restrict__ x_out,
                                                  float* __restrict__ part_v, float eps1, float eps2) {
  constexpr int H = CH * 128;
  extern __shared__ __align__(16) unsigned char smem[];
  bf16* Wt = reinterpret_cast<bf16*>(smem);                       // [K][H]
  float* red = reinterpret_cast<float*>(smem + (((size_t)K * H * 2 + 15) / 16) * 16);   // [warps][H]
  for (int idx = threadIdx.x; idx < K * H / 8; idx += blockDim.x)
    reinterpret_cast<uint4*>(Wt)[idx] = reinterpret_cast<const uint4*>(wt)[idx];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int b = blockIdx.y, N = F.N;
  const long per_b = (long)N * N;
  long r0, r1e; block_rows(N, r0, r1e);
  float lw[CH * 4], g[CH * 4], ag[CH * 4], ab[CH * 4], aw[CH * 4];
#pragma unroll
  for (int q = 0; q < CH; q++)
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int ch = q * 128 + lane * 4 + e;
      lw[q * 4 + e] = lnw[ch]; g[q * 4 + e] = __bfloat162float(gamma[(long)b * H + ch]);
      ag[q * 4 + e] = ab[q * 4 + e] = aw[q * 4 + e] = 0.f;
    }
  const float inv_h = 1.f / H;
  for (long base = r0 + warp * 32; base < r1e; base += nw * 32) {
    const long my = base + lane;
    uint32_t p[MAXF];
    bool live = false;
    int i = 0, j = 0;
    if (my < r1e) { i = (int)(my / N); j = (int)(my - (long)i * N); live = mask[(long)b * N + i] && mask[(long)b * N + j]; }
    slots(F, b, i, j, p);
    const unsigned lm = __ballot_sync(0xffffffffu, live);
    const int nr = (int)min(32L, r1e - base);
    for (int r = 0; r < nr; r++) {
      const long row = (long)b * per_b + base + r;
      bf16* dyo = dy_out + row * H + lane * 4;
      bf16* xo = x_out + row * Kp;
      if (!((lm >> r) & 1u)) {
#pragma unroll
        for (int q = 0; q < CH; q++) *reinterpret_cast<uint2*>(dyo + q * 128) = make_uint2(0u, 0u);
        if (lane * 4 < Kp) *reinterpret_cast<uint2*>(xo + lane * 4) = make_uint2(0u, 0u);
        continue;
      }
      float y[CH * 4], n1[CH * 4], s1, s2;
      gather<CH>(Wt, F.nf, p, r, lane, y);
      norms<CH>(y, lw, inv_h, eps1, eps2, s1, s2, n1);
      const bf16* d = dz + row * H + lane * 4;
      float dn2[CH * 4], n2h[CH * 4], s = 0.f;
#pragma unroll
      for (int q = 0; q < CH; q++) {
        uint2 u = *reinterpret_cast<const uint2*>(d + q * 128);
        const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(hh[0]), f1 = __bfloat1622float2(hh[1]);
        const float dd[4] = {f0.x, f0.y, f1.x, f1.y};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int t = q * 4 + e;
          const float n2 = rbf(n1[t] * s2);
          ab[t] += dd[e]; ag[t] += dd[e] * n2;
          dn2[t] = dd[e] * g[t];
          n2h[t] = n1[t] * s2;
          s += dn2[t] * n2h[t];
        }
      }
      const float m2 = warp_sum<CH>(s) * inv_h;
      float yh[CH * 4], dyh[CH * 4], t1 = 0.f;
#pragma unroll
      for (int t = 0; t < CH * 4; t++) {
        const float dn1 = s2 * (dn2[t] - n2h[t] * m2);
        yh[t] = y[t] * s1;
        aw[t] += dn1 * yh[t];
        dyh[t] = dn1 * lw[t];
        t1 += dyh[t] * yh[t];
      }
      const float m1 = warp_sum<CH>(t1) * inv_h;
#pragma unroll
      for (int q = 0; q < CH; q++) {
        float o[4];
#pragma unroll
        for (int e = 0; e < 4; e++) { const int t = q * 4 + e; o[e] = s1 * (dyh[t] - yh[t] * m1); }
        *reinterpret_cast<uint2*>(dyo + q * 128) = pack4(o[0], o[1], o[2], o[3]);
      }
      {  // the feature row: lane l writes columns 4 l .. 4 l + 3 (Kp <= 128)
        const int k0 = lane * 4;
        float xv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int f = 0; f < MAXF; f++) {
          if (f >= F.nf) break;
          const uint32_t s = __shfl_sync(0xffffffffu, p[f], r);
          const int col = slot_col(s);
          const float v = slot_val(s);
#pragma unroll
          for (int e = 0; e < 4; e++) xv[e] += col == k0 + e ? v : 0.f;
        }
        if (k0 < Kp) *reinterpret_cast<uint2*>(xo + k0) = pack4(xv[0], xv[1], xv[2], xv[3]);
      }
    }
  }
  // dgamma, dbeta, dw: the per-lane sums through shared memory, added in warp order
  float* pv = part_v + ((long)b * gridDim.x + blockIdx.x) * 3 * H;
  for (int qn = 0; qn < 3; qn++) {
    const float* src = qn == 0 ? ag : qn == 1 ? ab : aw;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < CH; q++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[warp * H + q * 128 + lane * 4 + e] = src[q * 4 + e];
    __syncthreads();
    for (int ch = threadIdx.x; ch < H; ch += blockDim.x) {
      float t = 0.f;
      for (int u = 0; u < nw; u++) t += red[u * H + ch];
      pv[qn * H + ch] = t;
    }
  }
}

// dgamma, dbeta [B][H] over b's blocks; dw [H] over all blocks (block order)
__global__ void k_pair_reduce(const float* __restrict__ part_v, int nb, int B, int H, float* __restrict__ dg, float* __restrict__ db,
                              float* __restrict__ dw) {
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < (long)B * H) {
    const int b = (int)(idx / H), c = (int)(idx - (long)b * H);
    float sg = 0.f, sb = 0.f;
    for (int blk = 0; blk < nb; blk++) {
      const float* pv = part_v + ((long)b * nb + blk) * 3 * H;
      sg += pv[c]; sb += pv[H + c];
    }
    dg[idx] = sg; db[idx] = sb;
  } else if (idx < (long)B * H + H) {
    const int c = (int)(idx - (long)B * H);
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

static int blocks_per_example(int64_t B) {
  int dev; cudaGetDevice(&dev); int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return (int)std::max<int64_t>(1, 2 * sms / B);
}

std::vector<at::Tensor> pair_fwd(std::vector<at::Tensor> srcs, std::vector<int64_t> kinds, std::vector<int64_t> cols, std::vector<int64_t> dims,
                                 std::vector<double> limits, at::Tensor W, at::Tensor lnw, at::Tensor gamma, at::Tensor beta, at::Tensor mask,
                                 double eps1, double eps2) {
  const int64_t B = mask.size(0), N = mask.size(1), H = W.size(0), K = W.size(1);
  TORCH_CHECK(W.scalar_type() == at::kFloat && W.is_contiguous() && lnw.scalar_type() == at::kFloat && lnw.numel() == H);
  TORCH_CHECK(gamma.scalar_type() == at::kBFloat16 && beta.scalar_type() == at::kBFloat16 && gamma.is_contiguous() && beta.is_contiguous());
  TORCH_CHECK(gamma.numel() == B * H && beta.numel() == B * H && mask.scalar_type() == at::kBool && mask.is_contiguous());
  Feats F = make_feats(srcs, kinds, cols, dims, limits, B, N);
  auto out = at::empty({B, N, N, H}, W.options().dtype(at::kBFloat16));
  TORCH_CHECK((K * H) % 8 == 0);
  auto wt = at::empty({K, H}, W.options().dtype(at::kBFloat16));
  const size_t smem = (size_t)K * H * 2;
  const size_t max_smem = (size_t)at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin;
  TORCH_CHECK(smem <= max_smem, "pair embedding forward: ", K, " feature channels need ", smem, " bytes of shared memory (max ", max_smem, ")");
  auto s = at::cuda::getCurrentCUDAStream();
  k_wt<<<dim3((unsigned)((K + 31) / 32), (unsigned)((H + 31) / 32)), dim3(32, 8), 0, s>>>(W.data_ptr<float>(), (int)H, (int)K,
                                                                                       reinterpret_cast<bf16*>(wt.data_ptr()));
  const dim3 grid(blocks_per_example(B), (unsigned)B);
  DISPATCH_CH(H, {
    cudaFuncSetAttribute(k_pair_fwd<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    k_pair_fwd<CH><<<grid, 256, smem, s>>>(F, reinterpret_cast<const bf16*>(wt.data_ptr()), (int)K, lnw.data_ptr<float>(),
        reinterpret_cast<const bf16*>(gamma.data_ptr()), reinterpret_cast<const bf16*>(beta.data_ptr()),
        reinterpret_cast<const uint8_t*>(mask.data_ptr()), reinterpret_cast<bf16*>(out.data_ptr()), (float)eps1, (float)eps2);
  })
  return {out, wt};
}

// -> {dy [B, N, N, H] bf16, x [B N N, Kp] bf16, dw [H], dgamma [B, H], dbeta [B, H]}; the caller makes dW = dy^T x
std::vector<at::Tensor> pair_bwd(std::vector<at::Tensor> srcs, std::vector<int64_t> kinds, std::vector<int64_t> cols, std::vector<int64_t> dims,
                                 std::vector<double> limits, at::Tensor wt, at::Tensor lnw, at::Tensor gamma, at::Tensor mask, at::Tensor dz,
                                 double eps1, double eps2) {
  const int64_t B = mask.size(0), N = mask.size(1), K = wt.size(0), H = wt.size(1), Kp = (K + 7) / 8 * 8;
  TORCH_CHECK(dz.scalar_type() == at::kBFloat16 && dz.is_contiguous() && dz.numel() == B * N * N * H);
  TORCH_CHECK(wt.is_contiguous() && (K * H) % 8 == 0 && Kp <= 128, "pair embedding backward: at most 128 feature channels");
  Feats F = make_feats(srcs, kinds, cols, dims, limits, B, N);
  const int nb = blocks_per_example(B);
  auto opt = lnw.options();
  auto dy = at::empty({B, N, N, H}, dz.options());
  auto x = at::empty({B * N * N, Kp}, dz.options());
  auto part_v = at::empty({(int64_t)nb * B, 3, H}, opt);
  auto dg = at::empty({B, H}, opt), db = at::empty({B, H}, opt), dw = at::empty({H}, opt);
  auto s = at::cuda::getCurrentCUDAStream();
  DISPATCH_CH(H, {
    const size_t smem = ((size_t)K * H * 2 + 15) / 16 * 16 + (size_t)8 * H * 4;
    const size_t max_smem = (size_t)at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin;
    TORCH_CHECK(smem <= max_smem, "pair embedding backward: ", K, " feature channels need ", smem, " bytes of shared memory (max ", max_smem, ")");
    cudaFuncSetAttribute(k_pair_bwd<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    k_pair_bwd<CH><<<dim3(nb, B), 256, smem, s>>>(F, reinterpret_cast<const bf16*>(wt.data_ptr()), (int)K, (int)Kp, lnw.data_ptr<float>(),
        reinterpret_cast<const bf16*>(gamma.data_ptr()), reinterpret_cast<const uint8_t*>(mask.data_ptr()),
        reinterpret_cast<const bf16*>(dz.data_ptr()), reinterpret_cast<bf16*>(dy.data_ptr()), reinterpret_cast<bf16*>(x.data_ptr()),
        part_v.data_ptr<float>(), (float)eps1, (float)eps2);
  })
  const long total = B * H + H;
  k_pair_reduce<<<(int)((total + 255) / 256), 256, 0, s>>>(part_v.data_ptr<float>(), nb, (int)B, (int)H, dg.data_ptr<float>(),
                                                         db.data_ptr<float>(), dw.data_ptr<float>());
  return {dy, x, dw, dg, db};
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The per-example conditioning of the AdaLN ([B, ...] rows, one block per example), upstream ::
//   f  = bf16(cat(time embeddings of t[b])) * any(mask[b])            (the compact cond FeatureFactory's features)
//   p  = bf16(f W1^T)                                                  (its bias-free Linear)
//   x1 = bf16(p r1 w1) * any(mask[b])                                  (its ln_out RMSNorm, then the padding mask)
//   x2 = bf16(x1 r2 w2)                                                (the AdaLN's norm_cond)
//   gamma = bf16(sigmoid(bf16(x2 Wg^T + bf16(bg)))),  beta = bf16(x2 Wb^T)
// with the weights rounded to bf16 as autocast feeds them to the GEMMs and fp32 sums. Backward (fp32, from the fp32 dgamma, dbeta of
// pair_bwd): dpre = dgamma g (1 - g); dx2 = dpre Wg + dbeta Wb; through the two RMSNorms (and the mask) to dp; then every weight
// gradient is a sum over the B examples, made by one kernel that owns each output element (no atomics: schedule-independent) and
// writes or adds it straight into the parameter's .grad.
#define MAXT 4
struct CondT {
  const float* t[MAXT];  // [B] fp32
  int col[MAXT], width[MAXT];
  float g[MAXT];  // -log(max_positions) / (half - 1)
  int n;
  float f;  // max_positions
};

DEVI float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// block sum of v over 256 threads (sh: >= 8 floats); every thread gets the result
DEVI float block_sum256(float v, float* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < 8; i++) s += sh[i];
  return s;
}

// save: per example [f (F) | p (C) | x1 masked (C) | x2 (C)] fp32; rs: per example [r1, r2, any]
__global__ void __launch_bounds__(256) k_cond_fwd(CondT T, int F, const uint8_t* __restrict__ mask, int N, const float* __restrict__ W1,
    int C, const float* __restrict__ w1, const float* __restrict__ w2, const float* __restrict__ Wg, const float* __restrict__ bg,
    const float* __restrict__ Wb, int H, float eps1, float eps2, bf16* __restrict__ gamma, bf16* __restrict__ beta,
    float* __restrict__ save, float* __restrict__ rs) {
  extern __shared__ float sm[];
  float* f = sm;            // [F]
  float* x2 = sm + F;       // [C]
  __shared__ float red[8];
  __shared__ int anyf;
  const int b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* sv = save + (long)b * (F + 3 * C);
  if (tid == 0) anyf = 0;
  __syncthreads();
  int a = 0;
  for (int i = tid; i < N; i += 256) a |= mask[(long)b * N + i] != 0;
  if (a) anyf = 1;
  __syncthreads();
  const float any = anyf ? 1.f : 0.f;
  for (int k = tid; k < F; k += 256) {
    float v = 0.f;
    for (int s = 0; s < T.n; s++) {
      const int j = k - T.col[s];
      if (j < 0 || j >= T.width[s]) continue;
      const int half = T.width[s] / 2;
      if (j < 2 * half) {
        const float tt = T.t[s][b] * T.f;
        const int q = j < half ? j : j - half;
        const float ang = tt * expf((float)q * T.g[s]);
        v = j < half ? sinf(ang) : cosf(ang);
      }
    }
    v = bfr(v) * any;
    f[k] = v;
    sv[k] = v;
  }
  __syncthreads();
  // p = f W1^T: a warp per output, lanes along the (contiguous) row of W1
  for (int c = warp; c < C; c += 8) {
    float acc = 0.f;
    for (int k = lane; k < F; k += 32) acc += bfr(W1[(long)c * F + k]) * f[k];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) sv[F + c] = bfr(acc);
  }
  __syncthreads();
  float ss = 0.f;
  for (int c = tid; c < C; c += 256) { const float p = sv[F + c]; ss += p * p; }
  const float r1 = rsqrtf(block_sum256(ss, red) / (float)C + eps1);
  ss = 0.f;
  for (int c = tid; c < C; c += 256) {
    const float x = bfr(sv[F + c] * r1 * w1[c]) * any;
    sv[F + C + c] = x;
    ss += x * x;
  }
  const float r2 = rsqrtf(block_sum256(ss, red) / (float)C + eps2);
  for (int c = tid; c < C; c += 256) {
    const float x = bfr(sv[F + C + c] * r2 * w2[c]);
    sv[F + 2 * C + c] = x;
    x2[c] = x;
  }
  if (tid == 0) { rs[b * 3] = r1; rs[b * 3 + 1] = r2; rs[b * 3 + 2] = any; }
  __syncthreads();
  for (int h = warp; h < H; h += 8) {
    float ag = 0.f, ab = 0.f;
    for (int c = lane; c < C; c += 32) {
      ag += bfr(Wg[(long)h * C + c]) * x2[c];
      ab += bfr(Wb[(long)h * C + c]) * x2[c];
    }
    for (int o = 16; o > 0; o >>= 1) {
      ag += __shfl_xor_sync(0xffffffffu, ag, o);
      ab += __shfl_xor_sync(0xffffffffu, ab, o);
    }
    if (lane == 0) {
      const float pre = bfr(ag + bfr(bg[h]));
      gamma[(long)b * H + h] = __float2bfloat16_rn(1.f / (1.f + expf(-pre)));
      beta[(long)b * H + h] = __float2bfloat16_rn(ab);
    }
  }
}

// per example: dpre [B, H]; dp, cw1 = dx1 n1^, cw2 = dx2 n2^ [B, 3, C]
__global__ void __launch_bounds__(256) k_cond_bwd(const float* __restrict__ dg, const float* __restrict__ db, const bf16* __restrict__ gamma,
    const float* __restrict__ save, const float* __restrict__ rs, int F, int C, int H, const float* __restrict__ w1,
    const float* __restrict__ w2, const float* __restrict__ Wg, const float* __restrict__ Wb, float* __restrict__ dpre,
    float* __restrict__ dc) {
  extern __shared__ float sm[];
  float* sp = sm;          // [H] dpre
  float* sb = sm + H;      // [H] dbeta
  float* dx = sm + 2 * H;  // [C]
  __shared__ float red[8];
  const int b = blockIdx.x, tid = threadIdx.x;
  for (int h = tid; h < H; h += 256) {
    const float g = __bfloat162float(gamma[(long)b * H + h]);
    const float d = dg[(long)b * H + h] * g * (1.f - g);
    sp[h] = d;
    dpre[(long)b * H + h] = d;
    sb[h] = db[(long)b * H + h];
  }
  __syncthreads();
  const float* sv = save + (long)b * (F + 3 * C);
  const float r1 = rs[b * 3], r2 = rs[b * 3 + 1], any = rs[b * 3 + 2];
  float dot = 0.f;
  for (int c = tid; c < C; c += 256) {
    float acc = 0.f;
    for (int h = 0; h < H; h++) acc += sp[h] * bfr(Wg[(long)h * C + c]) + sb[h] * bfr(Wb[(long)h * C + c]);
    dx[c] = acc;
    const float n2 = sv[F + C + c] * r2;
    dot += acc * w2[c] * n2;
  }
  const float m2 = block_sum256(dot, red) / (float)C;
  float* o = dc + (long)b * 3 * C;
  dot = 0.f;
  for (int c = tid; c < C; c += 256) {
    const float n2 = sv[F + C + c] * r2;
    o[2 * C + c] = dx[c] * n2;
    const float d1 = r2 * (dx[c] * w2[c] - n2 * m2) * any;
    dx[c] = d1;
    dot += d1 * w1[c] * sv[F + c] * r1;
  }
  const float m1 = block_sum256(dot, red) / (float)C;
  for (int c = tid; c < C; c += 256) {
    const float n1 = sv[F + c] * r1;
    o[C + c] = dx[c] * n1;
    o[c] = r1 * (dx[c] * w1[c] - n1 * m1);
  }
}

struct CondG {
  float* out[7];  // dW1 [C, F], dw1 [C], dw2 [C], dWg [H, C], dbg [H], dWb [H, C]; out[6] unused
  int add;        // bit i: add into out[i]
};

// every weight-gradient element: a sum over the examples in order
__global__ void k_cond_wgrad(CondG G, const float* __restrict__ save, const float* __restrict__ dpre, const float* __restrict__ db,
                             const float* __restrict__ dc, int B, int F, int C, int H) {
  const long n0 = (long)C * F, n1 = n0 + C, n2 = n1 + C, n3 = n2 + (long)H * C, n4 = n3 + H, n5 = n4 + (long)H * C;
  const long S = F + 3 * C;
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n5; i += (long)gridDim.x * blockDim.x) {
    float acc = 0.f;
    int which;
    long e;
    if (i < n0) {
      which = 0; e = i;
      const long c = e / F, k = e % F;
      for (int b = 0; b < B; b++) acc += dc[(long)b * 3 * C + c] * save[b * S + k];
    } else if (i < n1) {
      which = 1; e = i - n0;
      for (int b = 0; b < B; b++) acc += dc[(long)b * 3 * C + C + e];
    } else if (i < n2) {
      which = 2; e = i - n1;
      for (int b = 0; b < B; b++) acc += dc[(long)b * 3 * C + 2 * C + e];
    } else if (i < n3) {
      which = 3; e = i - n2;
      const long h = e / C, c = e % C;
      for (int b = 0; b < B; b++) acc += dpre[(long)b * H + h] * save[b * S + F + 2 * C + c];
    } else if (i < n4) {
      which = 4; e = i - n3;
      for (int b = 0; b < B; b++) acc += dpre[(long)b * H + e];
    } else {
      which = 5; e = i - n4;
      const long h = e / C, c = e % C;
      for (int b = 0; b < B; b++) acc += db[(long)b * H + h] * save[b * S + F + 2 * C + c];
    }
    float* o = G.out[which];
    o[e] = ((G.add >> which) & 1) ? o[e] + acc : acc;
  }
}

// -> {gamma [B, H] bf16, beta [B, H] bf16, save [B, F + 3C] fp32, rs [B, 3] fp32}
std::vector<at::Tensor> cond_fwd(std::vector<at::Tensor> ts, std::vector<int64_t> cols, std::vector<int64_t> widths, std::vector<double> gs,
                                 double maxpos, int64_t F, at::Tensor mask, at::Tensor W1, at::Tensor w1, at::Tensor w2, at::Tensor Wg,
                                 at::Tensor bg, at::Tensor Wb, double eps1, double eps2) {
  const int64_t B = mask.size(0), N = mask.size(1), C = W1.size(0), H = Wg.size(0);
  TORCH_CHECK((int)ts.size() <= MAXT && ts.size() == cols.size() && ts.size() == widths.size() && ts.size() == gs.size());
  TORCH_CHECK(W1.size(1) == F && Wg.size(1) == C && Wb.size(0) == H && Wb.size(1) == C && w1.numel() == C && w2.numel() == C && bg.numel() == H);
  for (auto* t : {&W1, &w1, &w2, &Wg, &bg, &Wb}) TORCH_CHECK(t->scalar_type() == at::kFloat && t->is_contiguous() && t->is_cuda());
  TORCH_CHECK(mask.scalar_type() == at::kBool && mask.is_contiguous());
  CondT T{};
  T.n = (int)ts.size(); T.f = (float)maxpos;
  for (int s = 0; s < T.n; s++) {
    TORCH_CHECK(ts[s].scalar_type() == at::kFloat && ts[s].is_contiguous() && ts[s].numel() == B);
    T.t[s] = ts[s].data_ptr<float>(); T.col[s] = (int)cols[s]; T.width[s] = (int)widths[s]; T.g[s] = (float)gs[s];
  }
  auto bo = W1.options().dtype(at::kBFloat16);
  auto gamma = at::empty({B, H}, bo), beta = at::empty({B, H}, bo);
  auto save = at::empty({B, F + 3 * C}, W1.options()), rs = at::empty({B, 3}, W1.options());
  const size_t smem = (size_t)(F + C) * 4;
  TORCH_CHECK(smem <= 200 * 1024);
  auto s = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(k_cond_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  k_cond_fwd<<<(unsigned)B, 256, smem, s>>>(T, (int)F, reinterpret_cast<const uint8_t*>(mask.data_ptr()), (int)N, W1.data_ptr<float>(),
      (int)C, w1.data_ptr<float>(), w2.data_ptr<float>(), Wg.data_ptr<float>(), bg.data_ptr<float>(), Wb.data_ptr<float>(), (int)H,
      (float)eps1, (float)eps2, reinterpret_cast<bf16*>(gamma.data_ptr()), reinterpret_cast<bf16*>(beta.data_ptr()),
      save.data_ptr<float>(), rs.data_ptr<float>());
  return {gamma, beta, save, rs};
}

// outs: the six gradient tensors (fp32, contiguous: dW1, dw1, dw2, dWg, dbg, dWb); add: bit i adds into outs[i]
void cond_bwd(at::Tensor dg, at::Tensor db, at::Tensor gamma, at::Tensor save, at::Tensor rs, at::Tensor w1, at::Tensor w2, at::Tensor Wg,
              at::Tensor Wb, std::vector<at::Tensor> outs, int64_t add) {
  const int64_t B = gamma.size(0), H = gamma.size(1), C = w1.numel(), F = save.size(1) - 3 * C;
  TORCH_CHECK(dg.scalar_type() == at::kFloat && db.scalar_type() == at::kFloat && dg.is_contiguous() && db.is_contiguous());
  TORCH_CHECK(dg.numel() == B * H && db.numel() == B * H && outs.size() == 6);
  const int64_t sizes[6] = {C * F, C, C, H * C, H, H * C};
  CondG G{};
  for (int i = 0; i < 6; i++) {
    TORCH_CHECK(outs[i].scalar_type() == at::kFloat && outs[i].is_contiguous() && outs[i].numel() == sizes[i], "cond gradient ", i);
    G.out[i] = outs[i].data_ptr<float>();
  }
  G.add = (int)add;
  auto dpre = at::empty({B, H}, dg.options()), dc = at::empty({B, 3, C}, dg.options());
  auto s = at::cuda::getCurrentCUDAStream();
  const size_t smem = (size_t)(2 * H + C) * 4;
  cudaFuncSetAttribute(k_cond_bwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  k_cond_bwd<<<(unsigned)B, 256, smem, s>>>(dg.data_ptr<float>(), db.data_ptr<float>(), reinterpret_cast<const bf16*>(gamma.data_ptr()),
      save.data_ptr<float>(), rs.data_ptr<float>(), (int)F, (int)C, (int)H, w1.data_ptr<float>(), w2.data_ptr<float>(),
      Wg.data_ptr<float>(), Wb.data_ptr<float>(), dpre.data_ptr<float>(), dc.data_ptr<float>());
  const long total = C * F + 2 * C + 2 * H * C + H;
  k_cond_wgrad<<<(int)std::min<long>((total + 255) / 256, 2048), 256, 0, s>>>(G, save.data_ptr<float>(), dpre.data_ptr<float>(),
      db.data_ptr<float>(), dc.data_ptr<float>(), (int)B, (int)F, (int)C, (int)H);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pair_fwd", &pair_fwd);
  m.def("pair_bwd", &pair_bwd);
  m.def("cond_fwd", &cond_fwd);
  m.def("cond_bwd", &cond_bwd);
}
