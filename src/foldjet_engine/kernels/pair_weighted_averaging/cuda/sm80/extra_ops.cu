// extra_ops.cu -- the A100 (sm_80) MSA pair-weighted averaging at 8 heads x 8 channels outside pwa_sm80's fused builds: OpenDDE-v2
// (d_msa 128, d_pair 512) and Mol-1 (d_msa 192, d_pair 448), inference only (integrations/pwa_extra_sm80.py). Every GEMM of the path is
// cuBLAS (the projections, the key contraction o = w v, the out projection with the residual); these kernels sit between them:
//
//   to_hm        v natural [S L, ld] (columns 0..63) -> head-major [8, L, S 8]   (the contraction's B operand: per head a [L, S 8] matrix)
//   gate_fwd     u = bf16(sigmoid(g)) * o, o head-major -> u natural [S L, 64]     (the out projection's A operand)
//   pair_logits  logits[r, h] = bf16( bf16(LN(z[r, :])) . Wb[h, :] ) at d_pair DZ (a template: 448 / 512), one warp per pair row
//
// to_hm / gate_fwd: one CTA per (token j, 64 MSA rows): the natural side is 64 rows x 128 bytes, the head-major side 8 runs of 64 x 16 bytes
// (1 KiB contiguous each), exchanged through shared memory so that both sides are full 128-byte transactions. The gate follows the
// reference's rounding (modules/functional.sigmoid_gate on bf16: the sigmoid rounded to bf16, then the product), as wide_ops.cu.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include "../../../_sm_count.cuh"

namespace {
using bf16 = __nv_bfloat16;
constexpr int H = 8, C = 8, HC = H * C, TS = 64;

__device__ __forceinline__ void unpack8(const uint4 v, float (&f)[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float2 t = __bfloat1622float2(p[i]); f[2 * i] = t.x; f[2 * i + 1] = t.y; }
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint4 v;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return v;
}
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }

// head-major run of (h, j): [S] chunks of 16 bytes (the 8 channels of one MSA row) at ((h L + j) S + s) * 8
__global__ void __launch_bounds__(256) to_hm_k(const bf16* __restrict__ src, long ld, bf16* __restrict__ dst, int S, int L, int nst) {
  __shared__ uint4 t[H][TS + 1];
  const int j = blockIdx.x / nst, s0 = (blockIdx.x - j * nst) * TS;
  for (int v = threadIdx.x; v < TS * H; v += 256) {   // natural: row r, chunk (head) h -- 8 lanes read one 128-byte row
    const int r = v >> 3, h = v & 7;
    if (s0 + r < S) t[h][r] = *reinterpret_cast<const uint4*>(src + ((long)(s0 + r) * L + j) * ld + h * C);
  }
  __syncthreads();
  for (int v = threadIdx.x; v < TS * H; v += 256) {   // head-major: head h, row r -- 64 lanes write one 1 KiB run
    const int h = v / TS, r = v - h * TS;
    if (s0 + r < S) reinterpret_cast<uint4*>(dst)[((long)h * L + j) * S + s0 + r] = t[h][r];
  }
}

__global__ void __launch_bounds__(256) gate_fwd_k(const bf16* __restrict__ o, const bf16* __restrict__ vg, long ld, int gcol, bf16* __restrict__ u, int S,
                                                  int L, int nst) {
  __shared__ uint4 t[H][TS + 1];
  const int j = blockIdx.x / nst, s0 = (blockIdx.x - j * nst) * TS;
  for (int v = threadIdx.x; v < TS * H; v += 256) {
    const int h = v / TS, r = v - h * TS;
    if (s0 + r < S) t[h][r] = reinterpret_cast<const uint4*>(o)[((long)h * L + j) * S + s0 + r];
  }
  __syncthreads();
  for (int v = threadIdx.x; v < TS * H; v += 256) {
    const int r = v >> 3, h = v & 7;
    if (s0 + r >= S) continue;
    const long row = (long)(s0 + r) * L + j;
    float g[8], ov[8], res[8];
    unpack8(*reinterpret_cast<const uint4*>(vg + row * ld + gcol + h * C), g);
    unpack8(t[h][r], ov);
#pragma unroll
    for (int e = 0; e < 8; ++e) res[e] = bfr(sigm(g[e])) * ov[e];
    *reinterpret_cast<uint4*>(u + row * HC + h * C) = pack8(res);
  }
}

// from_hm: dv head-major [8, L, S 8] -> natural columns 0..63 of dst [S L, ld] (the [dv | dg] buffer of the training backward)
__global__ void __launch_bounds__(256) from_hm_k(const bf16* __restrict__ src, bf16* __restrict__ dst, long ld, int S, int L, int nst) {
  __shared__ uint4 t[H][TS + 1];
  const int j = blockIdx.x / nst, s0 = (blockIdx.x - j * nst) * TS;
  for (int v = threadIdx.x; v < TS * H; v += 256) {
    const int h = v / TS, r = v - h * TS;
    if (s0 + r < S) t[h][r] = reinterpret_cast<const uint4*>(src)[((long)h * L + j) * S + s0 + r];
  }
  __syncthreads();
  for (int v = threadIdx.x; v < TS * H; v += 256) {
    const int r = v >> 3, h = v & 7;
    if (s0 + r < S) *reinterpret_cast<uint4*>(dst + ((long)(s0 + r) * L + j) * ld + h * C) = t[h][r];
  }
}

// gate_bwd (training): du natural [S L, 64], g natural (vg columns gcol..), o head-major -> do = du bf16(sigmoid(g)) head-major,
// dg = du o sigmoid(g) (1 - sigmoid(g)) natural (dvg columns gcol..); the arithmetic of wide_ops.cu gate_bwd_k
__global__ void __launch_bounds__(256) gate_bwd_k(const bf16* __restrict__ du, const bf16* __restrict__ vg, long ld, int gcol, const bf16* __restrict__ o,
                                                  bf16* __restrict__ dout, bf16* __restrict__ dvg, long ldd, int S, int L, int nst) {
  __shared__ uint4 to[H][TS + 1], td[H][TS + 1];
  const int j = blockIdx.x / nst, s0 = (blockIdx.x - j * nst) * TS;
  for (int v = threadIdx.x; v < TS * H; v += 256) {
    const int h = v / TS, r = v - h * TS;
    if (s0 + r < S) to[h][r] = reinterpret_cast<const uint4*>(o)[((long)h * L + j) * S + s0 + r];
  }
  __syncthreads();
  for (int v = threadIdx.x; v < TS * H; v += 256) {
    const int r = v >> 3, h = v & 7;
    if (s0 + r >= S) continue;
    const long row = (long)(s0 + r) * L + j;
    float d[8], g[8], ov[8], a[8], b[8];
    unpack8(*reinterpret_cast<const uint4*>(du + row * HC + h * C), d);
    unpack8(*reinterpret_cast<const uint4*>(vg + row * ld + gcol + h * C), g);
    unpack8(to[h][r], ov);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float sg = sigm(g[e]);
      a[e] = d[e] * bfr(sg);
      b[e] = d[e] * ov[e] * sg * (1.f - sg);
    }
    td[h][r] = pack8(a);
    *reinterpret_cast<uint4*>(dvg + row * ldd + gcol + h * C) = pack8(b);
  }
  __syncthreads();
  for (int v = threadIdx.x; v < TS * H; v += 256) {
    const int h = v / TS, r = v - h * TS;
    if (s0 + r < S) reinterpret_cast<uint4*>(dout)[((long)h * L + j) * S + s0 + r] = td[h][r];
  }
}

// The pair side in one pass (inference): one warp per pair row of DZ channels, the lane's chunks c = 32 a + lane (8 channels each,
// c < DZ / 8), two-pass statistics, the normalised values rounded to bf16 as the module's LayerNorm output, the 8 dot products in fp32.
template <int DZ>
struct PL {
  static constexpr int NCH = DZ / 8, PER = (NCH + 31) / 32;
  static_assert(DZ % 8 == 0, "d_pair a multiple of 8");
};

template <int DZ>
__device__ __forceinline__ void pl_row(const uint4 (&raw)[PL<DZ>::PER], const __nv_bfloat162 (&wr)[PL<DZ>::PER][4][H], const float (*sg)[32],
                                       const float (*sb)[32], int lane, float eps, bf16* __restrict__ out_row) {
  constexpr int PER = PL<DZ>::PER, NCH = PL<DZ>::NCH;
  float v[PER][8];
#pragma unroll
  for (int a = 0; a < PER; ++a) unpack8(raw[a], v[a]);
  float s = 0.f;
#pragma unroll
  for (int a = 0; a < PER; ++a)
    if (a * 32 + lane < NCH) {
#pragma unroll
      for (int e = 0; e < 8; ++e) s += v[a][e];
    }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / DZ;
  float q = 0.f;
#pragma unroll
  for (int a = 0; a < PER; ++a)
    if (a * 32 + lane < NCH) {
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float d = v[a][e] - mean; q = fmaf(d, d, q); }
    }
#pragma unroll
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  const float rstd = rsqrtf(q / DZ + eps);
  float acc[H];
#pragma unroll
  for (int h = 0; h < H; ++h) acc[h] = 0.f;
#pragma unroll
  for (int a = 0; a < PER; ++a) {
    if (a * 32 + lane >= NCH) continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e0 = a * 8 + 2 * i;
      const float y0 = bfr(fmaf((v[a][2 * i] - mean) * rstd, sg[e0][lane], sb[e0][lane]));
      const float y1 = bfr(fmaf((v[a][2 * i + 1] - mean) * rstd, sg[e0 + 1][lane], sb[e0 + 1][lane]));
#pragma unroll
      for (int h = 0; h < H; ++h) {
        const float2 wv = __bfloat1622float2(wr[a][i][h]);
        acc[h] = fmaf(y1, wv.y, fmaf(y0, wv.x, acc[h]));
      }
    }
  }
  // the 8 warp sums by halving exchanges: lane l ends with head 4 b4 + 2 b3 + b2 of its lane bits (wide_ops.cu)
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const bool up = lane & 16;
    const float send = up ? acc[h] : acc[h + 4], keep = up ? acc[h + 4] : acc[h];
    acc[h] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const bool up = lane & 8;
    const float send = up ? acc[h] : acc[h + 2], keep = up ? acc[h + 2] : acc[h];
    acc[h] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  {
    const bool up = lane & 4;
    const float send = up ? acc[0] : acc[1], keep = up ? acc[1] : acc[0];
    acc[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  }
  acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 2);
  acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 1);
  if ((lane & 3) == 0) out_row[((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1)] = __float2bfloat16_rn(acc[0]);
}

template <int DZ, int PF, int MINB>
__global__ void __launch_bounds__(256, MINB) pair_logits_k(const bf16* __restrict__ z, const float* __restrict__ lnw, const float* __restrict__ lnb,
                                                        const bf16* __restrict__ wb, bf16* __restrict__ out, long R, float eps) {
  constexpr int PER = PL<DZ>::PER, NCH = PL<DZ>::NCH;
  __shared__ float sg[PER * 8][32], sb[PER * 8][32];
  for (int k = threadIdx.x; k < PER * 256; k += 256) {   // channel k = 8 c + e, c = 32 a + l
    const int c = k >> 3, e = k & 7, a = c >> 5, l = c & 31;
    sg[a * 8 + e][l] = k < DZ ? lnw[k] : 0.f;
    sb[a * 8 + e][l] = k < DZ ? lnb[k] : 0.f;
  }
  const int lane = threadIdx.x & 31;
  __nv_bfloat162 wr[PER][4][H];
#pragma unroll
  for (int a = 0; a < PER; ++a)
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const int c = a * 32 + lane;
      const uint4 q = c < NCH ? *reinterpret_cast<const uint4*>(wb + h * DZ + c * 8) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
      for (int i = 0; i < 4; ++i) wr[a][i][h] = p[i];
    }
  __syncthreads();
  const long W = (long)gridDim.x * 8, r0 = ((long)blockIdx.x * 256 + threadIdx.x) >> 5;
  uint4 buf[PF][PER];
  auto load = [&](uint4 (&b)[PER], long rr) {
#pragma unroll
    for (int a = 0; a < PER; ++a) {
      const int c = a * 32 + lane;
      b[a] = c < NCH ? *reinterpret_cast<const uint4*>(z + rr * DZ + c * 8) : make_uint4(0, 0, 0, 0);
    }
  };
#pragma unroll
  for (int p = 0; p < PF; ++p)
    if (r0 + p * W < R) load(buf[p], r0 + p * W);
  for (long r = r0; r < R; r += PF * W) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      const long rr = r + p * W;
      if (rr < R) {
        uint4 cur[PER];
#pragma unroll
        for (int a = 0; a < PER; ++a) cur[a] = buf[p][a];
        if (rr + PF * W < R) load(buf[p], rr + PF * W);
        pl_row<DZ>(cur, wr, sg, sb, lane, eps, out + rr * H);
      }
    }
  }
}

int grid(long n) {
  const long sms = mw::sm_count();
  return (int)std::max<long>(1, std::min<long>((n + 255) / 256, sms * 16));
}
const bf16* cp(const torch::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr<at::BFloat16>()); }
bf16* mp(const torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr<at::BFloat16>()); }
void check_nat(const torch::Tensor& t, long rows, int cols, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.size(0) == rows && t.size(1) >= cols && t.stride(1) == 1 &&
              t.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, ": bf16 [S L, >= cols] rows, 16-byte aligned");
}
void check_hm(const torch::Tensor& t, int S, int L, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kBFloat16 && t.is_contiguous() && t.numel() == (long)H * L * S * C, name, ": bf16 [8, L, S 8]");
}
cudaStream_t st() { return at::cuda::getCurrentCUDAStream(); }
}  // namespace

// src [S L, ld] (v at columns 0..63) -> dst [8, L, S 8]
void to_hm(torch::Tensor src, torch::Tensor dst, int64_t S, int64_t L) {
  check_nat(src, S * L, HC, "to_hm src");
  check_hm(dst, (int)S, (int)L, "to_hm dst");
  const int nst = (int)((S + TS - 1) / TS);
  to_hm_k<<<(unsigned)(L * nst), 256, 0, st()>>>(cp(src), src.stride(0), mp(dst), (int)S, (int)L, nst);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// o [8, L, S 8] (head-major), vg [S L, ld] (g at columns gcol..gcol+63) -> u [S L, 64]
void gate_fwd(torch::Tensor o, torch::Tensor vg, int64_t gcol, torch::Tensor u, int64_t S, int64_t L) {
  check_hm(o, (int)S, (int)L, "gate_fwd o");
  check_nat(vg, S * L, (int)gcol + HC, "gate_fwd vg");
  TORCH_CHECK(gcol % 8 == 0 && u.is_contiguous(), "gate_fwd: gcol % 8, u contiguous");
  check_nat(u, S * L, HC, "gate_fwd u");
  const int nst = (int)((S + TS - 1) / TS);
  gate_fwd_k<<<(unsigned)(L * nst), 256, 0, st()>>>(cp(o), cp(vg), vg.stride(0), (int)gcol, mp(u), (int)S, (int)L, nst);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// src [8, L, S 8] -> dst [S L, ld] columns 0..63
void from_hm(torch::Tensor src, torch::Tensor dst, int64_t S, int64_t L) {
  check_hm(src, (int)S, (int)L, "from_hm src");
  check_nat(dst, S * L, HC, "from_hm dst");
  const int nst = (int)((S + TS - 1) / TS);
  from_hm_k<<<(unsigned)(L * nst), 256, 0, st()>>>(cp(src), mp(dst), dst.stride(0), (int)S, (int)L, nst);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// du [S L, 64], vg (g at gcol), o [8, L, S 8] -> dout [8, L, S 8]; dg into dvg [S L, ldd] columns gcol..
void gate_bwd(torch::Tensor du, torch::Tensor vg, int64_t gcol, torch::Tensor o, torch::Tensor dout, torch::Tensor dvg, int64_t S, int64_t L) {
  TORCH_CHECK(du.is_contiguous(), "gate_bwd: du contiguous");
  check_nat(du, S * L, HC, "gate_bwd du");
  check_nat(vg, S * L, (int)gcol + HC, "gate_bwd vg");
  check_nat(dvg, S * L, (int)gcol + HC, "gate_bwd dvg");
  check_hm(o, (int)S, (int)L, "gate_bwd o");
  check_hm(dout, (int)S, (int)L, "gate_bwd dout");
  TORCH_CHECK(gcol % 8 == 0, "gate_bwd: gcol % 8");
  const int nst = (int)((S + TS - 1) / TS);
  gate_bwd_k<<<(unsigned)(L * nst), 256, 0, st()>>>(cp(du), cp(vg), vg.stride(0), (int)gcol, cp(o), mp(dout), mp(dvg), dvg.stride(0), (int)S, (int)L, nst);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int DZ>
torch::Tensor pair_logits_t(torch::Tensor z, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wb, double eps, int64_t variant) {
  const long R = z.size(0);
  auto out = torch::empty({R, H}, z.options());
  const int g = grid(R * 32);
  // variant (rows in flight per warp, CTAs per SM): 0 = (2, 2), 1 = (1, 3), 2 = (3, 2), 3 = (2, 1)
  const auto a = std::make_tuple(cp(z), lnw.data_ptr<float>(), lnb.data_ptr<float>(), cp(wb), mp(out), R, (float)eps);
  if (variant == 1) std::apply([&](auto... x) { pair_logits_k<DZ, 1, 3><<<g, 256, 0, st()>>>(x...); }, a);
  else if (variant == 2) std::apply([&](auto... x) { pair_logits_k<DZ, 3, 2><<<g, 256, 0, st()>>>(x...); }, a);
  else if (variant == 3) std::apply([&](auto... x) { pair_logits_k<DZ, 2, 1><<<g, 256, 0, st()>>>(x...); }, a);
  else std::apply([&](auto... x) { pair_logits_k<DZ, 2, 2><<<g, 256, 0, st()>>>(x...); }, a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// z [R, DZ] bf16 (DZ 448 or 512), lnw / lnb fp32 [DZ], wb [8, DZ] bf16 -> logits [R, 8] bf16
torch::Tensor pair_logits(torch::Tensor z, torch::Tensor lnw, torch::Tensor lnb, torch::Tensor wb, double eps, int64_t variant) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == at::kBFloat16 && z.is_contiguous() && z.dim() == 2, "pair_logits: z bf16 [R, DZ]");
  const int64_t dz = z.size(1);
  TORCH_CHECK(lnw.scalar_type() == at::kFloat && lnb.scalar_type() == at::kFloat && lnw.numel() == dz && lnb.numel() == dz && lnw.is_contiguous() && lnb.is_contiguous(),
              "pair_logits: lnw / lnb fp32 [DZ]");
  TORCH_CHECK(wb.scalar_type() == at::kBFloat16 && wb.is_contiguous() && wb.numel() == H * dz, "pair_logits: wb bf16 [8, DZ]");
  if (dz == 448) return pair_logits_t<448>(z, lnw, lnb, wb, eps, variant);
  if (dz == 512) return pair_logits_t<512>(z, lnw, lnb, wb, eps, variant);
  TORCH_CHECK(false, "pair_logits: d_pair 448 or 512, got ", dz);
  return {};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("to_hm", &to_hm);
  m.def("gate_fwd", &gate_fwd);
  m.def("from_hm", &from_hm);
  m.def("gate_bwd", &gate_bwd);
  m.def("pair_logits", &pair_logits);
}
