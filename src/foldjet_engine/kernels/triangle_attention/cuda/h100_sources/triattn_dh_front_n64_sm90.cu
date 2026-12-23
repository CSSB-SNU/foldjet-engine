// triattn_dh_front_n64_sm90.cu -- the fp16 front of the 64-channel-head inference core at pair lengths that are a multiple of 64 and not of
// 128: LayerNorm, the pair bias and its head-major scaled / masked form in one pass over the pair (sm_90a).
//
//   y = LN(x) in fp16, in the attention's row layout [M, C];  sbias [B, H, L, L] = fp16((y Wb^T) / scale), masked keys -inf
//
// A block owns 64 consecutive j of one (b, i) of the BIAS coordinates (L % 64 == 0: a block never crosses the end of a row), four warps of 16
// rows: a warp carries its rows from the load through the LayerNorm (into fp16 shared memory and out to y) and the mma.sync m16n8k16 of the
// bias, no block barrier in between.  The bias coordinates are either the attention's rows (read from the transposed pair for an ending
// node) or, for an ending node whose bias comes from the pair as it is (flip), the pair's own rows: the LayerNorm of a row does not depend
// on where it goes, so y is stored at the transposed row and the pair is read once for both.
// Arithmetic as triattn_generic_sm90.cu (ln_fwd_k for C > 128, the fp16 bias, front_bias_k<__half>).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <vector>

namespace {
using bf16 = __nv_bfloat16;
constexpr int ROWS = 64, THREADS = 128, MAXV = 2, G = 4;      // C <= 512: two 16-byte vectors per lane and row; G rows of loads in flight

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ void unpack8(const uint4& v, float (&f)[8]) {
  f[0] = bf_lo(v.x); f[1] = bf_hi(v.x); f[2] = bf_lo(v.y); f[3] = bf_hi(v.y);
  f[4] = bf_lo(v.z); f[5] = bf_hi(v.z); f[6] = bf_lo(v.w); f[7] = bf_hi(v.w);
}
__device__ __forceinline__ uint32_t pkh(float a, float b) {     // fp16 pair, a -> low half
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ uint4 pack8h(const float (&f)[8]) { return make_uint4(pkh(f[0], f[1]), pkh(f[2], f[3]), pkh(f[4], f[5]), pkh(f[6], f[7])); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__global__ void __launch_bounds__(THREADS) ln_bias_n64_k(const bf16* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bs,
                                                         __half* __restrict__ y, const __half* __restrict__ wb, const bool* __restrict__ mask,
                                                         __half* __restrict__ sbias, int C, float eps, int L, int src_tr, int dst_tr, int H, int Hp,
                                                         float inv_scale) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int SW = C + 8;                                  // padded row (elements): the A / B fragment loads are bank-conflict free
  __half* ys = reinterpret_cast<__half*>(smem_raw);      // [64][SW]
  __half* wbs = ys + ROWS * SW;                          // [Hp][SW]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nv = C >> 3;
  for (int i = threadIdx.x; i < Hp * nv; i += THREADS) {
    const int n = i / nv, c = i - n * nv;
    *reinterpret_cast<uint4*>(wbs + n * SW + c * 8) = *reinterpret_cast<const uint4*>(wb + (long)n * C + c * 8);
  }
  __syncthreads();
  const long row0 = (long)blockIdx.x * ROWS;             // (b L + i) L + j0, bias coordinates
  const long bi = row0 / L;
  const int j0 = (int)(row0 - bi * L), b = (int)(bi / L), i = (int)(bi - (long)b * L);
  const long tbase = ((long)b * L + j0) * L + i;         // the transposed row of (b, i, j0); the next j is L rows on
  const long sbase = src_tr ? tbase : row0, sstep = src_tr ? L : 1;
  const long dbase = dst_tr ? tbase : row0, dstep = dst_tr ? L : 1;
  for (int it0 = 0; it0 < 16; it0 += G) {
    float v[G][MAXV][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const long src = sbase + (16 * warp + it0 + g) * sstep;
#pragma unroll
      for (int a = 0; a < MAXV; ++a) {
        const int idx = lane + 32 * a;
        if (idx < nv) unpack8(*reinterpret_cast<const uint4*>(x + src * C + idx * 8), v[g][a]);
      }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const int rl = 16 * warp + it0 + g;
      float s = 0.f;
#pragma unroll
      for (int a = 0; a < MAXV; ++a) {
        if (lane + 32 * a < nv) {
#pragma unroll
          for (int e = 0; e < 8; ++e) s += v[g][a][e];
        }
      }
      const float mean = warp_sum(s) / C;
      float q = 0.f;
#pragma unroll
      for (int a = 0; a < MAXV; ++a) {
        if (lane + 32 * a < nv) {
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[g][a][e] - mean; q = fmaf(d, d, q); }
        }
      }
      const float rstd = rsqrtf(warp_sum(q) / C + eps);
#pragma unroll
      for (int a = 0; a < MAXV; ++a) {
        const int idx = lane + 32 * a;
        if (idx < nv) {
          const float4 w0 = *reinterpret_cast<const float4*>(w + idx * 8), w1 = *reinterpret_cast<const float4*>(w + idx * 8 + 4);
          const float4 b0 = *reinterpret_cast<const float4*>(bs + idx * 8), b1 = *reinterpret_cast<const float4*>(bs + idx * 8 + 4);
          const float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w}, bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
          float o[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) o[e] = fmaf((v[g][a][e] - mean) * rstd, ww[e], bb[e]);
          const uint4 pv = pack8h(o);
          *reinterpret_cast<uint4*>(y + (dbase + rl * dstep) * C + idx * 8) = pv;
          *reinterpret_cast<uint4*>(ys + rl * SW + idx * 8) = pv;
        }
      }
    }
  }
  __syncwarp();
  const int g8 = lane >> 2, t = lane & 3;
  for (int n0 = 0; n0 < Hp; n0 += 8) {
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const __half* ap = ys + (16 * warp + g8) * SW + 2 * t;
    const __half* bp = wbs + (n0 + g8) * SW + 2 * t;
    for (int k0 = 0; k0 < C; k0 += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(ap + k0), a1 = *reinterpret_cast<const uint32_t*>(ap + 8 * SW + k0);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(ap + k0 + 8), a3 = *reinterpret_cast<const uint32_t*>(ap + 8 * SW + k0 + 8);
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bp + k0), b1 = *reinterpret_cast<const uint32_t*>(bp + k0 + 8);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int h = n0 + 2 * t + (q & 1), r = 16 * warp + g8 + 8 * (q >> 1);
      if (h < H) {
        const bool keep = mask == nullptr || mask[(long)b * L + j0 + r];
        const float f = __half2float(__float2half_rn(c[q]));
        const float val = keep ? f * inv_scale : -INFINITY;
        sbias[(((long)b * H + h) * L + i) * L + j0 + r] = __float2half_rn(keep ? fmaxf(fminf(val, 6.0e4f), -6.0e4f) : val);
      }
    }
  }
}
}  // namespace

// x [B L L, C] bf16 (the pair as it is), wb [Hp, C] fp16 (the bias rows of the fp16 weights), mask [B, L] bool or empty
// -> (y fp16 [B L L, C] in the attention's row layout (trans: the pair transposed), sbias fp16 [B, H, L, L] from those rows or (flip) from the pair as it is)
std::vector<torch::Tensor> ln_bias_n64(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor wb, torch::Tensor mask, double eps, int64_t L,
                                       bool trans, bool flip, int64_t H, double scale) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x [M, C] bf16 contiguous");
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  const long M = x.size(0);
  const int C = (int)x.size(1), Hp = (int)wb.size(0);
  TORCH_CHECK(C > 128 && C <= 512 && C % 16 == 0 && L % 64 == 0 && L > 0 && M % (L * L) == 0 && M / ROWS < (1L << 31), "C in (128, 512], C % 16 == 0, L % 64 == 0");
  TORCH_CHECK(wb.scalar_type() == torch::kHalf && wb.is_contiguous() && wb.size(1) == C && Hp % 8 == 0 && H <= Hp, "wb [Hp, C] fp16");
  TORCH_CHECK(trans || !flip, "flip: the bias of an ending node from the pair as it is");
  const long B = M / (L * L);
  auto y = torch::empty_like(x, x.options().dtype(torch::kHalf));
  auto sbias = torch::empty({B, H, L, L}, x.options().dtype(torch::kHalf));
  torch::Tensor mk;
  const bool* mp = nullptr;
  if (mask.numel() > 0) { mk = mask.to(torch::kBool).contiguous(); TORCH_CHECK(mk.numel() == B * L, "mask [B, L]"); mp = mk.data_ptr<bool>(); }
  const size_t smem = (size_t)(ROWS + Hp) * (C + 8) * sizeof(__half);
  C10_CUDA_CHECK(cudaFuncSetAttribute(ln_bias_n64_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  ln_bias_n64_k<<<(unsigned)(M / ROWS), THREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(x.data_ptr()), w.data_ptr<float>(), b.data_ptr<float>(), reinterpret_cast<__half*>(y.data_ptr()),
      reinterpret_cast<const __half*>(wb.data_ptr()), mp, reinterpret_cast<__half*>(sbias.data_ptr()), C, (float)eps, (int)L,
      (int)(trans && !flip), (int)flip, (int)H, Hp, (float)(1.0 / scale));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, sbias};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ln_bias", &ln_bias_n64, "LayerNorm + head-major fp16 pair bias of the 64-channel-head inference front, one pass over the pair, L % 64 == 0",
        py::arg("x"), py::arg("w"), py::arg("b"), py::arg("wb"), py::arg("mask"), py::arg("eps"), py::arg("L"), py::arg("trans"), py::arg("flip"),
        py::arg("H"), py::arg("scale"));
}
