// Single-pass vectorized BF16 -> FP8 (e4m3) quantize + transpose + delayed amax tracker for H100 TriMul contractions.
// Uses 64x64 tiles with 128-bit uint4 loads, 64-bit uint2 stores, and read-before-CAS atomicMax to approach peak HBM3 BW.
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

__device__ __forceinline__ uint8_t bf16_to_e4m3(float v, float inv_s) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
  // Read-before-CAS: 99.9% of blocks skip atomicCAS once next_amax is near the global max.
  if (val <= __ldg(addr)) return;
  int* addr_i = reinterpret_cast<int*>(addr);
  int old = *addr_i, assumed;
  int val_i = __float_as_int(val);
  while (val_i > old) {
    assumed = old;
    old = atomicCAS(addr_i, assumed, val_i);
    if (old == assumed) break;
  }
}

// Grid: (L / 64, L / 64, B), Block: (8, 32) = 256 threads
// Each thread processes 2 rows x 8 cols = 16 elements (2x 128-bit uint4 loads, 2x 64-bit uint2 stores).
__global__ void __launch_bounds__(256) quant_dual_e4m3_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q,
    uint8_t* __restrict__ qt,
    float* __restrict__ next_amax,
    const float* __restrict__ inv_scale_ptr,
    int L) {
  __shared__ uint8_t smem[64][65];
  const int b = blockIdx.z;
  const int tile_r = blockIdx.y * 64;
  const int tile_c = blockIdx.x * 64;
  const int tx = threadIdx.x;  // 0..7 (groups of 8 cols)
  const int ty = threadIdx.y;  // 0..31 (2 rows per thread: ty and ty+32)

  const float inv_s = __ldg(inv_scale_ptr);
  const long plane_off = (long)b * L * L;
  float local_max = 0.f;

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = ty + half * 32;
    const long row_off = plane_off + (long)(tile_r + r) * L + tile_c + tx * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + row_off);
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint8_t e[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[i]);
      const float2 f2 = __bfloat1622float2(b2);
      local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
      e[2 * i + 0] = bf16_to_e4m3(f2.x, inv_s);
      e[2 * i + 1] = bf16_to_e4m3(f2.y, inv_s);
    }
    uint2 out_q;
    out_q.x = (uint32_t)e[0] | ((uint32_t)e[1] << 8) | ((uint32_t)e[2] << 16) | ((uint32_t)e[3] << 24);
    out_q.y = (uint32_t)e[4] | ((uint32_t)e[5] << 8) | ((uint32_t)e[6] << 16) | ((uint32_t)e[7] << 24);
    *reinterpret_cast<uint2*>(q + row_off) = out_q;

    #pragma unroll
    for (int i = 0; i < 8; ++i) smem[r][tx * 8 + i] = e[i];
  }

  #pragma unroll
  for (int m = 16; m > 0; m >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, m));
  }
  __shared__ float sm_max[8];
  const int tid = ty * 8 + tx;
  const int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) sm_max[wid] = local_max;

  __syncthreads();

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = ty + half * 32;
    uint8_t t[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = smem[tx * 8 + i][r];
    uint2 out_qt;
    out_qt.x = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    out_qt.y = (uint32_t)t[4] | ((uint32_t)t[5] << 8) | ((uint32_t)t[6] << 16) | ((uint32_t)t[7] << 24);
    const long t_off = plane_off + (long)(tile_c + r) * L + tile_r + tx * 8;
    *reinterpret_cast<uint2*>(qt + t_off) = out_qt;
  }

  if (tid == 0) {
    float bmax = sm_max[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) bmax = fmaxf(bmax, sm_max[i]);
    if (bmax > 0.f) atomicMaxFloat(next_amax, bmax);
  }
}

__global__ void update_fp8_scale_kernel(float* __restrict__ next_amax, float* __restrict__ scale, float* __restrict__ inv_scale) {
  float amax = *next_amax;
  *next_amax = 0.f;
  if (amax > 0.f) {
    // Power-of-two scale with 2x headroom (matches docs/fp8.md pow2 contract; prevents clipping on training spikes).
    float raw = fmaxf((amax * 2.0f) / 448.f, 9.313225746154785e-10f);
    float s = exp2f(ceilf(log2f(raw)));
    *scale = s;
    *inv_scale = 1.f / s;
  }
}

// Update delayed scale from K1's scaled amax (where K1 writes max |v * inv_scale| into scaled_amax).
// Also fills the per-channel qinv vector [n_ch] in-place so K1 stays 100% CUDA-Graph safe.
__global__ void update_k1_fp8_scale_kernel(
    float* __restrict__ scaled_amax,
    float* __restrict__ scale,
    float* __restrict__ qinv_vec,
    int n_ch) {
  __shared__ float new_inv;
  if (threadIdx.x == 0) {
    float sa = *scaled_amax;
    *scaled_amax = 0.f;
    float s = *scale;
    if (sa > 0.f) {
      float true_amax = sa * s;
      float raw = fmaxf((true_amax * 2.0f) / 448.f, 9.313225746154785e-10f);
      s = exp2f(ceilf(log2f(raw)));
      *scale = s;
    }
    new_inv = 1.f / s;
  }
  __syncthreads();
  const float inv_s = new_inv;
  for (int i = threadIdx.x; i < n_ch; i += blockDim.x) {
    qinv_vec[i] = inv_s;
  }
}

// Pure FP8 (e4m3) 64x64 tiled transpose: q[B, L, L] -> qt[B, L, L] (256 MB total at B=128, L=1024 -> ~80 us).
__global__ void __launch_bounds__(256) transpose_e4m3_kernel(
    const uint8_t* __restrict__ q,
    uint8_t* __restrict__ qt,
    int L) {
  __shared__ uint8_t smem[64][65];
  const int b = blockIdx.z;
  const int tile_r = blockIdx.y * 64;
  const int tile_c = blockIdx.x * 64;
  const int tx = threadIdx.x;  // 0..7 (groups of 8 cols)
  const int ty = threadIdx.y;  // 0..31 (2 rows per thread)
  const long plane_off = (long)b * L * L;

  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = ty + half * 32;
    const long row_off = plane_off + (long)(tile_r + r) * L + tile_c + tx * 8;
    const uint2 in_q = *reinterpret_cast<const uint2*>(q + row_off);
    smem[r][tx * 8 + 0] = (uint8_t)(in_q.x);
    smem[r][tx * 8 + 1] = (uint8_t)(in_q.x >> 8);
    smem[r][tx * 8 + 2] = (uint8_t)(in_q.x >> 16);
    smem[r][tx * 8 + 3] = (uint8_t)(in_q.x >> 24);
    smem[r][tx * 8 + 4] = (uint8_t)(in_q.y);
    smem[r][tx * 8 + 5] = (uint8_t)(in_q.y >> 8);
    smem[r][tx * 8 + 6] = (uint8_t)(in_q.y >> 16);
    smem[r][tx * 8 + 7] = (uint8_t)(in_q.y >> 24);
  }
  __syncthreads();
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = ty + half * 32;
    uint8_t t[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = smem[tx * 8 + i][r];
    uint2 out_qt;
    out_qt.x = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    out_qt.y = (uint32_t)t[4] | ((uint32_t)t[5] << 8) | ((uint32_t)t[6] << 16) | ((uint32_t)t[7] << 24);
    const long t_off = plane_off + (long)(tile_c + r) * L + tile_r + tx * 8;
    *reinterpret_cast<uint2*>(qt + t_off) = out_qt;
  }
}

}  // namespace

void update_fp8_scale(torch::Tensor next_amax, torch::Tensor scale, torch::Tensor inv_scale) {
  auto stream = at::cuda::getCurrentCUDAStream();
  update_fp8_scale_kernel<<<1, 1, 0, stream>>>(
      next_amax.data_ptr<float>(), scale.data_ptr<float>(), inv_scale.data_ptr<float>());
}

void update_k1_fp8_scale(torch::Tensor scaled_amax, torch::Tensor scale, torch::Tensor qinv_vec) {
  TORCH_CHECK(qinv_vec.is_cuda() && qinv_vec.is_contiguous() && qinv_vec.dtype() == torch::kFloat32,
              "qinv_vec must be contiguous CUDA fp32");
  auto stream = at::cuda::getCurrentCUDAStream();
  const int n_ch = (int)qinv_vec.numel();
  update_k1_fp8_scale_kernel<<<1, 128, 0, stream>>>(
      scaled_amax.data_ptr<float>(), scale.data_ptr<float>(), qinv_vec.data_ptr<float>(), n_ch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor transpose_e4m3(torch::Tensor q) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.dtype() == torch::kFloat8_e4m3fn && q.dim() == 3,
              "q must be contiguous CUDA e4m3 [B, L, L]");
  const int B = (int)q.size(0);
  const int L = (int)q.size(1);
  TORCH_CHECK(q.size(2) == L && L % 64 == 0, "L must be square and multiple of 64");
  auto qt = torch::empty_like(q);
  auto stream = at::cuda::getCurrentCUDAStream();
  transpose_e4m3_kernel<<<dim3(L / 64, L / 64, B), dim3(8, 32), 0, stream>>>(
      reinterpret_cast<const uint8_t*>(q.data_ptr()),
      reinterpret_cast<uint8_t*>(qt.data_ptr()),
      L);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return qt;
}

std::vector<torch::Tensor> quant_dual_e4m3(
    torch::Tensor x,
    torch::Tensor scale,
    torch::Tensor inv_scale,
    torch::Tensor next_amax,
    bool update_first) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.dim() == 3,
              "x must be contiguous CUDA BF16 [B, L, L]");
  const int B = (int)x.size(0);
  const int L = (int)x.size(1);
  TORCH_CHECK(x.size(2) == L && L % 64 == 0, "L must be square and multiple of 64");

  auto stream = at::cuda::getCurrentCUDAStream();
  if (update_first) {
    update_fp8_scale_kernel<<<1, 1, 0, stream>>>(
        next_amax.data_ptr<float>(), scale.data_ptr<float>(), inv_scale.data_ptr<float>());
  }

  auto opt = x.options().dtype(torch::kFloat8_e4m3fn);
  auto q = torch::empty({B, L, L}, opt);
  auto qt = torch::empty({B, L, L}, opt);

  dim3 grid(L / 64, L / 64, B);
  dim3 block(8, 32);
  quant_dual_e4m3_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      reinterpret_cast<uint8_t*>(q.data_ptr()),
      reinterpret_cast<uint8_t*>(qt.data_ptr()),
      next_amax.data_ptr<float>(),
      inv_scale.data_ptr<float>(),
      L);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, qt};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quant_dual_e4m3", &quant_dual_e4m3, "Single-pass BF16 -> FP8 (e4m3) quantize + transpose + delayed amax");
  m.def("transpose_e4m3", &transpose_e4m3, "Tiled 64x64 FP8 (e4m3) transpose");
  m.def("update_fp8_scale", &update_fp8_scale, "Update delayed FP8 scale from next_amax");
  m.def("update_k1_fp8_scale", &update_k1_fp8_scale, "Update delayed K1 FP8 scale and qinv vector from scaled_amax");
}
