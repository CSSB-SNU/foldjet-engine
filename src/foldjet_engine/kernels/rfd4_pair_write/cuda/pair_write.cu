// pair_write.cu -- RFD4-Proteina PairReprUpdate's hadamard single-to-pair write as two kernels, H100.
//
// z1[b, i, j, c] = (z[b, i, j, c] + pi[b, j, c] pj[b, i, c]) m[b, i] m[b, j], pp = [pi | pj] ([B, N, 2D] bf16, the projection of
// the single track), m the bool token mask. Upstream (and the engine's PyTorch path) runs it as broadcast elementwise kernels that
// do not vectorise (~1.7 ms forward + backward at B4 N256 D384); the one-direction TriMul folds it into its first kernel
// (trimul_inproj/cuda/h100_b200style_pairwrite), the bidirectional one takes z1 from here.
//
// k_fwd: one 16-byte vector (8 channels) per thread, fp32 inside, one bf16 rounding of z1.
// k_bwd: dz = dz1 m_i m_j (exact), and the projection's gradient dpi[b, j] = sum_i dz1 m pj[b, i], dpj[b, i] = sum_j dz1 m pi[b, j].
//   A block owns RI rows i x JT columns j of one sample: dpi sums over its rows stay in registers (one partial per row tile), dpj
//   sums over its columns go through shared memory (one partial per column tile). k_reduce adds the partials in a fixed order into
//   dpp (bf16): no atomics, the same bits on every run.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;
#define DEVI __device__ __forceinline__

constexpr int RI = 16;  // rows i per backward block
constexpr int KJ = 8;   // columns j per thread slot in a backward block (JT = KJ x slots = 64)

DEVI void unpack8(const uint4& v, float* f) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    float2 t = __bfloat1622float2(h[e]);
    f[2 * e] = t.x;
    f[2 * e + 1] = t.y;
  }
}

DEVI uint4 pack8(const float* f) {
  uint4 v;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
  for (int e = 0; e < 4; ++e) h[e] = __floats2bfloat162_rn(f[2 * e], f[2 * e + 1]);
  return v;
}

__global__ void k_fwd(const bf16* __restrict__ z, const bf16* __restrict__ pp, const bool* __restrict__ mask, bf16* __restrict__ out,
                      int N, int D, int64_t vectors) {
  const int L = D / 8;
  for (int64_t v = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; v < vectors; v += (int64_t)gridDim.x * blockDim.x) {
    const int64_t row = v / L;  // (b, i, j)
    const int c = (int)(v - row * L) * 8;
    const int j = (int)(row % N);
    const int64_t bi = row / N;  // b N + i
    const int64_t bj = bi - bi % N + j;
    uint4 r = make_uint4(0u, 0u, 0u, 0u);
    if (mask[bi] && mask[bj]) {
      float zf[8], a[8], b[8], o[8];
      unpack8(__ldcs(reinterpret_cast<const uint4*>(z + v * 8)), zf);
      unpack8(*reinterpret_cast<const uint4*>(pp + bj * 2 * D + c), a);      // pi[b, j]
      unpack8(*reinterpret_cast<const uint4*>(pp + bi * 2 * D + D + c), b);  // pj[b, i]
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = __fadd_rn(zf[e], __fmul_rn(a[e], b[e]));
      r = pack8(o);
    }
    __stcs(reinterpret_cast<uint4*>(out + v * 8), r);
  }
}

// grid (N / JT, N / RI, B), block S x L threads (S slots of L = D / 8 lanes); JT = KJ S.
__global__ void __launch_bounds__(384, 1) k_bwd(const bf16* __restrict__ dz1, const bf16* __restrict__ pp, const bool* __restrict__ mask, bf16* __restrict__ dz,
                      float* __restrict__ part_pi, float* __restrict__ part_pj, int N, int D) {
  extern __shared__ float red[];  // [S][D]
  const int L = D / 8, S = blockDim.x / L;
  const int s = threadIdx.x / L, c = (threadIdx.x - s * L) * 8;
  const int b = blockIdx.z, it = blockIdx.y, jt = blockIdx.x;
  const int JT = KJ * S, NI = gridDim.y, NJ = gridDim.x;
  const int i0 = it * RI, j0 = jt * JT;
  const int64_t sb = (int64_t)b * N;
  uint4 pik[KJ];  // pi[b, j] packed (bf16): unpacked at each use, which keeps the block at 384 threads
  float acc[KJ][8];
  bool mj[KJ];
#pragma unroll
  for (int k = 0; k < KJ; ++k) {
    const int j = j0 + k * S + s;
    mj[k] = mask[sb + j];
    pik[k] = *reinterpret_cast<const uint4*>(pp + (sb + j) * 2 * D + c);
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[k][e] = 0.f;
  }
  for (int ii = 0; ii < RI; ++ii) {
    const int i = i0 + ii;
    const bool mi = mask[sb + i];
    float pj[8], t[8];
    unpack8(*reinterpret_cast<const uint4*>(pp + (sb + i) * 2 * D + D + c), pj);
#pragma unroll
    for (int e = 0; e < 8; ++e) t[e] = 0.f;
    const int64_t rowbase = ((sb + i) * N) * D;
#pragma unroll
    for (int k = 0; k < KJ; ++k) {
      const int j = j0 + k * S + s;
      const int64_t off = rowbase + (int64_t)j * D + c;
      uint4 r = make_uint4(0u, 0u, 0u, 0u);
      if (mi && mj[k]) {
        r = __ldcs(reinterpret_cast<const uint4*>(dz1 + off));
        float g[8], pi[8];
        unpack8(r, g);
        unpack8(pik[k], pi);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          acc[k][e] = __fmaf_rn(g[e], pj[e], acc[k][e]);
          t[e] = __fmaf_rn(g[e], pi[e], t[e]);
        }
      }
      __stcs(reinterpret_cast<uint4*>(dz + off), r);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) red[s * D + c + e] = t[e];
    __syncthreads();
    for (int ch = threadIdx.x; ch < D; ch += blockDim.x) {
      float u = 0.f;
      for (int q = 0; q < S; ++q) u += red[q * D + ch];
      part_pj[(((int64_t)b * NJ + jt) * N + i) * D + ch] = u;
    }
    __syncthreads();
  }
#pragma unroll
  for (int k = 0; k < KJ; ++k) {
    const int j = j0 + k * S + s;
    float* p = part_pi + (((int64_t)b * NI + it) * N + j) * D + c;
    *reinterpret_cast<float4*>(p) = make_float4(acc[k][0], acc[k][1], acc[k][2], acc[k][3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(acc[k][4], acc[k][5], acc[k][6], acc[k][7]);
  }
}

// dpp[b, n, :D] = sum over row tiles of part_pi[b, ., n], dpp[b, n, D:] = sum over column tiles of part_pj[b, ., n].
__global__ void k_reduce(const float* __restrict__ part_pi, const float* __restrict__ part_pj, bf16* __restrict__ dpp, int B, int N,
                         int D, int NI, int NJ) {
  const int64_t total = (int64_t)B * N * 2 * D;
  for (int64_t x = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; x < total; x += (int64_t)gridDim.x * blockDim.x) {
    const int col = (int)(x % (2 * D));
    const int64_t bn = x / (2 * D);
    const int b = (int)(bn / N), n = (int)(bn % N);
    float u = 0.f;
    if (col < D) {
      for (int q = 0; q < NI; ++q) u += part_pi[(((int64_t)b * NI + q) * N + n) * D + col];
    } else {
      for (int q = 0; q < NJ; ++q) u += part_pj[(((int64_t)b * NJ + q) * N + n) * D + col - D];
    }
    dpp[x] = __float2bfloat16_rn(u);
  }
}

static void check(const torch::Tensor& z, const torch::Tensor& pp, const torch::Tensor& mask) {
  TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.dim() == 4 && z.is_contiguous(), "z: contiguous bf16 [B, N, N, D]");
  const int64_t B = z.size(0), N = z.size(1), D = z.size(3);
  TORCH_CHECK(z.size(2) == N && D % 8 == 0, "z: square, D a multiple of 8");
  TORCH_CHECK(pp.scalar_type() == torch::kBFloat16 && pp.is_contiguous() && pp.dim() == 3 && pp.size(0) == B && pp.size(1) == N &&
                  pp.size(2) == 2 * D, "pp: contiguous bf16 [B, N, 2D]");
  TORCH_CHECK(mask.scalar_type() == torch::kBool && mask.is_contiguous() && mask.numel() == B * N, "mask: contiguous bool [B, N]");
}

torch::Tensor fwd(torch::Tensor z, torch::Tensor pp, torch::Tensor mask) {
  check(z, pp, mask);
  auto out = torch::empty_like(z);
  const int N = (int)z.size(1), D = (int)z.size(3);
  const int64_t vectors = z.numel() / 8;
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, z.get_device());
  const int64_t blocks = std::min<int64_t>((vectors + 255) / 256, (int64_t)sms * 8);
  k_fwd<<<(unsigned)blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const bf16*>(z.data_ptr()), reinterpret_cast<const bf16*>(pp.data_ptr()), mask.data_ptr<bool>(),
      reinterpret_cast<bf16*>(out.data_ptr()), N, D, vectors);
  return out;
}

std::vector<torch::Tensor> bwd(torch::Tensor dz1, torch::Tensor pp, torch::Tensor mask) {
  check(dz1, pp, mask);
  const int B = (int)dz1.size(0), N = (int)dz1.size(1), D = (int)dz1.size(3), L = D / 8;
  const int S = std::max(1, 384 / L);
  const int JT = KJ * S;
  TORCH_CHECK(S * L <= 1024 && N % JT == 0 && N % RI == 0, "N must be a multiple of the column tile");
  const int NI = N / RI, NJ = N / JT;
  auto dz = torch::empty_like(dz1);
  auto f32 = dz1.options().dtype(torch::kFloat32);
  auto part_pi = torch::empty({B, NI, N, D}, f32);
  auto part_pj = torch::empty({B, NJ, N, D}, f32);
  auto dpp = torch::empty_like(pp);
  auto stream = at::cuda::getCurrentCUDAStream();
  k_bwd<<<dim3(NJ, NI, B), S * L, S * D * sizeof(float), stream>>>(
      reinterpret_cast<const bf16*>(dz1.data_ptr()), reinterpret_cast<const bf16*>(pp.data_ptr()), mask.data_ptr<bool>(),
      reinterpret_cast<bf16*>(dz.data_ptr()), part_pi.data_ptr<float>(), part_pj.data_ptr<float>(), N, D);
  const int64_t total = (int64_t)B * N * 2 * D;
  k_reduce<<<(unsigned)std::min<int64_t>((total + 255) / 256, 4096), 256, 0, stream>>>(
      part_pi.data_ptr<float>(), part_pj.data_ptr<float>(), reinterpret_cast<bf16*>(dpp.data_ptr()), B, N, D, NI, NJ);
  return {dz, dpp};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &fwd);
  m.def("bwd", &bwd);
}
