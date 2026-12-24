// RTX A5000 / A6000 (sm_86): the BIG-width MSA pair-weighted averaging's inference contraction and gate in one pass (pwa_wide_sm80, L = 128):
//
//   u[s, i, h 32 + c] = bf16( sigmoid_bf16(g[s, i, h 32 + c]) * bf16( sum_j w[h, i, j] v[s, j, h 32 + c] ) )
//
// for the natural [S L, 512] = [v | g] projection (v at columns 0..255, g at gcol..): the head-major copy of v, the contraction's bf16 output o and
// the gate pass of the CUTLASS route (3 passes over 67 MB tensors at S 1024) become one: v and g are read once, u is written once.
// A CTA is one head and `spb` MSA rows (s): the head's w [128, 128] sits in registers as mma A fragments (loaded once), v[s] is a [128 j, 32 c]
// tile moved by cp.async (3 stages), o = w v[s] runs on mma.sync m16n8k16 (bf16, fp32 accumulation; 4 warps x 32 rows i), and the gate is applied
// to the accumulators (rounded to bf16 first, as the CUTLASS route stores o) before the bf16 store of u. The gate's rounding is gate_fwd's
// (sigmoid rounded to bf16, then the product).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
using bf16 = __nv_bfloat16;
constexpr int H = 8, C = 32, HC = H * C, L = 128, THREADS = 128, STAGES = 3, BPAD = C + 8;

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }

__device__ __forceinline__ void cp16(void* smem, const void* gmem) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float x, float y) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float2 unpack2(uint32_t u) {
  const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&u);
  return __bfloat1622float2(v);
}

__global__ void __launch_bounds__(THREADS) fused_k(const bf16* __restrict__ w, const bf16* __restrict__ vg, long ld, int gcol, bf16* __restrict__ u, int S, int spb) {
  __shared__ __align__(16) bf16 sb[STAGES][L][BPAD];
  const int h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int s0 = blockIdx.x * spb, n = min(S - s0, spb);
  if (n <= 0) return;

  auto load_tile = [&](int k, int stage) {
    const bf16* src = vg + (long)(s0 + k) * L * ld + h * C;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int q = threadIdx.x + THREADS * r, j = q >> 2, cc = q & 3;
      cp16(&sb[stage][j][cc * 8], src + (long)j * ld + cc * 8);
    }
  };
#pragma unroll
  for (int p = 0; p < STAGES - 1; ++p) {
    if (p < n) load_tile(p, p);
    cp_commit();
  }

  uint32_t a[2][8][4];  // w[h] rows warp 32 .. +32 as A fragments
  const bf16* wh = w + (long)h * L * L;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int r0 = warp * 32 + mt * 16 + g, c0 = ks * 16 + 2 * t;
      a[mt][ks][0] = *reinterpret_cast<const uint32_t*>(wh + (long)r0 * L + c0);
      a[mt][ks][1] = *reinterpret_cast<const uint32_t*>(wh + (long)(r0 + 8) * L + c0);
      a[mt][ks][2] = *reinterpret_cast<const uint32_t*>(wh + (long)r0 * L + c0 + 8);
      a[mt][ks][3] = *reinterpret_cast<const uint32_t*>(wh + (long)(r0 + 8) * L + c0 + 8);
    }

  for (int k = 0; k < n; ++k) {
    cp_wait<STAGES - 2>();
    __syncthreads();  // tile k landed for every thread; the stage the next load overwrites (tile k - 1's) is no longer read
    if (k + STAGES - 1 < n) load_tile(k + STAGES - 1, (k + STAGES - 1) % STAGES);
    cp_commit();

    const int s = s0 + k;
    uint32_t gv[2][4][2];  // the gate's g at this thread's accumulator positions
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int i = warp * 32 + mt * 16 + g + hf * 8;
          gv[mt][nt][hf] = *reinterpret_cast<const uint32_t*>(vg + ((long)s * L + i) * ld + gcol + h * C + nt * 8 + 2 * t);
        }

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.f;

    const int stage = k % STAGES;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t b[4][2];
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        uint32_t r[4];
        const int mi = lane >> 3, rr = lane & 7;
        ldsm_x4_t(r, &sb[stage][ks * 16 + (mi & 1) * 8 + rr][(2 * pp + (mi >> 1)) * 8]);
        b[2 * pp][0] = r[0], b[2 * pp][1] = r[1], b[2 * pp + 1][0] = r[2], b[2 * pp + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma16816(acc[mt][nt], a[mt][ks], b[nt][0], b[nt][1]);
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int i = warp * 32 + mt * 16 + g + hf * 8;
          const float2 gg = unpack2(gv[mt][nt][hf]);
          const float o0 = bfr(acc[mt][nt][hf * 2]), o1 = bfr(acc[mt][nt][hf * 2 + 1]);
          *reinterpret_cast<uint32_t*>(u + ((long)s * L + i) * HC + h * C + nt * 8 + 2 * t) = pack2(bfr(sigm(gg.x)) * o0, bfr(sigm(gg.y)) * o1);
        }
  }
}
}  // namespace

// w [8, 128, 128] bf16, vg [S 128, ld] bf16 ([v | g]: v at columns 0..255, g at gcol..gcol + 255) -> u [S 128, 256] bf16
void contract_gate(torch::Tensor w, torch::Tensor vg, int64_t gcol, torch::Tensor u, int64_t S, int64_t spb) {
  TORCH_CHECK(w.is_cuda() && w.scalar_type() == at::kBFloat16 && w.is_contiguous() && w.numel() == (long)H * L * L, "contract_gate: w bf16 [8, 128, 128]");
  TORCH_CHECK(vg.is_cuda() && vg.scalar_type() == at::kBFloat16 && vg.dim() == 2 && vg.size(0) == S * L && vg.stride(1) == 1 && gcol % 8 == 0 && vg.size(1) >= gcol + HC &&
                  vg.stride(0) % 8 == 0,
              "contract_gate: vg bf16 [S 128, >= gcol + 256], 16-byte aligned rows");
  TORCH_CHECK(u.is_cuda() && u.scalar_type() == at::kBFloat16 && u.is_contiguous() && u.size(0) == S * L && u.size(1) == HC, "contract_gate: u bf16 [S 128, 256]");
  TORCH_CHECK(spb >= 1, "contract_gate: spb >= 1");
  const c10::cuda::CUDAGuard guard(w.device());
  const dim3 grid((unsigned)((S + spb - 1) / spb), H);
  fused_k<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const bf16*>(w.data_ptr()), reinterpret_cast<const bf16*>(vg.data_ptr()), vg.stride(0), (int)gcol,
                                                                  reinterpret_cast<bf16*>(u.data_ptr()), (int)S, (int)spb);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("contract_gate", &contract_gate); }
