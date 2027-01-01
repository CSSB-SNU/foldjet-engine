// The reduced IPA's attention of the Genie 3 latent block (modules/reduced_pair_attention.py), hand-written CUDA: ONE source, built per arch by
// kernels/reduced_pair_attention/cuda/__init__.py. Inference only (no backward).
//
//   bias[h, j] = z[b, i, j, :] . w[h, :] + bias[h]
//   logit      = (q_i . k_j) * sc_qk + sc_b * bias[h, j] + INF * (m_i m_j - 1)        (the reference's operations in the reference's order)
//   a          = softmax_j(logit)
//   out[b, i]  = [ sum_j a[h, j] v[b, j, h, :]   (H * C)  |  sum_j a[h, j] z[b, i, j, :]   (H * Cz) ]      (the cat the output Linear reads)
//
// The statements it replaces read the pair stream twice through PyTorch (the bias Linear: an fp32 GEMM with 12 output columns, and the pair read-out: a
// batched [H, N] x [N, Cz] product after a copy of the permuted weights) and write the [B, H, N, N] logits and weights to memory; here one CTA takes one
// query row (b, i): it streams the row z[b, i, :, :] once for the bias (a warp a key, 12 head dot products by a lane-split of the 128 channels and a
// butterfly sum), keeps the 12 x N logits in shared memory, takes the softmax per head, and reads the row again (L1 / L2) for the read-out.
// All arithmetic is fp32 (FMA); the sums differ from cuBLAS' only in the order.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>

namespace {
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kH = 12;    // heads
constexpr int kC = 16;    // per-head width of q / k / v
constexpr int kCz = 128;  // pair channels
constexpr int kVU = 32;  // keys of v in flight per thread in the value read-out
constexpr int kMaxSmem = 200 * 1024;

// A CTA takes R consecutive query rows (b, i0 .. i0 + R - 1): the keys' k / v are read once for the R rows.
// q [B, N, H, C], kv [B, N, 2HC] (the k block, then the v block), z [B, N, N, Cz], w [H, Cz], bias [H], mask [B, N] (0 / 1) -> out [B, N, H * (C + Cz)]
template <int R>
__global__ void __launch_bounds__(kThreads, 2) fwd_kernel(const float* __restrict__ q, int ldq, const float* __restrict__ kv, int ldkv, const float* __restrict__ z, const float* __restrict__ w,
                                                          const float* __restrict__ bias, const float* __restrict__ mask, float* __restrict__ out, int n, float sc_qk,
                                                          float sc_b, float inf, int dbg) {
  extern __shared__ __align__(16) float smem[];
  const int ldn = n | 1;                    // the logit rows' stride (odd: the transposition below is conflict-free)
  float* qs = smem;                         // [R][H][C]
  float* logit = qs + R * kH * kC;          // [R][H][ldn]: z . w per key and head (phase 1a), then the logits, then the attention weights (in place)
  float* red = logit + ((R * kH * ldn + 3) & ~3);  // [4][H][Cz]: the partial read-outs of 3a
  const int b = blockIdx.y, i0 = blockIdx.x * R;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t brow = (int64_t)b * n;
  for (int t = tid; t < R * kH * kC; t += kThreads) qs[t] = q[(brow + min(i0 + t / (kH * kC), n - 1)) * ldq + t % (kH * kC)];
  const float* __restrict__ zb = z + brow * n * kCz;
  // ---- phase 1a: z . w for every row, key and head. A lane takes 3 heads and 16 channels (4 interleaved float4) of a key, 8 lanes share a key (the heads' partial
  //      sums meet in 3 xor steps); the weights stay in registers.
  if (!(dbg & 1)) {
    const int cg = lane & 7, hg = lane >> 3;
    float4 wr[3][4];
#pragma unroll
    for (int k = 0; k < 3; ++k)
#pragma unroll
      for (int t = 0; t < 4; ++t) wr[k][t] = reinterpret_cast<const float4*>(w + (hg * 3 + k) * kCz)[t * 8 + cg];
#pragma unroll 3
    for (int j = warp; j < n; j += kWarps) {
      float4 zv[R][4];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < 4; ++t) zv[r][t] = reinterpret_cast<const float4*>(zb + ((int64_t)min(i0 + r, n - 1) * n + j) * kCz)[t * 8 + cg];
      float p[R][3];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          float s = 0.f;
#pragma unroll
          for (int t = 0; t < 4; ++t) s += zv[r][t].x * wr[k][t].x + zv[r][t].y * wr[k][t].y + zv[r][t].z * wr[k][t].z + zv[r][t].w * wr[k][t].w;
          p[r][k] = s;
        }
#pragma unroll
      for (int o = 1; o <= 4; o <<= 1)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
          for (int k = 0; k < 3; ++k) p[r][k] += __shfl_xor_sync(0xffffffffu, p[r][k], o);
      if (cg < 3) {
#pragma unroll
        for (int r = 0; r < R; ++r) logit[(r * kH + hg * 3 + cg) * ldn + j] = cg == 0 ? p[r][0] : (cg == 1 ? p[r][1] : p[r][2]);
      }
    }
  }
  __syncthreads();
  // ---- phase 1b: the logits; 4 lanes a (key, head), a float4 of q . k each, the k float4 read once for the R rows
  if (!(dbg & 2)) {
    const float* mrow = mask + brow;
    float mi[R];
#pragma unroll
    for (int r = 0; r < R; ++r) mi[r] = mask[brow + min(i0 + r, n - 1)];
#pragma unroll 4
    for (int base = 0; base < n * kH * 4; base += kThreads) {
      const int item = base + tid;
      const int c4 = item & 3, jh = item >> 2;  // jh = key * H + head
      const bool ok = jh < n * kH;
      const int j = ok ? jh / kH : 0, h = ok ? jh - j * kH : 0;
      const float4 kk4 = reinterpret_cast<const float4*>(kv + (brow + j) * ldkv + h * kC)[c4];
      float dot[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float4 q4 = reinterpret_cast<const float4*>(qs + (r * kH + h) * kC)[c4];
        dot[r] = q4.x * kk4.x + q4.y * kk4.y + q4.z * kk4.z + q4.w * kk4.w;
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        dot[r] += __shfl_xor_sync(0xffffffffu, dot[r], 1);
        dot[r] += __shfl_xor_sync(0xffffffffu, dot[r], 2);
      }
      if (c4 == 0 && ok) {
        const float mj = mrow[j];
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float* lp = logit + (r * kH + h) * ldn + j;
          const float x = dot[r] * sc_qk + sc_b * (*lp + bias[h]);
          *lp = x + inf * (mi[r] * mj - 1.f);
        }
      }
    }
  }
  __syncthreads();
  // ---- phase 2: the softmax of every row and head over the keys, a warp a (row, head)
  for (int rh = warp; rh < R * kH && !(dbg & 4); rh += kWarps) {
    float* lg = logit + rh * ldn;
    float m = -INFINITY;
    for (int j = lane; j < n; j += 32) m = fmaxf(m, lg[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float s = 0.f;
    for (int j = lane; j < n; j += 32) {
      const float e = expf(lg[j] - m);
      lg[j] = e;
      s += e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float inv = 1.f / s;
    for (int j = lane; j < n; j += 32) lg[j] = lg[j] * inv;
  }
  __syncthreads();
  // ---- phase 3a: the pair read-out of every row; a warp takes every 8th key and all 12 heads, a lane 4 channels; the 8 partial sums are added through shared memory
  for (int r = 0; r < R && !(dbg & 8); ++r) {
    const int i = min(i0 + r, n - 1);
    const float4* __restrict__ zrow = reinterpret_cast<const float4*>(zb + (int64_t)i * n * kCz);
    const float* ar = logit + r * kH * ldn;
    float4 acc[kH];
#pragma unroll
    for (int h = 0; h < kH; ++h) acc[h] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int j0 = warp; j0 < n; j0 += kWarps * 4) {
      float4 zv[4];  // four keys' rows in flight
#pragma unroll
      for (int u = 0; u < 4; ++u) zv[u] = zrow[(int64_t)min(j0 + u * kWarps, n - 1) * (kCz / 4) + lane];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = j0 + u * kWarps;
        if (j < n) {
          float a[kH];
#pragma unroll
          for (int h = 0; h < kH; ++h) a[h] = ar[h * ldn + j];
#pragma unroll
          for (int h = 0; h < kH; ++h) {
            acc[h].x += a[h] * zv[u].x;
            acc[h].y += a[h] * zv[u].y;
            acc[h].z += a[h] * zv[u].z;
            acc[h].w += a[h] * zv[u].w;
          }
        }
      }
    }
    float4* red4 = reinterpret_cast<float4*>(red);
    // 8 -> 4 -> 2 -> 1 warps; red holds the writers' [H][Cz / 4] float4s
    __syncthreads();
    if (warp >= 4) {
#pragma unroll
      for (int h = 0; h < kH; ++h) red4[((warp - 4) * kH + h) * (kCz / 4) + lane] = acc[h];
    }
    __syncthreads();
    if (warp < 4) {
#pragma unroll
      for (int h = 0; h < kH; ++h) {
        const float4 o = red4[(warp * kH + h) * (kCz / 4) + lane];
        acc[h].x += o.x, acc[h].y += o.y, acc[h].z += o.z, acc[h].w += o.w;
      }
    }
    __syncthreads();
    if (warp == 2 || warp == 3) {
#pragma unroll
      for (int h = 0; h < kH; ++h) red4[((warp - 2) * kH + h) * (kCz / 4) + lane] = acc[h];
    }
    __syncthreads();
    if (warp < 2) {
#pragma unroll
      for (int h = 0; h < kH; ++h) {
        const float4 o = red4[(warp * kH + h) * (kCz / 4) + lane];
        acc[h].x += o.x, acc[h].y += o.y, acc[h].z += o.z, acc[h].w += o.w;
      }
    }
    __syncthreads();
    if (warp == 1) {
#pragma unroll
      for (int h = 0; h < kH; ++h) red4[h * (kCz / 4) + lane] = acc[h];
    }
    __syncthreads();
    if (warp == 0 && i0 + r < n) {
      float* orow = out + (brow + i) * (kH * (kC + kCz));
#pragma unroll
      for (int h = 0; h < kH; ++h) {
        const float4 o = red4[h * (kCz / 4) + lane];
        reinterpret_cast<float4*>(orow + kH * kC + h * kCz)[lane] = make_float4(acc[h].x + o.x, acc[h].y + o.y, acc[h].z + o.z, acc[h].w + o.w);
      }
    }
  }
  // ---- phase 3b: the value read-out, a thread a (head, channel) for the R rows; the v block is contiguous per key
  if (tid < kH * kC && !(dbg & 16)) {
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    const float* vp = kv + brow * ldkv + kH * kC + tid;
    const float* ap = logit + (tid / kC) * ldn;
    int j = 0;
    for (; j + kVU <= n; j += kVU) {
      float vv[kVU];
#pragma unroll
      for (int u = 0; u < kVU; ++u) vv[u] = vp[(int64_t)(j + u) * ldkv];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int u = 0; u < kVU; ++u) acc[r] += ap[r * kH * ldn + j + u] * vv[u];
    }
    for (; j < n; ++j) {
      const float vv = vp[(int64_t)j * ldkv];
#pragma unroll
      for (int r = 0; r < R; ++r) acc[r] += ap[r * kH * ldn + j] * vv;
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (i0 + r < n) out[(brow + i0 + r) * (kH * (kC + kCz)) + tid] = acc[r];
  }
}

size_t smem_bytes(int rows, int64_t n) {
  const int64_t ldn = n | 1;
  return (size_t)(rows * kH * kC + ((rows * kH * ldn + 3) & ~(int64_t)3) + 4 * kH * kCz) * sizeof(float);
}

template <int R>
void launch(const torch::Tensor& q, const torch::Tensor& kv, const torch::Tensor& z, const torch::Tensor& w, const torch::Tensor& bias, const torch::Tensor& mask, torch::Tensor& out,
            int64_t B, int64_t N, float sc_qk, float sc_b, float inf, int dbg, int max_smem) {
  const size_t smem = smem_bytes(R, N);
  static int last_dev = -1;
  const int dev = z.device().index();
  if (last_dev != dev) {
    cudaFuncSetAttribute(fwd_kernel<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem);
    last_dev = dev;
  }
  dim3 grid((unsigned)((N + R - 1) / R), (unsigned)B);
  fwd_kernel<R><<<grid, kThreads, smem, at::cuda::getCurrentCUDAStream()>>>(q.data_ptr<float>(), (int)q.stride(1), kv.data_ptr<float>(), (int)kv.stride(1), z.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
                                                                          mask.data_ptr<float>(), out.data_ptr<float>(), (int)N, sc_qk, sc_b, inf, dbg);
}

void check(const torch::Tensor& t, int64_t dim, const char* what, bool rows = false) {
  // rows: a slice of a wider [B, N, ...] tensor is fine when the heads / channels inside a token are dense and the tokens are one stride apart
  const bool dense_rows = rows && t.dim() == dim && t.stride(-1) == 1 && (dim == 3 || t.stride(2) == t.size(3)) && t.stride(1) % 4 == 0 && t.stride(0) == t.stride(1) * t.size(1);
  TORCH_CHECK(t.is_cuda() && (t.is_contiguous() || dense_rows) && t.scalar_type() == at::kFloat && t.dim() == dim, "reduced_pair_attention: ", what, " must be a CUDA fp32 tensor of ", dim, " dims (contiguous, or a dense-token slice)");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "reduced_pair_attention: ", what, " must be 16-byte aligned");
}
}  // namespace

// q [B, N, H, C], kv [B, N, 2HC], z [B, N, N, Cz], w [H, Cz], bias [H], mask [B, N] fp32 -> out [B, N, H * (C + Cz)] fp32
torch::Tensor forward(torch::Tensor q, torch::Tensor kv, torch::Tensor z, torch::Tensor w, torch::Tensor bias, torch::Tensor mask, double sc_qk, double sc_b, double inf, int64_t dbg, int64_t rows_req) {
  check(q, 4, "q", true);
  check(kv, 3, "kv", true);
  check(z, 4, "z");
  check(w, 2, "w");
  check(bias, 1, "bias");
  check(mask, 2, "mask");
  const int64_t B = z.size(0), N = z.size(1);
  TORCH_CHECK(z.size(2) == N && z.size(3) == kCz, "reduced_pair_attention: z must be [B, N, N, ", kCz, "]");
  TORCH_CHECK(q.size(0) == B && q.size(1) == N && q.size(2) == kH && q.size(3) == kC, "reduced_pair_attention: q must be [B, N, ", kH, ", ", kC, "]");
  TORCH_CHECK(kv.size(0) == B && kv.size(1) == N && kv.size(2) == 2 * kH * kC, "reduced_pair_attention: kv must be [B, N, ", 2 * kH * kC, "]");
  TORCH_CHECK(w.size(0) == kH && w.size(1) == kCz && bias.size(0) == kH && mask.size(0) == B && mask.size(1) == N, "reduced_pair_attention: w / bias / mask shapes");
  const c10::cuda::CUDAGuard guard(z.device());
  auto out = torch::empty({B, N, kH * (kC + kCz)}, z.options());
  // rows a CTA (the keys' k / v are read once for all of them; a row's arithmetic does not depend on the row count: bit-identical results). Two CTAs share an SM when each fits in half of the device's opt-in shared memory (110 KiB on H100, ~49.5 KiB on sm_86 / sm_120); the choice minimises waves x per-CTA cost,
  // with the measured relative cost of a CTA of 1 / 2 / 4 rows (1 : 1.54 : 2.87): a short grid is one wave of few rows, a long one takes the most rows that fit
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  const size_t max_smem = std::min((size_t)kMaxSmem, (size_t)prop->sharedMemPerBlockOptin);
  const size_t half = std::min((size_t)(110 * 1024), (size_t)prop->sharedMemPerBlockOptin / 2);
  const int64_t sms = prop->multiProcessorCount;
  int rows = 1;
  double best = 1e30;
  for (int r = 1; r <= 4; r *= 2) {
    if (r > 1 && smem_bytes(r, N) > half) break;
    const int64_t ctas = B * ((N + r - 1) / r), slots = 2 * sms;
    const double cost = (double)((ctas + slots - 1) / slots) * (r == 1 ? 1.0 : (r == 2 ? 1.54 : 2.87));
    if (cost < best * 0.999) best = cost, rows = r;
  }
  if ((rows_req == 1 || rows_req == 2 || rows_req == 4) && smem_bytes((int)rows_req, N) <= max_smem) rows = (int)rows_req;  // benchmark override (0 = automatic)
  TORCH_CHECK(smem_bytes(rows, N) <= max_smem, "reduced_pair_attention: N = ", N, " too long for the shared logits");
  const float a = (float)sc_qk, b2 = (float)sc_b, c = (float)inf;
  if (rows == 4) launch<4>(q, kv, z, w, bias, mask, out, B, N, a, b2, c, (int)dbg, (int)max_smem);
  else if (rows == 2) launch<2>(q, kv, z, w, bias, mask, out, B, N, a, b2, c, (int)dbg, (int)max_smem);
  else launch<1>(q, kv, z, w, bias, mask, out, B, N, a, b2, c, (int)dbg, (int)max_smem);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward, pybind11::arg("q"), pybind11::arg("kv"), pybind11::arg("z"), pybind11::arg("w"), pybind11::arg("bias"), pybind11::arg("mask"), pybind11::arg("sc_qk"), pybind11::arg("sc_b"), pybind11::arg("inf"), pybind11::arg("dbg") = 0, pybind11::arg("rows") = 0); }
