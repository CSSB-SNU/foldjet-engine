// Elementwise parts of the ESM3 trunk block (EvolutionaryScale ESM3 open small; re-implemented, see licenses/THIRD_PARTY_NOTICES.md):
//   rotary_qk : the rotary embedding of the query and the key (half-split layout) in one launch, in the order and rounding of the unfused torch ops
//   swiglu    : silu(gate) * up of the SwiGLU feed-forward in one launch, silu rounded to bf16 first (as torch's bf16 silu), then the product rounded
// Both reproduce the torch statements bit for bit: the separate fp32 multiplies / add of the rotary use the round-to-nearest intrinsics (no FMA
// contraction), the silu is x / (1 + expf(-x)) in fp32 as torch's kernel.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

__device__ __forceinline__ float bf(const __nv_bfloat16 v) { return __bfloat162float(v); }

// q / k: [B, L, H * D] bf16 inputs (last dim contiguous, row stride q_rs / k_rs: a column block of a packed projection is fine); out: [B, L, H, D]. cos / sin [L, D] fp32. One thread = the pair (i, i + D/2) of
// a head, for q and k (blockIdx.y).
__global__ void rotary_k(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, long q_rs, long k_rs, __nv_bfloat16* __restrict__ qo,
                         __nv_bfloat16* __restrict__ ko, const float* __restrict__ cs, const float* __restrict__ sn, long total_pairs, int L, int H,
                         int D) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total_pairs) return;
  const int half = D >> 1;
  const int i = (int)(t % half);
  const long hrow = t / half;  // (b * L + l) * H + h
  const long row = hrow / H;   // b * L + l
  const int l = (int)(row % L);
  const __nv_bfloat16* x = blockIdx.y == 0 ? q : k;
  __nv_bfloat16* o = blockIdx.y == 0 ? qo : ko;
  const long base = hrow * D;
  const long in = row * (blockIdx.y == 0 ? q_rs : k_rs) + (hrow % H) * D;
  const float x1 = bf(x[in + i]), x2 = bf(x[in + half + i]);
  const float c1 = cs[(long)l * D + i], c2 = cs[(long)l * D + half + i];
  const float s1 = sn[(long)l * D + i], s2 = sn[(long)l * D + half + i];
  // out = x * cos + rotated * sin, rotated = (-x2, x1)
  const float o1 = __fadd_rn(__fmul_rn(x1, c1), __fmul_rn(-x2, s1));
  const float o2 = __fadd_rn(__fmul_rn(x2, c2), __fmul_rn(x1, s2));
  o[base + i] = __float2bfloat16_rn(o1);
  o[base + half + i] = __float2bfloat16_rn(o2);
}

// The same, eight consecutive i per thread with 16-byte accesses (D / 2 a multiple of 8, 16-byte aligned rows).
__global__ void rotary8_k(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, long q_rs, long k_rs, __nv_bfloat16* __restrict__ qo,
                          __nv_bfloat16* __restrict__ ko, const float* __restrict__ cs, const float* __restrict__ sn, long total_groups, int L, int H,
                          int D) {
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total_groups) return;
  const int half = D >> 1, gpr = half >> 3;
  const int i0 = (int)(t % gpr) << 3;
  const long hrow = t / gpr;
  const long row = hrow / H;
  const int l = (int)(row % L);
  const __nv_bfloat16* x = blockIdx.y == 0 ? q : k;
  __nv_bfloat16* o = blockIdx.y == 0 ? qo : ko;
  const long base = hrow * D;
  const long in = row * (blockIdx.y == 0 ? q_rs : k_rs) + (hrow % H) * D;
  const uint4 ua = *reinterpret_cast<const uint4*>(x + in + i0), ub = *reinterpret_cast<const uint4*>(x + in + half + i0);
  const __nv_bfloat16* xa = reinterpret_cast<const __nv_bfloat16*>(&ua);
  const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&ub);
  const float4* c = reinterpret_cast<const float4*>(cs + (long)l * D);
  const float4* s = reinterpret_cast<const float4*>(sn + (long)l * D);
  const int a = i0 >> 2, b = (half + i0) >> 2;
  float c1[8], c2[8], s1[8], s2[8];
  *reinterpret_cast<float4*>(c1) = c[a]; *reinterpret_cast<float4*>(c1 + 4) = c[a + 1];
  *reinterpret_cast<float4*>(c2) = c[b]; *reinterpret_cast<float4*>(c2 + 4) = c[b + 1];
  *reinterpret_cast<float4*>(s1) = s[a]; *reinterpret_cast<float4*>(s1 + 4) = s[a + 1];
  *reinterpret_cast<float4*>(s2) = s[b]; *reinterpret_cast<float4*>(s2 + 4) = s[b + 1];
  uint4 ra, rb;
  __nv_bfloat16* oa = reinterpret_cast<__nv_bfloat16*>(&ra);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&rb);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float x1 = bf(xa[j]), x2 = bf(xb[j]);
    oa[j] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c1[j]), __fmul_rn(-x2, s1[j])));
    ob[j] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x2, c2[j]), __fmul_rn(x1, s2[j])));
  }
  *reinterpret_cast<uint4*>(o + base + i0) = ra;
  *reinterpret_cast<uint4*>(o + base + half + i0) = rb;
}

// x [M, 2 * H] bf16 (gate | up) -> y [M, H] bf16. Eight elements per thread (H % 8 == 0).
__global__ void swiglu_k(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, long m, int h) {
  const int per_row = h >> 3;
  const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= m * per_row) return;
  const long row = t / per_row;
  const int c = (int)(t % per_row) << 3;
  const uint4 g = *reinterpret_cast<const uint4*>(x + row * 2 * h + c);
  const uint4 u = *reinterpret_cast<const uint4*>(x + row * 2 * h + h + c);
  const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g);
  const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u);
  uint4 r;
  __nv_bfloat16* rp = reinterpret_cast<__nv_bfloat16*>(&r);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a = bf(gp[j]);
    const float s = __fdiv_rn(a, __fadd_rn(1.0f, expf(-a)));
    const float sb = bf(__float2bfloat16_rn(s));
    rp[j] = __float2bfloat16_rn(__fmul_rn(sb, bf(up[j])));
  }
  *reinterpret_cast<uint4*>(y + row * h + c) = r;
}

}  // namespace

// q, k [B, L, H * D] bf16 contiguous; cos, sin [L, D] fp32 contiguous -> (q, k) rotated, [B, L, H, D] bf16.
std::vector<at::Tensor> rotary_qk(at::Tensor q, at::Tensor k, at::Tensor cos, at::Tensor sin, int64_t heads) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16, "q, k: bf16 CUDA");
  TORCH_CHECK(q.dim() == 3 && q.sizes() == k.sizes() && q.stride(2) == 1 && k.stride(2) == 1 && q.stride(0) == q.size(1) * q.stride(1) && k.stride(0) == k.size(1) * k.stride(1), "q, k: [B, L, H * D], last dim contiguous, rows evenly strided");
  TORCH_CHECK(cos.scalar_type() == at::kFloat && sin.scalar_type() == at::kFloat && cos.is_contiguous() && sin.is_contiguous() && cos.dim() == 2 &&
                  cos.sizes() == sin.sizes(),
              "cos, sin: contiguous fp32 [L, D]");
  const int64_t B = q.size(0), L = q.size(1), D = cos.size(1);
  TORCH_CHECK(cos.size(0) >= L && D % 2 == 0 && q.size(2) == heads * D, "tables [>= L, D] and q [B, L, H * D]");
  TORCH_CHECK(cos.size(0) == L, "tables have exactly L rows");
  const c10::cuda::CUDAGuard guard(q.device());
  at::Tensor qo = at::empty({B, L, heads, D}, q.options()), ko = at::empty({B, L, heads, D}, q.options());
  const long pairs = B * L * heads * (D / 2);
  const int threads = 256;
  const bool vec = (D / 2) % 8 == 0 && q.stride(1) % 8 == 0 && k.stride(1) % 8 == 0 && (uintptr_t)q.data_ptr() % 16 == 0 && (uintptr_t)k.data_ptr() % 16 == 0 &&
                   (uintptr_t)cos.data_ptr() % 16 == 0 && (uintptr_t)sin.data_ptr() % 16 == 0;
  if (vec) {
    const long groups = pairs / 8;
    dim3 vgrid((groups + threads - 1) / threads, 2);
    rotary8_k<<<vgrid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), (long)q.stride(1), (long)k.stride(1),
        reinterpret_cast<__nv_bfloat16*>(qo.data_ptr()), reinterpret_cast<__nv_bfloat16*>(ko.data_ptr()), cos.data_ptr<float>(), sin.data_ptr<float>(), groups,
        (int)L, (int)heads, (int)D);
    return {qo, ko};
  }
  dim3 grid((pairs + threads - 1) / threads, 2);
  rotary_k<<<grid, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), (long)q.stride(1), (long)k.stride(1),
      reinterpret_cast<__nv_bfloat16*>(qo.data_ptr()), reinterpret_cast<__nv_bfloat16*>(ko.data_ptr()), cos.data_ptr<float>(), sin.data_ptr<float>(), pairs,
      (int)L, (int)heads, (int)D);
  return {qo, ko};
}

// x [M, 2 * H] bf16 contiguous (gate | up) -> silu(gate) * up [M, H] bf16.
at::Tensor swiglu(at::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2, "x: contiguous bf16 [M, 2 * H]");
  const int64_t m = x.size(0), h = x.size(1) / 2;
  TORCH_CHECK(x.size(1) % 16 == 0, "2 * H must be a multiple of 16");
  const c10::cuda::CUDAGuard guard(x.device());
  at::Tensor y = at::empty({m, h}, x.options());
  const long work = m * (h / 8);
  const int threads = 256;
  swiglu_k<<<(work + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                                                                              reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), m, (int)h);
  return y;
}


// ---------------------------------------------------------------------------------------------------------------------------------------
// Geometric attention core of ESM3 (``GeometricReasoning``): per head h and query i, over the keys j of the same design
//   w_ij = rw_h * (qr_i . kr_j) / sqrt(3)  -  dw_h * |qd_i - kd_j| / sqrt(3)       (masked keys: -FLT_MAX)
//   out_i = softmax_j(w_ij) @ value_j                                               ([3] per head)
// in fp32, one online-softmax pass: one warp per query, the keys of the (design, head) in shared memory, lanes over keys, a warp merge at the end.
// Replaces the fp32 [B, n, L, L] score tensors (delta, squares, sqrt, rotation, weight, masked_fill, softmax, bmm) of the unfused path.
struct Strides { long b, l, v; };  // element strides of a [B, L, V, 3] tensor with a contiguous last dim

constexpr int kWarps = 4;
constexpr float kInvSqrt3 = 0.57735026918962576f;

__global__ void geom_k(const float* __restrict__ qd, const float* __restrict__ kd, const float* __restrict__ qr, const float* __restrict__ kr,
                       const float* __restrict__ val, Strides s_qd, Strides s_kd, Strides s_qr, Strides s_kr, Strides s_val,
                       const float* __restrict__ rot_w, const float* __restrict__ dist_w, const bool* __restrict__ valid, float* __restrict__ out, int L,
                       int V, int queries_per_block) {
  extern __shared__ float sm[];
  float* skd = sm;           // [3][L]
  float* skr = sm + 3 * L;   // [3][L]
  float* sv = sm + 6 * L;    // [3][L]
  float* sm_ok = sm + 9 * L; // [L] (1 valid, 0 masked)
  const int h = blockIdx.y, b = blockIdx.z;
  for (int j = threadIdx.x; j < L; j += blockDim.x) {
    const long ik = b * s_kd.b + j * s_kd.l + h * s_kd.v, ir = b * s_kr.b + j * s_kr.l + h * s_kr.v, iv = b * s_val.b + j * s_val.l + h * s_val.v;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      skd[c * L + j] = kd[ik + c];
      skr[c * L + j] = kr[ir + c];
      sv[c * L + j] = val[iv + c];
    }
    sm_ok[j] = valid[(long)b * L + j] ? 1.f : 0.f;
  }
  __syncthreads();
  const float rw = rot_w[h] * kInvSqrt3, dw = dist_w[h] * kInvSqrt3;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q0 = blockIdx.x * queries_per_block;
  for (int i = q0 + warp; i < min(q0 + queries_per_block, L); i += kWarps) {
    const long iq = b * s_qd.b + i * s_qd.l + h * s_qd.v, ir = b * s_qr.b + i * s_qr.l + h * s_qr.v;
    const float qd0 = qd[iq], qd1 = qd[iq + 1], qd2 = qd[iq + 2];
    const float qr0 = qr[ir], qr1 = qr[ir + 1], qr2 = qr[ir + 2];
    float m = -INFINITY, den = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f;
    for (int j = lane; j < L; j += 32) {
      const float dx = qd0 - skd[j], dy = qd1 - skd[L + j], dz = qd2 - skd[2 * L + j];
      const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
      const float rot = qr0 * skr[j] + qr1 * skr[L + j] + qr2 * skr[2 * L + j];
      float w = rot * rw - dist * dw;
      if (sm_ok[j] == 0.f) w = -3.402823466e38f;
      const float nm = fmaxf(m, w);
      const float sc = expf(m - nm);  // m = -inf on the first key: expf(-inf) = 0
      const float p = expf(w - nm);
      den = den * sc + p;
      a0 = a0 * sc + p * sv[j];
      a1 = a1 * sc + p * sv[L + j];
      a2 = a2 * sc + p * sv[2 * L + j];
      m = nm;
    }
    float mm = m;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, o));
    const float sc = (m == -INFINITY) ? 0.f : expf(m - mm);
    den *= sc; a0 *= sc; a1 *= sc; a2 *= sc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      den += __shfl_xor_sync(0xffffffffu, den, o);
      a0 += __shfl_xor_sync(0xffffffffu, a0, o);
      a1 += __shfl_xor_sync(0xffffffffu, a1, o);
      a2 += __shfl_xor_sync(0xffffffffu, a2, o);
    }
    if (lane == 0) {
      const long io = (((long)b * L + i) * V + h) * 3;
      const float inv = 1.f / den;
      out[io] = a0 * inv; out[io + 1] = a1 * inv; out[io + 2] = a2 * inv;
    }
  }
}

static Strides strides_of(const at::Tensor& t) { return Strides{t.stride(0), t.stride(1), t.stride(2)}; }
static void check_geom(const at::Tensor& t, const char* name, long B, long L, long V) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.dim() == 4 && t.size(0) == B && t.size(1) == L && t.size(2) == V && t.size(3) == 3 &&
                  t.stride(3) == 1,
              name, ": fp32 CUDA [B, L, V, 3] with a contiguous last dim");
}

// qd, kd, qr, kr, val [B, L, V, 3] fp32; rot_w, dist_w [V] fp32 (softplus already applied); valid [B, L] bool -> out [B, L, V, 3] fp32.
at::Tensor geometric_attention(at::Tensor qd, at::Tensor kd, at::Tensor qr, at::Tensor kr, at::Tensor val, at::Tensor rot_w, at::Tensor dist_w, at::Tensor valid) {
  const long B = qd.size(0), L = qd.size(1), V = qd.size(2);
  check_geom(qd, "qd", B, L, V); check_geom(kd, "kd", B, L, V); check_geom(qr, "qr", B, L, V); check_geom(kr, "kr", B, L, V); check_geom(val, "val", B, L, V);
  TORCH_CHECK(rot_w.scalar_type() == at::kFloat && dist_w.scalar_type() == at::kFloat && rot_w.is_contiguous() && dist_w.is_contiguous() && rot_w.numel() == V &&
                  dist_w.numel() == V, "rot_w, dist_w: contiguous fp32 [V]");
  TORCH_CHECK(valid.scalar_type() == at::kBool && valid.is_contiguous() && valid.dim() == 2 && valid.size(0) == B && valid.size(1) == L, "valid: contiguous bool [B, L]");
  const size_t smem = (size_t)10 * L * sizeof(float);
  TORCH_CHECK(smem <= 48 * 1024, "L too long for the shared-memory keys (L <= 1228)");
  const c10::cuda::CUDAGuard guard(qd.device());
  at::Tensor out = at::empty({B, L, V, 3}, qd.options());
  const int qpb = 16;
  dim3 grid((L + qpb - 1) / qpb, V, B);
  geom_k<<<grid, kWarps * 32, smem, at::cuda::getCurrentCUDAStream()>>>(qd.data_ptr<float>(), kd.data_ptr<float>(), qr.data_ptr<float>(), kr.data_ptr<float>(),
                                                                        val.data_ptr<float>(), strides_of(qd), strides_of(kd), strides_of(qr), strides_of(kr),
                                                                        strides_of(val), rot_w.data_ptr<float>(), dist_w.data_ptr<float>(), valid.data_ptr<bool>(),
                                                                        out.data_ptr<float>(), (int)L, (int)V, qpb);
  return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rotary_qk", &rotary_qk, "rotary embedding of q and k in one launch", py::arg("q"), py::arg("k"), py::arg("cos"), py::arg("sin"), py::arg("heads"));
  m.def("swiglu", &swiglu, "silu(gate) * up in one launch", py::arg("x"));
  m.def("geometric_attention", &geometric_attention, "ESM3 geometric attention core, one launch", py::arg("qd"), py::arg("kd"), py::arg("qr"), py::arg("kr"), py::arg("val"), py::arg("rot_w"), py::arg("dist_w"), py::arg("valid"));
}
