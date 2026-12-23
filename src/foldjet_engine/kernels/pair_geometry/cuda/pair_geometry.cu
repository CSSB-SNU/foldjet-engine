// The geometry features of Genie 3's pair input (modules/pair_geometry.py), hand-written CUDA: ONE source, built per arch by kernels/pair_geometry/cuda/__init__.py.
// Inference only. The statements it replaces are ~110 launches of a microsecond or two each in the captured graph (the frames' gathers / differences / cross products /
// normalisations, the rotation matrix to quaternion with Shepperd's branch, the pairwise quaternion product and the distance bins); here
//   tokens_kernel   per token (b, n): the Frenet frame of the Calpha from its two neighbours (c - left, c - right), masked; its translation; the unit quaternion w >= 0
//   pairs_kernel    per pair (b, i, j): the quaternion of R_j^T R_i (conj(q_j) q_i, w >= 0) and the nearest distance-bin centre of |x_i - x_j|
// The arithmetic is fp32 in the order of the PyTorch statements (F.normalize's max(|v|, 1e-12), the argmax of Shepperd's four candidates, the bin's floor / compare).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

namespace {
__device__ __forceinline__ void normalize3(float& x, float& y, float& z) {
  const float n = fmaxf(sqrtf(x * x + y * y + z * z), 1e-12f);  // F.normalize(dim=-1, eps=1e-12): v / max(|v|, eps)
  x = x / n;
  y = y / n;
  z = z / n;
}

__global__ void tokens_kernel(const float* __restrict__ xl, const int64_t* __restrict__ fc, const int64_t* __restrict__ fl, const int64_t* __restrict__ fr, const float* __restrict__ tmask,
                              float* __restrict__ rots, float* __restrict__ trans, float* __restrict__ quat, int n, int64_t tokens) {
  const int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= tokens) return;
  const int64_t b = t / n;
  const float* xc = xl + (b * n + fc[t]) * 3;
  const float* xlft = xl + (b * n + fl[t]) * 3;
  const float* xrgt = xl + (b * n + fr[t]) * 3;
  const float clx = xc[0] - xlft[0], cly = xc[1] - xlft[1], clz = xc[2] - xlft[2];
  const float crx = xc[0] - xrgt[0], cry = xc[1] - xrgt[1], crz = xc[2] - xrgt[2];
  float tx = clx, ty = cly, tz = clz;
  normalize3(tx, ty, tz);
  float bx = cly * crz - clz * cry, by = clz * crx - clx * crz, bz = clx * cry - cly * crx;  // cross(cl, cr)
  normalize3(bx, by, bz);
  float nx = ty * bz - tz * by, ny = tz * bx - tx * bz, nz = tx * by - ty * bx;  // cross(t, b)
  normalize3(nx, ny, nz);
  const float m = tmask[t];
  // columns [T, B, N]: r[i][0] = T_i ...; masked
  const float r[9] = {tx * m, bx * m, nx * m, ty * m, by * m, ny * m, tz * m, bz * m, nz * m};
#pragma unroll
  for (int k = 0; k < 9; ++k) rots[t * 9 + k] = r[k];
#pragma unroll
  for (int k = 0; k < 3; ++k) trans[t * 3 + k] = xl[t * 3 + k] * m;
  // rot_to_quat (Shepperd's branch on the largest of the four, w >= 0)
  const float m00 = r[0], m01 = r[1], m02 = r[2], m10 = r[3], m11 = r[4], m12 = r[5], m20 = r[6], m21 = r[7], m22 = r[8];
  const float qw = 1.f + m00 + m11 + m22, qx = 1.f + m00 - m11 - m22, qy = 1.f - m00 + m11 - m22, qz = 1.f - m00 - m11 + m22;
  int pick = 0;
  float best = qw;
  if (qx > best) { best = qx; pick = 1; }
  if (qy > best) { best = qy; pick = 2; }
  if (qz > best) { best = qz; pick = 3; }
  float c[4];
  if (pick == 0) { c[0] = qw; c[1] = m21 - m12; c[2] = m02 - m20; c[3] = m10 - m01; }
  else if (pick == 1) { c[0] = m21 - m12; c[1] = qx; c[2] = m01 + m10; c[3] = m02 + m20; }
  else if (pick == 2) { c[0] = m02 - m20; c[1] = m01 + m10; c[2] = qy; c[3] = m12 + m21; }
  else { c[0] = m10 - m01; c[1] = m02 + m20; c[2] = m12 + m21; c[3] = qz; }
  const float nrm = fmaxf(sqrtf(c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3]), 1e-12f);
  float q0 = c[0] / nrm, q1 = c[1] / nrm, q2 = c[2] / nrm, q3 = c[3] / nrm;
  if (q0 < 0.f) { q0 = -q0; q1 = -q1; q2 = -q2; q3 = -q3; }
  quat[t * 4] = q0;
  quat[t * 4 + 1] = q1;
  quat[t * 4 + 2] = q2;
  quat[t * 4 + 3] = q3;
}

__global__ void pairs_kernel(const float* __restrict__ trans, const float* __restrict__ quat, int64_t* __restrict__ bins, float* __restrict__ pq, int n, float lo, float size, int n_bins,
                             int64_t pairs) {
  const int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  const int j = (int)(p % n);
  const int64_t bi = p / n;  // b * n + i
  const int64_t b = bi / n;
  const float* xi = trans + bi * 3;
  const float* xj = trans + (b * n + j) * 3;
  const float dx = xi[0] - xj[0], dy = xi[1] - xj[1], dz = xi[2] - xj[2];
  const float d = sqrtf(1e-10f + ((dx * dx + dy * dy) + dz * dz));
  int below = (int)floorf((d - lo) / size);
  below = min(max(below, 0), n_bins - 2);
  const float c0 = lo + (float)below * size, c1 = lo + (float)(below + 1) * size;
  bins[p] = below + (fabsf(d - c1) < fabsf(d - c0) ? 1 : 0);
  // conj(q_j) q_i, w >= 0
  const float* qi = quat + bi * 4;
  const float* qj = quat + (b * n + j) * 4;
  const float aw = qj[0], ax = -qj[1], ay = -qj[2], az = -qj[3];
  const float bw = qi[0], bx = qi[1], by = qi[2], bz = qi[3];
  float w = aw * bw - ax * bx - ay * by - az * bz;
  float x = aw * bx + ax * bw + ay * bz - az * by;
  float y = aw * by - ax * bz + ay * bw + az * bx;
  float z = aw * bz + ax * by - ay * bx + az * bw;
  if (w < 0.f) { w = -w; x = -x; y = -y; z = -z; }
  reinterpret_cast<float4*>(pq)[p] = make_float4(w, x, y, z);
}

void check(const torch::Tensor& t, at::ScalarType dtype, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dtype, "pair_geometry: ", what, " must be a contiguous CUDA tensor of the expected dtype");
}
}  // namespace

// xl [B, N, 3] fp32, frame_c / frame_l / frame_r [B, N] int64, tmask [B, N] fp32 (0 / 1) -> {rots [B, N, 3, 3], trans [B, N, 3], bins [B, N, N] int64, quat [B, N, N, 4]}
std::vector<torch::Tensor> forward(torch::Tensor xl, torch::Tensor frame_c, torch::Tensor frame_l, torch::Tensor frame_r, torch::Tensor tmask, double lo, double size, int64_t n_bins) {
  check(xl, at::kFloat, "xl");
  check(frame_c, at::kLong, "frame_c");
  check(frame_l, at::kLong, "frame_l");
  check(frame_r, at::kLong, "frame_r");
  check(tmask, at::kFloat, "tmask");
  TORCH_CHECK(xl.dim() == 3 && xl.size(2) == 3, "pair_geometry: xl must be [B, N, 3]");
  const int64_t B = xl.size(0), N = xl.size(1);
  TORCH_CHECK(frame_c.numel() == B * N && frame_l.numel() == B * N && frame_r.numel() == B * N && tmask.numel() == B * N, "pair_geometry: [B, N] index / mask shapes");
  const c10::cuda::CUDAGuard guard(xl.device());
  auto rots = torch::empty({B, N, 3, 3}, xl.options());
  auto trans = torch::empty({B, N, 3}, xl.options());
  auto quat = torch::empty({B, N, 4}, xl.options());
  auto bins = torch::empty({B, N, N}, xl.options().dtype(at::kLong));
  auto pq = torch::empty({B, N, N, 4}, xl.options());
  auto st = at::cuda::getCurrentCUDAStream();
  const int64_t tokens = B * N, pairs = B * N * N;
  tokens_kernel<<<(unsigned)((tokens + 127) / 128), 128, 0, st>>>(xl.data_ptr<float>(), frame_c.data_ptr<int64_t>(), frame_l.data_ptr<int64_t>(), frame_r.data_ptr<int64_t>(), tmask.data_ptr<float>(),
                                                                   rots.data_ptr<float>(), trans.data_ptr<float>(), quat.data_ptr<float>(), (int)N, tokens);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  pairs_kernel<<<(unsigned)((pairs + 255) / 256), 256, 0, st>>>(trans.data_ptr<float>(), quat.data_ptr<float>(), bins.data_ptr<int64_t>(), pq.data_ptr<float>(), (int)N, (float)lo, (float)size, (int)n_bins,
                                                                pairs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {rots, trans, bins, pq};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
