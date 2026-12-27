// Test extension of tests/gpu/test_pdl_capture.py: PDL-aware kernels (pre-wait weight loads, trigger) launched through kernels/_pdl.cuh.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "_pdl.cuh"

// y[i] = x[i] * w[i % nw] + 1, after a data-dependent spin (blocks finish at different times: a missing wait is a visible race).
// SKIP_WAIT: the deliberately wrong kernel (no wait): used to show the test can see a race.
template <bool SKIP_WAIT>
__global__ void step_k(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, int nw, int spin) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const float wv = w[i % nw];                       // before the wait: a weight no kernel of the chain writes
  if (!SKIP_WAIT) fjepdl::wait();
  fjepdl::trigger();                                 // after the wait: the next grid may be scheduled now
  long long t0 = clock64();
  while (clock64() - t0 < (long long)spin * (1 + (blockIdx.x & 3))) {}
  if (i < n) y[i] = x[i] * wv + 1.f;
}

// the grids stay alive until `spin` is over for every block: x is the previous step's y
void step(torch::Tensor x, torch::Tensor w, torch::Tensor y, bool pdl, bool bad, int64_t spin) {
  TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && w.is_contiguous(), "contiguous");
  const at::cuda::CUDAGuard guard(x.device());
  const int n = (int)x.numel(), nw = (int)w.numel(), nt = 256;
  const dim3 grid((n + nt - 1) / nt), block(nt);
  const auto st = at::cuda::getCurrentCUDAStream().stream();
  const cudaError_t e = bad ? fjepdl::launch(pdl, step_k<true>, grid, block, 0, st, (const float*)x.data_ptr<float>(), (const float*)w.data_ptr<float>(), y.data_ptr<float>(), n, nw, (int)spin)
                            : fjepdl::launch(pdl, step_k<false>, grid, block, 0, st, (const float*)x.data_ptr<float>(), (const float*)w.data_ptr<float>(), y.data_ptr<float>(), n, nw, (int)spin);
  TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("step", &step, pybind11::arg("x"), pybind11::arg("w"), pybind11::arg("y"), pybind11::arg("pdl"), pybind11::arg("bad") = false,
        pybind11::arg("spin") = 2000);
}
