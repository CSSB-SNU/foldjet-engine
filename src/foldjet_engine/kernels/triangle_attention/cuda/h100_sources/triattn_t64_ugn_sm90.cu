// `triattn_t64_ug_sm90.cu` with the forward's LSE buffer (+inf padded rows) taken from a once-filled chunk inside a graph capture (nofill.cuh): no fill launch per call.
// Same kernels, same arithmetic; the source below is included unchanged.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include "sm90.cuh"
#include "nofill.cuh"
#define full(...) nf_full(__VA_ARGS__)
#include "triattn_t64_ug_sm90.cu"
