// opm_bwd_pair.cuh -- dO = (dz / n) . Wo and dWo = (dz / n)^T . O in ONE persistent kernel, d_pair 128; included by opm_epilogue.cu (its bf16 build at that width).
//
// The composition runs opm_dgrad (reads dz, writes dO and dz / n) and opm_dwo (reads dz / n and O, leaves one 0.5 MB fp32 partial per 4 rows of i,
// 64 MB at L 512).  Both are DRAM-bound and share the dz / n tile, which therefore goes to HBM and back only to change kernels.  Here:
//   * a CTA owns one group of 128 (c, e) columns (its 32 KiB of Wo^T stay in shared memory for the whole launch) and one of 16 ranges of i: 128 CTAs,
//     one wave of an H100, at every length;
//   * its work item is 2 i x 64 j = 128 pairs: the dz tile and the O tile of the group arrive by TMA (ring of three slots); dz / n is formed in place and
//     rounded to bf16 exactly as opm_dgrad does;
//   * two wgmma groups read that one tile both ways: MN-major against the O tile for dWo (64 z x 128 (c, e) per warpgroup, fp32, kept in registers
//     across the CTA's whole range) and K-major against Wo^T for dO;
//   * dO overwrites the O tile it no longer needs (the same [c][i][j][e] box) and leaves by TMA; the slot is refilled once that store has read it.
// The dO bits are opm_dgrad's (same operands, same k16 steps); dWo sums the same bf16 products over 16 partials instead of L / 4.
namespace {
namespace bwd_pair {
constexpr int NG = 128, PJ = 64, PI = 2, NPR = PI * PJ, SLOTS = 3, GROUPS = NCH / NG, SPLITS = 16, TH = 256;
constexpr int W_B = NG * 128 * 2, A_B = NPR * 128 * 2, O_B = NPR * NG * 2, STAGE_B = A_B + O_B;
constexpr int BAR_OFF = W_B + SLOTS * STAGE_B, SMEM = 1024 + BAR_OFF + 64;
static_assert(SMEM <= 227 * 1024, "shared memory");

__device__ __forceinline__ void load_4d(const void* map, void* dst, uint64_t* bar, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], [%2];\n"
               :: "r"(csrc_sm90::tma::sa(dst)), "l"(map), "r"(csrc_sm90::tma::sa(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
// the O tile as an MN-major operand: 32-wide (one c) blocks of [128 pairs][32 e], 64-byte swizzle
__device__ __forceinline__ uint64_t desc_o(const void* p) {
  const uint32_t a = csrc_sm90::tma::sa(p);
  return uint64_t((a >> 4) & 0x3fff) | (uint64_t(NPR * 64 / 16) << 16) | (uint64_t(32) << 32) | (uint64_t(2) << 62);
}

__global__ __launch_bounds__(TH, 1) void opm_bwd_pair_kernel(
    const float* __restrict__ NORM, const __nv_bfloat16* __restrict__ WOT, float* __restrict__ PART, float* __restrict__ DBO, int NI, int NJ, int AFTER,
    const __grid_constant__ CUtensorMap DZ_MAP, const __grid_constant__ CUtensorMap O_MAP, const __grid_constant__ CUtensorMap DO_MAP) {
  extern __shared__ char smem_raw[];
  char* smem = smem_raw + ((1024u - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & 1023u)) & 1023u);
  __nv_bfloat16* sW = reinterpret_cast<__nv_bfloat16*>(smem);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + BAR_OFF);
  const int tid = threadIdx.x, lane = tid & 31, wgi = tid >> 7, wl = (tid >> 5) & 3;
  const int g = blockIdx.x, isp = NI / SPLITS, i00 = blockIdx.y * isp, per_row = NJ / PJ, steps = isp / PI * per_row;
  auto a_tile = [&](int s) { return smem + W_B + s * STAGE_B; };
  auto o_tile = [&](int s) { return smem + W_B + s * STAGE_B + A_B; };
  auto load = [&](int t) {                                       // thread 0
    const int s = t % SLOTS, i = i00 + t / per_row * PI, j = t % per_row * PJ;
    csrc_sm90::tma::expect_tx(bars + s, STAGE_B);
    load_4d(&DZ_MAP, a_tile(s), bars + s, 0, j, i, 0);
    load_4d(&O_MAP, o_tile(s), bars + s, 0, j, i, g * (NG / CH));
  };
  if (tid == 0) {
    for (int s = 0; s < SLOTS; ++s) csrc_sm90::tma::bar_init(bars + s, 1);
    csrc_sm90::tma::bar_init_fence();
  }
  __syncthreads();
  if (tid == 0)
    for (int t = 0; t < SLOTS && t < steps; ++t) load(t);
  for (int v = tid; v < NG * 128 / 8; v += TH) {                 // the group's Wo^T: [z block][128 (c, e)][64 z], K-major
    const int n = v >> 4, kc = v & 15;
    *reinterpret_cast<uint4*>(sW + wg::off(kc >> 3, n, kc & 7)) = *reinterpret_cast<const uint4*>(WOT + (size_t)(g * NG + n) * CZ + kc * 8);
  }

  // a thread owns one half (64 z) of one pair's dz row in every tile
  const int row = tid >> 1, half = tid & 1, il = row / PJ, jl = row % PJ;
  const bool bo_mine = half == (g >> 2);                         // group g sums dbo over its sixteen z
  const int bo_c = (g & 3) * 2;
  float bo[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) bo[k] = 0.f;
  float accw[64], acco[64];
  float next = NORM[(size_t)(i00 + il) * NJ + jl];
#pragma unroll 1
  for (int t = 0; t < steps; ++t) {
    const int s = t % SLOTS;
    const float inv = 1.0f / next;
    if (t + 1 < steps) next = NORM[(size_t)(i00 + (t + 1) / per_row * PI + il) * NJ + (t + 1) % per_row * PJ + jl];
    if (tid == 0 && t >= 1 && t + SLOTS - 1 < steps) {            // slot (t - 1) % SLOTS: its dO store has been read out
      csrc_sm90::tma::wait_read<0>();
      load(t + SLOTS - 1);
    }
    csrc_sm90::tma::wait(bars + s, (t / SLOTS) & 1);
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(a_tile(s));
    char* sO = o_tile(s);
    if (bo_mine) {                                                 // the raw dz (AFTER: dz / n, before its rounding)
      const float w = AFTER ? inv : 1.f;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint4 v = *reinterpret_cast<const uint4*>(sA + wg::off(half, row, bo_c + c));
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int u = 0; u < 4; ++u) { const float2 f = __bfloat1622float2(h[u]); bo[c * 8 + u * 2] += f.x * w; bo[c * 8 + u * 2 + 1] += f.y * w; }
      }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      uint4* p = reinterpret_cast<uint4*>(sA + wg::off(half, row, c));
      uint4 v = *p;
      __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
      for (int u = 0; u < 4; ++u) { float2 f = __bfloat1622float2(h[u]); f.x *= inv; f.y *= inv; h[u] = __float22bfloat162_rn(f); }
      *p = v;
    }
    wg::proxy_fence();
    __syncthreads();
    wg::fence();
#pragma unroll
    for (int ks = 0; ks < NPR / 16; ++ks)                         // dWo += (dz / n)^T O
      wg::mma_m64n128k16_mn(wg::desc_mn(sA + wg::off_mn(wgi, ks * 16, 0, NPR), 1), desc_o(sO + ks * 16 * 64), accw, (t | ks) != 0);
    wg::commit();
#pragma unroll
    for (int ks = 0; ks < 128 / 16; ++ks)                         // dO = (dz / n) Wo
      wg::mma_m64n128k16(wg::desc(sA + wg::off(ks >> 2, wgi * 64, (ks & 3) * 2)), wg::desc(sW + wg::off(ks >> 2, 0, (ks & 3) * 2)), acco, ks != 0);
    wg::commit();
    wg::wait();
    __syncthreads();                                               // both warpgroups are done with the O tile
    {
      const int p = wgi * 64 + wl * 16 + (lane >> 2), x = (p >> 1) & 3, lo = (lane & 3) * 4;   // rows p and p + 8 share the 64-byte swizzle phase
#pragma unroll
      for (int nt = 0; nt < NG / 8; ++nt) {
        char* q = sO + (nt >> 2) * (NPR * 64) + p * 64 + (((nt & 3) ^ x) << 4) + lo;
        *reinterpret_cast<__nv_bfloat162*>(q) = __float22bfloat162_rn(make_float2(acco[nt * 4 + 0], acco[nt * 4 + 1]));
        *reinterpret_cast<__nv_bfloat162*>(q + 8 * 64) = __float22bfloat162_rn(make_float2(acco[nt * 4 + 2], acco[nt * 4 + 3]));
      }
    }
    wg::proxy_fence();
    __syncthreads();
    if (tid == 0) {
      tma::store_4d(&DO_MAP, csrc_sm90::tma::sa(sO), 0, t % per_row * PJ, i00 + t / per_row * PI, g * (NG / CH));
      tma::commit();
    }
  }
  if (tid == 0) tma::wait_all();
  {
    float* o0 = PART + (size_t)blockIdx.y * CZ * NCH + (size_t)(wgi * 64 + wl * 16 + (lane >> 2)) * NCH + g * NG + (lane & 3) * 2;
    float* o8 = o0 + (size_t)8 * NCH;
#pragma unroll
    for (int nt = 0; nt < NG / 8; ++nt) {
      *reinterpret_cast<float2*>(o0 + nt * 8) = make_float2(accw[nt * 4 + 0], accw[nt * 4 + 1]);
      *reinterpret_cast<float2*>(o8 + nt * 8) = make_float2(accw[nt * 4 + 2], accw[nt * 4 + 3]);
    }
  }
  float* red = reinterpret_cast<float*>(smem);                     // the Wo tile is dead
  if (bo_mine)
#pragma unroll
    for (int k = 0; k < 4; ++k) *reinterpret_cast<float4*>(red + row * 16 + k * 4) = make_float4(bo[k * 4], bo[k * 4 + 1], bo[k * 4 + 2], bo[k * 4 + 3]);
  __syncthreads();
  if (tid < 16) {
    float sum = 0.f;
    for (int r = 0; r < NPR; ++r) sum += red[r * 16 + tid];
    DBO[(size_t)blockIdx.y * CZ + g * 16 + tid] = sum;
  }
}
}  // namespace bwd_pair
}  // namespace

// {dO [ni * 32, nj * 32] bf16, dWo [d_pair, 1024] fp32, dbo [d_pair] fp32} from dz, the pair divisor, Wo^T [1024, d_pair] and the grouped product O
std::vector<torch::Tensor> opm_bwd_pair(torch::Tensor dz, torch::Tensor norm, torch::Tensor bw, torch::Tensor o, int64_t ni, int64_t nj, int64_t after) {
  using namespace bwd_pair;
  TORCH_CHECK(dz.is_cuda() && dz.scalar_type() == torch::kBFloat16 && dz.is_contiguous() && dz.numel() == ni * nj * CZ, "dz: contiguous bf16 [ni, nj, d_pair]");
  TORCH_CHECK(norm.scalar_type() == torch::kFloat32 && norm.is_contiguous() && norm.numel() == ni * nj, "norm: contiguous fp32 [ni, nj]");
  TORCH_CHECK(bw.scalar_type() == torch::kBFloat16 && bw.is_contiguous() && bw.numel() == CZ * NCH, "bw: Wo transposed, bf16 [1024, d_pair]");
  TORCH_CHECK(o.scalar_type() == torch::kBFloat16 && o.is_contiguous() && o.numel() == ni * nj * NCH, "o: contiguous bf16 [ni * 32, nj * 32]");
  TORCH_CHECK(ni % (SPLITS * PI) == 0 && nj % PJ == 0, "the kernel tiles ", SPLITS * PI, " x ", PJ, " tokens");
  auto dO = torch::empty({ni * CH, nj * CH}, dz.options());
  auto fo = dz.options().dtype(torch::kFloat32);
  auto part = torch::empty({(long)SPLITS, (long)CZ, (long)NCH}, fo), dbo = torch::empty({(long)SPLITS, (long)CZ}, fo);
  auto enc = [&](CUtensorMap* map, void* ptr, std::array<uint64_t, 4> dims, std::array<uint64_t, 3> strides, std::array<uint32_t, 4> box, CUtensorMapSwizzle swz) {
    uint32_t es[4] = {1, 1, 1, 1};
    auto rc = tma_encode()(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, ptr, dims.data(), strides.data(), box.data(), es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "opm_bwd_pair TMA encode: ", (int)rc);
  };
  const uint64_t I = ni, J = nj, M = nj * CH;
  alignas(64) CUtensorMap dz_map{}, o_map{}, do_map{};
  enc(&dz_map, dz.data_ptr(), {64, J, I, CZ / 64}, {CZ * 2, J * CZ * 2, 128}, {64, PJ, PI, CZ / 64}, CU_TENSOR_MAP_SWIZZLE_128B);      // [z block][i][j][64 z]
  enc(&o_map, o.data_ptr(), {CH, J, I, CH}, {CH * 2, CH * M * 2, M * 2}, {CH, PJ, PI, NG / CH}, CU_TENSOR_MAP_SWIZZLE_64B);       // [c][i][j][e]
  enc(&do_map, dO.data_ptr(), {CH, J, I, CH}, {CH * 2, CH * M * 2, M * 2}, {CH, PJ, PI, NG / CH}, CU_TENSOR_MAP_SWIZZLE_64B);
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* bwp = reinterpret_cast<const __nv_bfloat16*>(bw.data_ptr<at::BFloat16>());
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(opm_bwd_pair_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM)); attr = true; }
  opm_bwd_pair_kernel<<<dim3(GROUPS, SPLITS), TH, SMEM, stream>>>(
      norm.data_ptr<float>(), bwp, part.data_ptr<float>(), dbo.data_ptr<float>(), (int)ni, (int)nj, (int)after, dz_map, o_map, do_map);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {dO, reduce_partials(part), reduce_partials(dbo)};
}
