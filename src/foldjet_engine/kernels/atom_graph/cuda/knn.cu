// K nearest atoms of every atom within its own sample, bonded atoms first (distance -1), padding last (distance inf).
// One thread per query atom keeping the K best in a max-heap (nothing of size P x P exists: cdist + topk materialise B x P x P distances
// and a flag matrix). The candidates are read through shared-memory tiles of 128 atoms that the whole block shares, and the tiles are
// visited from the block's own position outwards (own, +1, -1, +2, -2, ...): atoms that are close in the sequence are close in space, so the
// heap holds nearly its final content after a few tiles and the rest of the scan almost never inserts (no divergent heap work).
// The set of neighbours is the exact K nearest in any order of visiting (ties at the K-th distance excepted); the order inside the output
// is the heap's: the consumers are permutation invariant over the neighbours.
#include <ATen/ATen.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace {
constexpr int MAX_K = 64;
constexpr int TILE = 128;

// Axis-aligned box of every tile of TILE consecutive atoms (padding excluded): a lower bound of the distance to anything inside the tile.
__global__ void __launch_bounds__(TILE) tile_box_kernel(const float* __restrict__ x, float* __restrict__ box, int P) {
    __shared__ float red[6][TILE / 32];
    const int64_t base = static_cast<int64_t>(blockIdx.y) * P;
    const int cand = blockIdx.x * TILE + threadIdx.x;
    float v[6] = {INFINITY, INFINITY, INFINITY, -INFINITY, -INFINITY, -INFINITY};
    if (cand < P) {
        for (int c = 0; c < 3; ++c) { v[c] = x[(base + cand) * 3 + c]; v[3 + c] = v[c]; }
    }
    for (int c = 0; c < 6; ++c) {
        float r = v[c];
        for (int o = 16; o > 0; o >>= 1) {
            const float t = __shfl_xor_sync(0xffffffffu, r, o);
            r = c < 3 ? fminf(r, t) : fmaxf(r, t);
        }
        if ((threadIdx.x & 31) == 0) red[c][threadIdx.x >> 5] = r;
    }
    __syncthreads();
    if (threadIdx.x < 6) {
        float r = red[threadIdx.x][0];
        for (int w = 1; w < TILE / 32; ++w) r = threadIdx.x < 3 ? fminf(r, red[threadIdx.x][w]) : fmaxf(r, red[threadIdx.x][w]);
        box[(static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * 6 + threadIdx.x] = r;
    }
}

__global__ void __launch_bounds__(TILE) knn_kernel(const float* __restrict__ x, const float* __restrict__ box, const bool* __restrict__ amask, const int64_t* __restrict__ bonded,
                                                   int64_t* __restrict__ idx, bool* __restrict__ valid, int P, int K, int M) {
    __shared__ float4 tile[TILE];
    const int64_t base = static_cast<int64_t>(blockIdx.y) * P;
    const int qtile = blockIdx.x, ntiles = (P + TILE - 1) / TILE;
    const int local = qtile * TILE + threadIdx.x;
    const bool in_range = local < P;
    const int64_t atom = base + (in_range ? local : P - 1);  // out-of-range threads shadow the last atom and write nothing
    float dist[MAX_K];
    int who[MAX_K];
    for (int s = 0; s < K; ++s) { dist[s] = INFINITY; who[s] = 0; }
    const float px = x[atom * 3], py = x[atom * 3 + 1], pz = x[atom * 3 + 2];
    const int64_t* mine = bonded + atom * M;

    auto push = [&](float d, int j) {  // replace the worst (root) and sift down
        int at = 0;
        while (true) {
            int child = 2 * at + 1;
            if (child >= K) break;
            if (child + 1 < K && dist[child + 1] > dist[child]) ++child;
            if (dist[child] <= d) break;
            dist[at] = dist[child]; who[at] = who[child]; at = child;
        }
        dist[at] = d; who[at] = j;
    };

    for (int m = 0; m < M; ++m) {
        const int64_t j = mine[m];
        if (j < 0) continue;
        bool seen = false;
        for (int e = 0; e < m; ++e) seen |= mine[e] == j;
        if (!seen) push(-1.0f, static_cast<int>(j));
    }
    float worst = dist[0];

    for (int step = 0; step < 2 * ntiles; ++step) {
        const int t = qtile + ((step & 1) ? -((step + 1) >> 1) : (step >> 1));
        if (t < 0 || t >= ntiles) continue;  // uniform over the block
        {   // lower bound of the distance to the tile's box: when no thread of the block can still insert from it, skip the tile
            const float* b = box + (static_cast<int64_t>(blockIdx.y) * ntiles + t) * 6;
            const float ex = fmaxf(fmaxf(b[0] - px, px - b[3]), 0.f), ey = fmaxf(fmaxf(b[1] - py, py - b[4]), 0.f), ez = fmaxf(fmaxf(b[2] - pz, pz - b[5]), 0.f);
            const float lb = (ex * ex + ey * ey + ez * ez) * 0.99999f;
            if (!__syncthreads_or(lb < worst)) continue;
        }
        const int cand = t * TILE + threadIdx.x;
        __syncthreads();
        if (cand < P) {
            const int64_t at = base + cand;
            tile[threadIdx.x] = make_float4(x[at * 3], x[at * 3 + 1], x[at * 3 + 2], amask[at] ? 1.0f : 0.0f);
        } else {
            tile[threadIdx.x] = make_float4(0.f, 0.f, 0.f, 0.0f);
        }
        __syncthreads();
        const int tail = min(TILE, P - t * TILE);
        for (int jj = 0; jj < tail; ++jj) {
            const float4 c = tile[jj];
            if (c.w == 0.0f) continue;
            const float dx = c.x - px, dy = c.y - py, dz = c.z - pz;
            const float d = dx * dx + dy * dy + dz * dz;
            if (d < worst) {
                const int j = t * TILE + jj;
                bool is_bonded = false;
                for (int m = 0; m < M; ++m) is_bonded |= mine[m] == j;
                if (!is_bonded) { push(d, j); worst = dist[0]; }
            }
        }
    }
    if (!in_range) return;
    const bool alive = amask[atom];
    for (int s = 0; s < K; ++s) {
        idx[atom * K + s] = who[s];
        valid[atom * K + s] = alive && dist[s] < INFINITY;
    }
}

std::vector<at::Tensor> knn(const at::Tensor& x, const at::Tensor& amask, const at::Tensor& bonded, int64_t K) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() == 3 && x.size(2) == 3 && x.is_contiguous(), "x: float [B, P, 3]");
    TORCH_CHECK(amask.scalar_type() == at::kBool && amask.is_contiguous() && amask.numel() * 3 == x.numel(), "amask: bool [B, P]");
    TORCH_CHECK(bonded.scalar_type() == at::kLong && bonded.is_contiguous() && bonded.dim() == 3, "bonded: int64 [B, P, M]");
    const int64_t B = x.size(0), P = x.size(1), M = bonded.size(2);
    TORCH_CHECK(K > 0 && K <= MAX_K && K <= P, "K out of range");
    auto idx = at::empty({B, P, K}, bonded.options());
    auto valid = at::empty({B, P, K}, amask.options());
    const dim3 grid(static_cast<unsigned>((P + TILE - 1) / TILE), static_cast<unsigned>(B));
    auto box = at::empty({B, (P + TILE - 1) / TILE, 6}, x.options());
    tile_box_kernel<<<grid, TILE, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), box.data_ptr<float>(), static_cast<int>(P));
    knn_kernel<<<grid, TILE, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), box.data_ptr<float>(), amask.data_ptr<bool>(), bonded.data_ptr<int64_t>(), idx.data_ptr<int64_t>(), valid.data_ptr<bool>(),
        static_cast<int>(P), static_cast<int>(K), static_cast<int>(M));
    return {idx, valid};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("knn", &knn); }
