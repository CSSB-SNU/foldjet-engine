// heads.cu -- RFD4-Proteina output heads and training losses, H100.
//
// Heads: upstream runs three Sequential(RMSNorm(w_k), Linear(W_k)) on the trunk output s (local latents, CA, sequence logits): three
// RMSNorms (inductor kernels) and three GEMMs. Here: r = rsqrt(mean(s^2) + eps) and xh = bf16(s r) once (k_rms_rows), the folded
// weight W' = [W_k diag(w_k)] in bf16 (k_fold), one GEMM Y = xh W'^T. Backward: dY packed (k_pack_dy), dW' = dY^T xh (GEMM),
// dW_k = dW' diag(w_k) and dw_k = colsum(dW' * W_k) (k_unfold, into .grad), dxh = dY W' (GEMM, without the detached sequence head),
// ds = r (dxh - xhat mean(dxh xhat)) (k_rms_bwd).
// Losses (upstream ProductSpaceFlowMatcher.compute_loss, output parameterization v): one block per example (k_token_losses) for the
// two flow-matching losses, the signed-volume loss and the sequence cross entropy; a warp per query row for the insertion cross
// entropy (k_insertion) and one block for its per-example / batch sums (k_ins_finish). The forward also writes what the backward
// needs: the flow-matching / signed-volume gradients per unit loss (fp32), the log-sum-exp per row and the per-row factor of the
// sequence loss; the backward (k_tok_bwd, k_ins_bwd) scales them by the incoming per-example loss gradients.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;
#define DEVI __device__ __forceinline__

DEVI float bf(const bf16* p, long i) { return __bfloat162float(p[i]); }
DEVI long ldi(const void* p, int code, long i) {
  switch (code) {
    case 0: return (long)reinterpret_cast<const uint8_t*>(p)[i];
    case 1: return (long)reinterpret_cast<const int*>(p)[i];
    case 2: return (long)reinterpret_cast<const long long*>(p)[i];
    case 6: return (long)reinterpret_cast<const int16_t*>(p)[i];
    default: return (long)reinterpret_cast<const int8_t*>(p)[i];
  }
}
static int code_of(const at::Tensor& t) {
  switch (t.scalar_type()) {
    case at::kBool: case at::kByte: return 0;
    case at::kInt: return 1;
    case at::kLong: return 2;
    case at::kShort: return 6;
    case at::kChar: return 7;
    default: TORCH_CHECK(false, "integer tensor expected, got ", t.scalar_type()); return -1;
  }
}

template <int NT>
DEVI float block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NT / 32; i++) t += red[i];
    red[NT / 32] = t;
  }
  __syncthreads();
  return red[NT / 32];
}

// ---------------------------------------------------------------- heads

// block per row, 128 threads; D % 8 == 0
__global__ void __launch_bounds__(128) k_rms_rows(const bf16* __restrict__ s, int D, float eps, float* __restrict__ r,
                                                  bf16* __restrict__ xh) {
  __shared__ float red[8];
  const long row = blockIdx.x;
  const bf16* x = s + row * D;
  float acc = 0.f;
  for (int c = threadIdx.x; c < D; c += 128) { const float v = bf(x, c); acc += v * v; }
  const float rr = rsqrtf(block_sum<128>(acc, red) / D + eps);
  if (threadIdx.x == 0) r[row] = rr;
  for (int c = threadIdx.x; c < D; c += 128) xh[row * D + c] = __float2bfloat16_rn(bf(x, c) * rr);
}

struct Heads {
  const float* W[4];  // [O_k, D]
  const float* w[4];  // [D]
  int off[5];         // row offsets in the folded weight; off[nh] = total rows
  int nh;
};

// W' [Op, D] bf16: row o of head k = W_k[o - off_k] * w_k; rows past the heads: 0
__global__ void k_fold(Heads Hd, int D, int Op, bf16* __restrict__ out) {
  const long total = (long)Op * D;
  for (long t = (long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (long)gridDim.x * blockDim.x) {
    const int o = (int)(t / D), c = (int)(t - (long)o * D);
    float v = 0.f;
    for (int k = 0; k < Hd.nh; k++)
      if (o >= Hd.off[k] && o < Hd.off[k + 1]) v = Hd.W[k][(long)(o - Hd.off[k]) * D + c] * Hd.w[k][c];
    out[t] = __float2bfloat16_rn(v);
  }
}

struct DyIn {
  const bf16* p[4];  // per head: [R, O_k] with row stride st (nullptr: zeros)
  long st[4];
  int off[5];
  int nh;
};

// dY [R, Op] bf16 from the heads' output gradients; block per row
__global__ void k_pack_dy(DyIn I, int Op, bf16* __restrict__ out) {
  const long row = blockIdx.x;
  for (int o = threadIdx.x; o < Op; o += blockDim.x) {
    bf16 v = __float2bfloat16_rn(0.f);
    for (int k = 0; k < I.nh; k++)
      if (o >= I.off[k] && o < I.off[k + 1] && I.p[k] != nullptr) v = I.p[k][row * I.st[k] + (o - I.off[k])];
    out[row * Op + o] = v;
  }
}

struct Unfold {
  const float* W[4];
  const float* w[4];
  float* dW[4];  // [O_k, D]
  float* dw[4];  // [D]
  int accW[4], accw[4];
  int off[5];
  int nh;
};

// thread per column c: dW_k[o, c] = dW'[o, c] w_k[c], dw_k[c] = sum_o dW'[o, c] W_k[o, c]
__global__ void k_unfold(const float* __restrict__ dWp, int D, Unfold U) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= D) return;
  for (int k = 0; k < U.nh; k++) {
    const float wk = U.w[k][c];
    float s = 0.f;
    for (int o = U.off[k]; o < U.off[k + 1]; o++) {
      const float g = dWp[(long)o * D + c];
      const long i = (long)(o - U.off[k]) * D + c;
      s += g * U.W[k][i];
      U.dW[k][i] = U.accW[k] ? U.dW[k][i] + g * wk : g * wk;
    }
    U.dw[k][c] = U.accw[k] ? U.dw[k][c] + s : s;
  }
}

// ds = r (dxh - xhat mean(dxh xhat)), xhat = s r (fp32); block per row
__global__ void __launch_bounds__(128) k_rms_bwd(const bf16* __restrict__ dxh, const bf16* __restrict__ s, const float* __restrict__ r,
                                                 int D, bf16* __restrict__ ds) {
  __shared__ float red[8];
  const long row = blockIdx.x;
  const float rr = r[row];
  float acc = 0.f;
  for (int c = threadIdx.x; c < D; c += 128) acc += bf(dxh, row * D + c) * bf(s, row * D + c) * rr;
  const float m = block_sum<128>(acc, red) / D;
  for (int c = threadIdx.x; c < D; c += 128) {
    const float xhat = bf(s, row * D + c) * rr;
    ds[row * D + c] = __float2bfloat16_rn(rr * (bf(dxh, row * D + c) - xhat * m));
  }
}

// ---------------------------------------------------------------- losses

struct Tok {
  int B, n, dl, C;
  const bf16 *vca, *vll, *logit;  // [B n, 3] / [B n, dl] / [B n, C], row strides below
  long sca, sll, slog;
  const float *xt_ca, *x1_ca, *xt_ll, *x1_ll;  // [B, n, 3] / [B, n, dl]
  const float *t_ca, *t_ll;  // [B]
  const uint8_t *pad, *icc, *sll_ok, *res;  // [B, n] bool
  const float* lw;  // [B, n] or nullptr
  const void* target; int tcode;  // residue_type [B, n]
  const void* seqc; int scode; long mask_tok;  // the sequence condition [B, n] (nullptr: none)
  int seq_on, seq_t_ll; float tmin, tmax, seq_w;
  const long long* tet;  // [B, n, 4] or nullptr
  float sv_w;
  // outputs
  float *l_ca, *l_ll, *l_seq, *l_seq_ce, *l_seq_acc, *l_sv;  // [B]
  float *g_ca, *g_sv, *g_ll;  // [B, n, 3] / [B, n, 3] / [B, n, dl]: d(loss_b) / d(v)
  float *lse, *fseq;  // [B n]
};

#define TNT 256
__global__ void __launch_bounds__(TNT) k_token_losses(Tok P) {
  extern __shared__ float sm[];  // n * 3 predicted CA, n supervision flags (signed volume)
  __shared__ float red[TNT / 32 + 1];
  const int b = blockIdx.x, n = P.n, dl = P.dl;
  const long base = (long)b * n;
  float* pca = sm;
  float* svm = sm + 3 * n;
  // counts
  float c_ca = 0.f, c_ll = 0.f, c_seq = 0.f;
  for (int i = threadIdx.x; i < n; i += TNT) {
    const long r = base + i;
    const bool emit = P.pad[r] && !P.icc[r];
    const bool sup_ca = emit && P.res[r], sup_ll = sup_ca && P.sll_ok[r];
    c_ca += sup_ca; c_ll += sup_ll;
    const bool cond = P.seqc != nullptr && ldi(P.seqc, P.scode, r) != P.mask_tok;
    c_seq += sup_ll && !cond;
  }
  const float n_ca = fmaxf(block_sum<TNT>(c_ca, red), 1.f);
  const float n_ll = fmaxf(block_sum<TNT>(c_ll, red), 1.f);
  const float nv_seq = block_sum<TNT>(c_seq, red);
  const float tca = P.t_ca[b], tll = P.t_ll[b];
  const float w_ca = 1.f / ((1.f - tca) * (1.f - tca) + 1e-5f), w_ll = 1.f / ((1.f - tll) * (1.f - tll) + 1e-5f);
  // flow matching (both modes): x1p = (x_t + (1 - t) v) emit, err = (x_1 - x1p) sup, loss = sum err^2 w / nres * tw
  float s_ca = 0.f, s_ll = 0.f;
  for (int i = threadIdx.x; i < n; i += TNT) {
    const long r = base + i;
    const bool emit = P.pad[r] && !P.icc[r];
    const bool sup_ca = emit && P.res[r];
    const bool emit_ll = emit && P.sll_ok[r], sup_ll = sup_ca && P.sll_ok[r];
    const float lw = P.lw != nullptr ? P.lw[r] : 1.f;
    for (int d = 0; d < 3; d++) {
      const float v = bf(P.vca, r * P.sca + d);
      const float x1p = emit ? (P.xt_ca[r * 3 + d] + (1.f - tca) * v) : 0.f;
      pca[i * 3 + d] = x1p;
      const float err = sup_ca ? (P.x1_ca[r * 3 + d] - x1p) : 0.f;
      const float w = sup_ca ? lw : 0.f;
      s_ca += err * err * w;
      P.g_ca[r * 3 + d] = emit ? -2.f * err * w * (1.f - tca) / n_ca * w_ca : 0.f;
      P.g_sv[r * 3 + d] = 0.f;
    }
    svm[i] = (sup_ca && (P.lw == nullptr || lw > 0.f)) ? 1.f : 0.f;
    for (int d = 0; d < dl; d++) {
      const float v = bf(P.vll, r * P.sll + d);
      const float x1p = emit_ll ? (P.xt_ll[r * dl + d] + (1.f - tll) * v) : 0.f;
      const float err = sup_ll ? (P.x1_ll[r * dl + d] - x1p) : 0.f;
      const float w = sup_ll ? lw : 0.f;
      s_ll += err * err * w;
      P.g_ll[r * dl + d] = emit_ll ? -2.f * err * w * (1.f - tll) / n_ll * w_ll : 0.f;
    }
  }
  const float L_ca = block_sum<TNT>(s_ca, red) / n_ca * w_ca;
  const float L_ll = block_sum<TNT>(s_ll, red) / n_ll * w_ll;
  // sequence cross entropy: a warp per token
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const float t_src = P.seq_t_ll ? tll : tca;
  const float active = (P.seq_on && t_src >= P.tmin && t_src <= P.tmax && nv_seq > 0.f) ? 1.f : 0.f;
  const float safe_nv = nv_seq > 0.f ? nv_seq : 1.f;
  float s_ce = 0.f, s_acc = 0.f;
  if (P.seq_on) {
    for (int i = warp; i < n; i += TNT / 32) {
      const long r = base + i;
      const bool emit = P.pad[r] && !P.icc[r];
      const bool sup_ll = emit && P.res[r] && P.sll_ok[r];
      const bool cond = P.seqc != nullptr && ldi(P.seqc, P.scode, r) != P.mask_tok;
      const bool m = sup_ll && !cond;
      const long tgt_raw = ldi(P.target, P.tcode, r);
      const long tgt = m ? tgt_raw : 0;
      const bf16* x = P.logit + r * P.slog;
      float mx = -INFINITY; int am = 0;
      for (int c = lane; c < P.C; c += 32) { const float v = bf(x, c); if (v > mx) { mx = v; am = c; } }
      for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, mx, o); const int oa = __shfl_xor_sync(0xffffffffu, am, o);
        if (om > mx || (om == mx && oa < am)) { mx = om; am = oa; }
      }
      float se = 0.f;
      for (int c = lane; c < P.C; c += 32) se += expf(bf(x, c) - mx);
      for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
      const float lse = mx + logf(se);
      if (lane == 0) {
        P.lse[r] = lse;
        const float ce = lse - bf(x, tgt);
        s_ce += m ? ce : 0.f;
        s_acc += (m && am == tgt_raw) ? 1.f : 0.f;
        P.fseq[r] = m ? active * P.seq_w / safe_nv : 0.f;
      }
    }
  }
  const float CE = block_sum<TNT>(s_ce, red) / safe_nv * active;
  const float ACC = block_sum<TNT>(s_acc, red) / safe_nv * active;
  // signed volume (thread 0, centers in token order)
  __syncthreads();
  if (threadIdx.x == 0) {
    float pen_sum = 0.f, count = 0.f;
    if (P.tet != nullptr) {
      // pass 1: the eligible count and penalty; pass 2: gradients (divided by the count)
      for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < n; i++) {
          const long long* q = P.tet + (base + i) * 4;
          if (q[0] < 0 || svm[i] == 0.f) continue;
          int v[4]; bool ok = true;
          for (int a = 0; a < 4; a++) { v[a] = (int)(q[a] < 0 ? 0 : q[a]); ok = ok && svm[v[a]] != 0.f; }
          if (!ok) continue;
          float p[4][3], rr[4][3];
          for (int a = 0; a < 4; a++)
            for (int d = 0; d < 3; d++) { p[a][d] = pca[v[a] * 3 + d]; rr[a][d] = P.x1_ca[(base + v[a]) * 3 + d]; ok = ok && isfinite(rr[a][d]); }
          if (!ok) continue;
          float pv[3][3], rv[3][3];
          for (int a = 0; a < 3; a++) for (int d = 0; d < 3; d++) { pv[a][d] = p[a][d] - p[3][d]; rv[a][d] = rr[a][d] - rr[3][d]; }
          float norm = 1.f;
          for (int a = 0; a < 3; a++) norm *= fmaxf(sqrtf(rv[a][0] * rv[a][0] + rv[a][1] * rv[a][1] + rv[a][2] * rv[a][2]), 0.01f);
          const float cr[3] = {rv[1][1] * rv[2][2] - rv[1][2] * rv[2][1], rv[1][2] * rv[2][0] - rv[1][0] * rv[2][2],
                               rv[1][0] * rv[2][1] - rv[1][1] * rv[2][0]};
          const float c12[3] = {pv[1][1] * pv[2][2] - pv[1][2] * pv[2][1], pv[1][2] * pv[2][0] - pv[1][0] * pv[2][2],
                                pv[1][0] * pv[2][1] - pv[1][1] * pv[2][0]};
          const float refv = rv[0][0] * cr[0] + rv[0][1] * cr[1] + rv[0][2] * cr[2];
          const float predv = pv[0][0] * c12[0] + pv[0][1] * c12[1] + pv[0][2] * c12[2];
          const float nref = refv / norm;
          if (!(fabsf(nref) >= 0.1f)) continue;
          const float sg = refv > 0.f ? 1.f : (refv < 0.f ? -1.f : 0.f);
          const float score = sg * predv / norm;
          const float margin = fminf(fabsf(nref) * 0.5f, 0.2f);
          const float h = fmaxf(margin - score, 0.f);
          if (pass == 0) { pen_sum += h * h; count += 1.f; continue; }
          // d(loss) / d(predv) = -2 h sg / norm / count * sv_w
          const float g = -2.f * h * sg / norm / fmaxf(count, 1.f) * P.sv_w;
          const float c20[3] = {pv[2][1] * pv[0][2] - pv[2][2] * pv[0][1], pv[2][2] * pv[0][0] - pv[2][0] * pv[0][2],
                                pv[2][0] * pv[0][1] - pv[2][1] * pv[0][0]};
          const float c01[3] = {pv[0][1] * pv[1][2] - pv[0][2] * pv[1][1], pv[0][2] * pv[1][0] - pv[0][0] * pv[1][2],
                                pv[0][0] * pv[1][1] - pv[0][1] * pv[1][0]};
          const float* gv[3] = {c12, c20, c01};
          for (int d = 0; d < 3; d++) {
            float s3 = 0.f;
            for (int a = 0; a < 3; a++) { P.g_sv[(base + v[a]) * 3 + d] += g * gv[a][d]; s3 += gv[a][d]; }
            P.g_sv[(base + v[3]) * 3 + d] -= g * s3;
          }
        }
      }
      // d(pred) -> d(v): (1 - t) where emitted (pca is 0 elsewhere, and so are the eligible vertices' gradients)
      for (int i = 0; i < n; i++)
        for (int d = 0; d < 3; d++) {
          const long r = base + i;
          const bool emit = P.pad[r] && !P.icc[r];
          P.g_sv[r * 3 + d] = emit ? P.g_sv[r * 3 + d] * (1.f - tca) : 0.f;
        }
    }
    P.l_ca[b] = L_ca; P.l_ll[b] = L_ll;
    P.l_seq[b] = CE * P.seq_w; P.l_seq_ce[b] = CE; P.l_seq_acc[b] = ACC;
    P.l_sv[b] = P.sv_w * pen_sum / fmaxf(count, 1.f);
  }
}

// insertion cross entropy: a warp per query row (b, i)
__global__ void __launch_bounds__(256) k_insertion(const bf16* __restrict__ L, int B, int n, const int* __restrict__ src,
                                                   const uint8_t* __restrict__ pad, float* __restrict__ ce, float* __restrict__ lse_out,
                                                   float* __restrict__ hit) {
  const long row = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= (long)B * n) return;
  const int b = (int)(row / n);
  const long kb = (long)b * n;
  const int tgt = src[row];
  const float neg = __bfloat162float(__float2bfloat16_rn(-1e9f));   // masked_fill(-1e9) on the bf16 logits
  const bf16* x = L + row * n;
  float mx = -INFINITY; int am = 0;
  for (int j = lane; j < n; j += 32) {
    const float v = (pad[kb + j] && src[kb + j] < 0) ? bf(x, j) : neg;
    if (v > mx) { mx = v; am = j; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, mx, o); const int oa = __shfl_xor_sync(0xffffffffu, am, o);
    if (om > mx || (om == mx && oa < am)) { mx = om; am = oa; }
  }
  float se = 0.f;
  for (int j = lane; j < n; j += 32) {
    const float v = (pad[kb + j] && src[kb + j] < 0) ? bf(x, j) : neg;
    se += expf(v - mx);
  }
  for (int o = 16; o > 0; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
  if (lane == 0) {
    const float lse = mx + logf(se);
    lse_out[row] = lse;
    if (tgt >= 0) {
      const float xt = (pad[kb + tgt] && src[kb + tgt] < 0) ? bf(x, tgt) : neg;
      ce[row] = lse - xt;
      hit[row] = am == tgt ? 1.f : 0.f;
    } else {
      ce[row] = 0.f; hit[row] = 0.f;
    }
  }
}

// one block: per-example insertion loss and its factor; the batch justlog values
__global__ void k_ins_finish(const float* __restrict__ ce, const float* __restrict__ hit, const int* __restrict__ src, int B, int n,
                             float* __restrict__ loss, float* __restrict__ ce_log, float* __restrict__ acc_log, float* __restrict__ fac) {
  __shared__ float red[9];
  __shared__ float tot_loss, tot_samples, tot_hit, tot_un;
  if (threadIdx.x == 0) { tot_loss = tot_samples = tot_hit = tot_un = 0.f; }
  __syncthreads();
  for (int b = 0; b < B; b++) {
    float s = 0.f, c = 0.f, h = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) {
      const long r = (long)b * n + i;
      s += ce[r]; c += src[r] >= 0 ? 1.f : 0.f; h += hit[r];
    }
    s = block_sum<256>(s, red); c = block_sum<256>(c, red); h = block_sum<256>(h, red);
    if (threadIdx.x == 0) {
      const float has = c > 0.f ? 1.f : 0.f, safe = c > 0.f ? c : 1.f;
      const float l = s / safe * has;
      loss[b] = l; fac[b] = has / safe;
      tot_loss += l; tot_samples += has; tot_hit += h; tot_un += c;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float cl = tot_loss / (tot_samples > 0.f ? tot_samples : 1.f), al = tot_hit / (tot_un > 0.f ? tot_un : 1.f);
    for (int b = 0; b < B; b++) { ce_log[b] = cl; acc_log[b] = al; }
  }
}

// backward of the token losses: block per row
__global__ void k_tok_bwd(Tok P, const float* __restrict__ gca, const float* __restrict__ gll, const float* __restrict__ gseq,
                          const float* __restrict__ gsv, bf16* __restrict__ dca, bf16* __restrict__ dll, bf16* __restrict__ dlog) {
  const long r = blockIdx.x;
  const int b = (int)(r / P.n);
  const float a_ca = gca != nullptr ? gca[b] : 0.f, a_ll = gll != nullptr ? gll[b] : 0.f;
  const float a_seq = gseq != nullptr ? gseq[b] : 0.f, a_sv = gsv != nullptr ? gsv[b] : 0.f;
  for (int d = threadIdx.x; d < 3; d += blockDim.x) dca[r * 3 + d] = __float2bfloat16_rn(a_ca * P.g_ca[r * 3 + d] + a_sv * P.g_sv[r * 3 + d]);
  for (int d = threadIdx.x; d < P.dl; d += blockDim.x) dll[r * P.dl + d] = __float2bfloat16_rn(a_ll * P.g_ll[r * P.dl + d]);
  if (dlog != nullptr) {
    const float f = a_seq * P.fseq[r];
    const long tgt = f != 0.f ? ldi(P.target, P.tcode, r) : -1;
    const float lse = P.lse[r];
    for (int c = threadIdx.x; c < P.C; c += blockDim.x) {
      const float g = f != 0.f ? f * (expf(bf(P.logit, r * P.slog + c) - lse) - (c == tgt ? 1.f : 0.f)) : 0.f;
      dlog[r * P.C + c] = __float2bfloat16_rn(g);
    }
  }
}

// backward of the insertion loss: a warp per query row
__global__ void __launch_bounds__(256) k_ins_bwd(const bf16* __restrict__ L, int B, int n, const int* __restrict__ src,
                                                 const uint8_t* __restrict__ pad, const float* __restrict__ lse, const float* __restrict__ fac,
                                                 const float* __restrict__ g, bf16* __restrict__ dL) {
  const long row = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= (long)B * n) return;
  const int b = (int)(row / n);
  const long kb = (long)b * n;
  const int tgt = src[row];
  const float f = tgt >= 0 ? g[b] * fac[b] : 0.f;
  const float neg = __bfloat162float(__float2bfloat16_rn(-1e9f));
  const float l = lse[row];
  for (int j = lane; j < n; j += 32) {
    float v = 0.f;
    if (f != 0.f) {
      const bool key = pad[kb + j] && src[kb + j] < 0;
      const float x = key ? bf(L, row * n + j) : neg;
      v = key ? f * (expf(x - l) - (j == tgt ? 1.f : 0.f)) : 0.f;   // masked keys: no gradient (masked_fill)
    }
    dL[row * n + j] = __float2bfloat16_rn(v);
  }
}

// ---------------------------------------------------------------- host

static int grid_for(long work) {
  int dev; cudaGetDevice(&dev); int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return (int)std::max<long>(1, std::min<long>((work + 255) / 256, (long)sms * 8));
}
static const uint8_t* u8(const at::Tensor& t) { return reinterpret_cast<const uint8_t*>(t.data_ptr()); }
static const bf16* b16(const at::Tensor& t) { return reinterpret_cast<const bf16*>(t.data_ptr()); }

// -> {r [R] fp32, xh [R, D] bf16}
std::vector<at::Tensor> rms_rows(at::Tensor s, double eps) {
  TORCH_CHECK(s.scalar_type() == at::kBFloat16 && s.is_contiguous() && s.dim() == 2);
  const long R = s.size(0); const int D = (int)s.size(1);
  auto r = at::empty({R}, s.options().dtype(at::kFloat));
  auto xh = at::empty_like(s);
  if (R) k_rms_rows<<<(unsigned)R, 128, 0, at::cuda::getCurrentCUDAStream()>>>(b16(s), D, (float)eps, r.data_ptr<float>(),
                                                                                reinterpret_cast<bf16*>(xh.data_ptr()));
  return {r, xh};
}

at::Tensor fold(std::vector<at::Tensor> Ws, std::vector<at::Tensor> ws, int64_t Op) {
  TORCH_CHECK(Ws.size() == ws.size() && Ws.size() <= 4 && !Ws.empty());
  Heads Hd; Hd.nh = (int)Ws.size(); Hd.off[0] = 0;
  const int D = (int)Ws[0].size(1);
  for (int k = 0; k < Hd.nh; k++) {
    TORCH_CHECK(Ws[k].scalar_type() == at::kFloat && Ws[k].is_contiguous() && Ws[k].size(1) == D);
    TORCH_CHECK(ws[k].scalar_type() == at::kFloat && ws[k].is_contiguous() && ws[k].numel() == D);
    Hd.W[k] = Ws[k].data_ptr<float>(); Hd.w[k] = ws[k].data_ptr<float>(); Hd.off[k + 1] = Hd.off[k] + (int)Ws[k].size(0);
  }
  TORCH_CHECK(Op >= Hd.off[Hd.nh]);
  auto out = at::empty({Op, D}, Ws[0].options().dtype(at::kBFloat16));
  k_fold<<<grid_for(Op * D), 256, 0, at::cuda::getCurrentCUDAStream()>>>(Hd, D, (int)Op, reinterpret_cast<bf16*>(out.data_ptr()));
  return out;
}

at::Tensor pack_dy(std::vector<c10::optional<at::Tensor>> dys, std::vector<int64_t> widths, int64_t R, int64_t Op, at::Tensor like) {
  DyIn I; I.nh = (int)dys.size(); I.off[0] = 0;
  TORCH_CHECK(I.nh <= 4 && (int)widths.size() == I.nh);
  for (int k = 0; k < I.nh; k++) {
    I.off[k + 1] = I.off[k] + (int)widths[k];
    I.p[k] = nullptr; I.st[k] = 0;
    if (dys[k].has_value()) {
      const at::Tensor& t = *dys[k];
      TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.size(0) == R && t.size(1) == widths[k] && t.stride(1) == 1);
      I.p[k] = b16(t); I.st[k] = t.stride(0);
    }
  }
  auto out = at::empty({R, Op}, like.options().dtype(at::kBFloat16));
  if (R) k_pack_dy<<<(unsigned)R, 128, 0, at::cuda::getCurrentCUDAStream()>>>(I, (int)Op, reinterpret_cast<bf16*>(out.data_ptr()));
  return out;
}

void unfold(at::Tensor dWp, std::vector<at::Tensor> Ws, std::vector<at::Tensor> ws, std::vector<at::Tensor> dWs, std::vector<at::Tensor> dws,
            std::vector<int64_t> accW, std::vector<int64_t> accw) {
  Unfold U; U.nh = (int)Ws.size(); U.off[0] = 0;
  TORCH_CHECK(dWp.scalar_type() == at::kFloat && dWp.is_contiguous() && U.nh <= 4);
  const int D = (int)dWp.size(1);
  for (int k = 0; k < U.nh; k++) {
    TORCH_CHECK(dWs[k].scalar_type() == at::kFloat && dWs[k].is_contiguous() && dWs[k].sizes() == Ws[k].sizes());
    TORCH_CHECK(dws[k].scalar_type() == at::kFloat && dws[k].is_contiguous() && dws[k].numel() == D);
    U.W[k] = Ws[k].data_ptr<float>(); U.w[k] = ws[k].data_ptr<float>(); U.dW[k] = dWs[k].data_ptr<float>(); U.dw[k] = dws[k].data_ptr<float>();
    U.accW[k] = (int)accW[k]; U.accw[k] = (int)accw[k];
    U.off[k + 1] = U.off[k] + (int)Ws[k].size(0);
  }
  k_unfold<<<(D + 127) / 128, 128, 0, at::cuda::getCurrentCUDAStream()>>>(dWp.data_ptr<float>(), D, U);
}

at::Tensor rms_bwd(at::Tensor dxh, at::Tensor s, at::Tensor r) {
  TORCH_CHECK(dxh.scalar_type() == at::kBFloat16 && dxh.is_contiguous() && s.is_contiguous() && dxh.sizes() == s.sizes());
  auto ds = at::empty_like(s);
  const long R = s.size(0);
  if (R) k_rms_bwd<<<(unsigned)R, 128, 0, at::cuda::getCurrentCUDAStream()>>>(b16(dxh), b16(s), r.data_ptr<float>(), (int)s.size(1),
                                                                               reinterpret_cast<bf16*>(ds.data_ptr()));
  return ds;
}

// the token-loss arguments; tensors in a fixed order (see ops.py)
static Tok make_tok(const std::vector<c10::optional<at::Tensor>>& T, const std::vector<double>& f, const std::vector<int64_t>& iv) {
  // T: 0 vca, 1 vll, 2 logit, 3 xt_ca, 4 x1_ca, 5 xt_ll, 6 x1_ll, 7 t_ca, 8 t_ll, 9 pad, 10 icc, 11 sll, 12 res, 13 lw, 14 target, 15 seqc,
  //    16 tet, 17..22 l_ca l_ll l_seq l_seq_ce l_seq_acc l_sv, 23 g_ca, 24 g_sv, 25 g_ll, 26 lse, 27 fseq
  // f: tmin, tmax, seq_w, sv_w; iv: mask_tok, seq_on, seq_t_ll
  Tok P;
  const at::Tensor& pad = *T[9];
  P.B = (int)pad.size(0); P.n = (int)pad.size(1);
  P.vca = b16(*T[0]); P.sca = T[0]->stride(0);
  P.vll = b16(*T[1]); P.sll = T[1]->stride(0); P.dl = (int)T[1]->size(1);
  P.logit = T[2].has_value() ? b16(*T[2]) : nullptr; P.slog = T[2].has_value() ? T[2]->stride(0) : 0; P.C = T[2].has_value() ? (int)T[2]->size(1) : 0;
  P.xt_ca = T[3]->data_ptr<float>(); P.x1_ca = T[4]->data_ptr<float>(); P.xt_ll = T[5]->data_ptr<float>(); P.x1_ll = T[6]->data_ptr<float>();
  P.t_ca = T[7]->data_ptr<float>(); P.t_ll = T[8]->data_ptr<float>();
  P.pad = u8(pad); P.icc = u8(*T[10]); P.sll_ok = u8(*T[11]); P.res = u8(*T[12]);
  P.lw = T[13].has_value() ? T[13]->data_ptr<float>() : nullptr;
  P.target = T[14].has_value() ? T[14]->data_ptr() : nullptr; P.tcode = T[14].has_value() ? code_of(*T[14]) : 2;
  P.seqc = T[15].has_value() ? T[15]->data_ptr() : nullptr; P.scode = T[15].has_value() ? code_of(*T[15]) : 2;
  P.tet = T[16].has_value() ? reinterpret_cast<const long long*>(T[16]->data_ptr()) : nullptr;
  P.l_ca = T[17]->data_ptr<float>(); P.l_ll = T[18]->data_ptr<float>(); P.l_seq = T[19]->data_ptr<float>();
  P.l_seq_ce = T[20]->data_ptr<float>(); P.l_seq_acc = T[21]->data_ptr<float>(); P.l_sv = T[22]->data_ptr<float>();
  P.g_ca = T[23]->data_ptr<float>(); P.g_sv = T[24]->data_ptr<float>(); P.g_ll = T[25]->data_ptr<float>();
  P.lse = T[26]->data_ptr<float>(); P.fseq = T[27]->data_ptr<float>();
  P.tmin = (float)f[0]; P.tmax = (float)f[1]; P.seq_w = (float)f[2]; P.sv_w = (float)f[3];
  P.mask_tok = iv[0]; P.seq_on = (int)iv[1] && P.logit != nullptr && P.target != nullptr; P.seq_t_ll = (int)iv[2];
  return P;
}

void token_losses(std::vector<c10::optional<at::Tensor>> T, std::vector<double> f, std::vector<int64_t> iv) {
  TORCH_CHECK(T.size() == 28 && f.size() == 4 && iv.size() == 3);
  Tok P = make_tok(T, f, iv);
  const size_t smem = (size_t)P.n * 4 * sizeof(float);
  TORCH_CHECK(smem <= 200 * 1024);
  cudaFuncSetAttribute(k_token_losses, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  k_token_losses<<<P.B, TNT, smem, at::cuda::getCurrentCUDAStream()>>>(P);
}

void token_bwd(std::vector<c10::optional<at::Tensor>> T, std::vector<double> f, std::vector<int64_t> iv, c10::optional<at::Tensor> gca,
               c10::optional<at::Tensor> gll, c10::optional<at::Tensor> gseq, c10::optional<at::Tensor> gsv, at::Tensor dca, at::Tensor dll,
               c10::optional<at::Tensor> dlog) {
  Tok P = make_tok(T, f, iv);
  const long R = (long)P.B * P.n;
  auto ptr = [](const c10::optional<at::Tensor>& t) { return t.has_value() ? t->data_ptr<float>() : nullptr; };
  if (R) k_tok_bwd<<<(unsigned)R, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      P, ptr(gca), ptr(gll), ptr(gseq), ptr(gsv), reinterpret_cast<bf16*>(dca.data_ptr()), reinterpret_cast<bf16*>(dll.data_ptr()),
      dlog.has_value() ? reinterpret_cast<bf16*>(dlog->data_ptr()) : nullptr);
}

// -> {loss [B], ce_log [B], acc_log [B], lse [B n], fac [B]}
std::vector<at::Tensor> insertion(at::Tensor L, at::Tensor src, at::Tensor pad) {
  TORCH_CHECK(L.scalar_type() == at::kBFloat16 && L.is_contiguous() && L.dim() == 3 && L.size(1) == L.size(2));
  TORCH_CHECK(src.scalar_type() == at::kInt && src.is_contiguous() && pad.scalar_type() == at::kBool && pad.is_contiguous());
  const int B = (int)L.size(0), n = (int)L.size(1);
  auto o = L.options().dtype(at::kFloat);
  auto ce = at::empty({(long)B * n}, o), hit = at::empty({(long)B * n}, o), lse = at::empty({(long)B * n}, o);
  auto loss = at::empty({B}, o), cl = at::empty({B}, o), al = at::empty({B}, o), fac = at::empty({B}, o);
  auto s = at::cuda::getCurrentCUDAStream();
  const long rows = (long)B * n;
  if (rows) {
    k_insertion<<<(unsigned)((rows + 7) / 8), 256, 0, s>>>(b16(L), B, n, src.data_ptr<int>(), u8(pad), ce.data_ptr<float>(), lse.data_ptr<float>(),
                                                          hit.data_ptr<float>());
    k_ins_finish<<<1, 256, 0, s>>>(ce.data_ptr<float>(), hit.data_ptr<float>(), src.data_ptr<int>(), B, n, loss.data_ptr<float>(),
                                   cl.data_ptr<float>(), al.data_ptr<float>(), fac.data_ptr<float>());
  }
  return {loss, cl, al, lse, fac};
}

at::Tensor insertion_bwd(at::Tensor L, at::Tensor src, at::Tensor pad, at::Tensor lse, at::Tensor fac, at::Tensor g) {
  const int B = (int)L.size(0), n = (int)L.size(1);
  auto dL = at::empty_like(L);
  const long rows = (long)B * n;
  if (rows) k_ins_bwd<<<(unsigned)((rows + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      b16(L), B, n, src.data_ptr<int>(), u8(pad), lse.data_ptr<float>(), fac.data_ptr<float>(), g.data_ptr<float>(),
      reinterpret_cast<bf16*>(dL.data_ptr()));
  return dL;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_rows", &rms_rows);
  m.def("fold", &fold);
  m.def("pack_dy", &pack_dy);
  m.def("unfold", &unfold);
  m.def("rms_bwd", &rms_bwd);
  m.def("token_losses", &token_losses);
  m.def("token_bwd", &token_bwd);
  m.def("insertion", &insertion);
  m.def("insertion_bwd", &insertion_bwd);
}
