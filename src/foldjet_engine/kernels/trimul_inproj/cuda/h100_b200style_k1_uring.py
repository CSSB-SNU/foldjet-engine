# SPDX-License-Identifier: Apache-2.0
# Carries modified fragments of tmn_kernels.cuh (Anthropic, uplifting-biomolecular-modeling) that it patches into the build source;
# see licenses/THIRD_PARTY_NOTICES.md.
"""The direct K1 front (``h100_b200style_direct``) for hidden != pair (RFD4-Proteina release: pair 384, hidden 256) with a UNIFIED ring.

The engine's K1 keeps the z tile in its own 96 KB double buffer and streams the 786 KB of projection weights per 128-token tile through a
2-block (96 KB) ring, which only fits schedule 1 (one block at a time: a warpgroup's epilogue serialised with its MMAs). Here the z tile
travels through the weight ring instead (TMN_K1_URING: per tile the two warpgroups' 64-token z rows, then the 16 weight blocks, all 48 KB
slots of one 4-slot ring), so the freed 96 KB makes the ring deep enough for schedule 0 (block b+1's MMAs in flight during block b's
epilogue), warpgroup start offset 1. LayerNorm, MMAs and epilogue are ``k1_body`` unchanged: bit-identical planes and statistics.
D384 / h256, B4 L256: ~397 -> ~350 us per call (agents/k1/NOTES.md).

Measurement-only switches kept for the record (all default off): TMN_K1_MC (cluster weight multicast: slower), TMN_K1_WDIAG,
TMN_K1_N128DIAG, TMN_K1_WTMA (per-warp plane stores: slower), TMN_K1_NSTB, TMN_K1_LNSER, and ``front_ss`` (the D512 shared-A front
at this width: slower).
"""

import hashlib
from functools import lru_cache

from foldjet_engine.kernels._device import num_sms
from . import h100_b200style as K
from . import h100_uni_wide_inference as I
from . import _h100_runtime as T

_NAMES = ("tmn_kernels.cuh", "tmn_ptx.cuh", "common/tmn_math.cuh")

_HELPERS = r"""
#ifndef TMN_K1_LNSER
#define TMN_K1_LNSER 1
#endif
#ifndef TMN_K1_WTMA
#define TMN_K1_WTMA 0
#endif
#ifndef TMN_K1_STWAIT
#define TMN_K1_STWAIT (TMN_K1_NSTB - 2)
#endif
#ifndef TMN_K1_N128DIAG
#define TMN_K1_N128DIAG 0
#endif
#ifndef TMN_K1_WDIAG
#define TMN_K1_WDIAG 0
#endif
#ifndef TMN_K1_MC
#define TMN_K1_MC 1
#endif
TMN_DEVI uint32_t k1_cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
TMN_DEVI void k1_cluster_sync() {
  if (TMN_K1_MC > 1) asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;\n" ::: "memory");
}
// release a ring slot in every OTHER CTA of the cluster (their producers multicast into this CTA's copy of the slot)
TMN_DEVI void k1_arrive_peers(uint64_t* bar, uint32_t rank) {
#pragma unroll
  for (int r = 1; r < TMN_K1_MC; ++r) {
    const uint32_t peer = (rank + (uint32_t)r) % (uint32_t)TMN_K1_MC;
    uint32_t a;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(a) : "r"(smem_u32(bar)), "r"(peer));
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(a) : "memory");
  }
}
TMN_DEVI void tma_load_2d_mc(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
  if (TMN_K1_MC > 1) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%3, %4}], [%2], %5;\n"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "h"((uint16_t)((1u << TMN_K1_MC) - 1u)) : "memory");
  } else {
    tma_load_2d(dst, map, bar, c0, c1);
  }
}
// k1_load_weight_slot's in-place form (K1ParamsQ: the four row-major weights) with the slot's 2 SKCH loads of 4 KB dealt round-robin to the
// cluster's CTAs, each multicast to all of them (every CTA's barW_full expects the whole slot)
template <class G, class P>
TMN_DEVI void k1_load_weight_slot_mc(const P& p, uint8_t* slot, uint64_t* bar, int h, int b, uint32_t rank) {
  static_assert(k1_has_wq<P>::value, "the multicast ring reads the four weights in place");
  const int side = 32 * b >= G::CH, row = 32 * b - side * G::CH;
#pragma unroll
  for (int q = 0; q < 2 * G::SKCH; ++q) {
    if (q % TMN_K1_MC != (int)rank) continue;
    const int kk = q >> 1;
    tma_load_2d_mc(slot + kk * 8192 + (q & 1) * 4096, &p.tm_wq[2 * side + 1 - (q & 1)], bar, (h * G::SKCH + kk) * 64, row);
  }
}
"""


def _sub(src, old, new, count=1):
    assert src.count(old) == count, (old, src.count(old))
    return src.replace(old, new)


_URING_PRODUCER = r"""    if (warp == 0 && lane == 0) {                       // unified ring (TMN_K1_URING): per tile, the two warpgroups' z halves then the NBLK weight blocks
      static_assert(G::SPB == 1 && BJ == 64 && G::NCWG == BI && G::NCWG == 2 && SLOT_BYTES == 128 * CZ, "unified ring: a slot = one block = one warpgroup's 64-token z row");
      const uint32_t per_tile = (uint32_t)(G::NCWG + NBLK);
      const uint32_t n_w = (uint32_t)n_iter * per_tile;
      for (uint32_t w_iter = 0; w_iter < n_w; ++w_iter) {
        const int s = w_iter % NSLOT; const uint32_t u = w_iter / NSLOT;
        if (u > 0) mbar_wait(barW_empty + s, (u - 1) & 1);
        const int q = (int)(w_iter % per_tile);
        mbar_arrive_expect_tx(barW_full + s, (TMN_K1_WDIAG && q >= G::NCWG) ? 4096u : (uint32_t)SLOT_BYTES);   // WDIAG: measurement only (one 4 KB piece per weight slot)
        if (q < G::NCWG) {
          const int tile = (int)blockIdx.x + (int)(w_iter / per_tile) * (int)gridDim.x;
          const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
#pragma unroll
          for (int kc = 0; kc < CZ / 64; ++kc) tma_load_3d(sW + s * SLOT_BYTES + kc * 8192, &p.tm_z, barW_full + s, kc * 64, j0, i0 + q);
        } else {
          if (TMN_K1_WDIAG) { if (mc_rank == 0) tma_load_2d_mc(sW + s * SLOT_BYTES, &p.tm_wq[0], barW_full + s, 0, 0); }
          else k1_load_weight_slot_mc<G>(p, sW + s * SLOT_BYTES, barW_full + s, 0, q - G::NCWG, mc_rank);
        }
      }
    }
"""


def _patch_uring(body):
    """TMN_K1_URING: the z tile travels through the weight ring (one 48 KB slot per warpgroup half) instead of its own 96 KB double buffer,
    which becomes ring depth (4 slots = the z halves of the next tile + 2-3 weight blocks ahead)."""
    # (engine 2.5.11 K1: the z-tile producer branch is guarded by G::SCHED != 6 and followed by the schedule-6 ring producer; the uring
    # producer replaces the whole producer chain, as it did before schedule 6 existed. The uring K1 runs schedule 0 with n64 blocks.)
    start = body.index("    if (G::SCHED != 6 && warp == 0 && lane == 0) {      // z tiles")
    end = body.index("    __syncwarp();\n    return;\n  }", start)
    body = body[:start] + "#if TMN_K1_URING\n" + _URING_PRODUCER + "#else\n" + body[start:end] + "#endif\n" + body[end:]
    body = _sub(body, "    if constexpr (G::SCHED != 6) mbar_wait(barA_full, t_local & 1);\n",
                "#if TMN_K1_URING\n"
                "    static_assert(G::SCHED != 6 && G::BW == 64, \"unified ring: n64 blocks, schedule 0 / 1\");\n"
                "    const uint32_t wa = w_iter + (uint32_t)cw;           // this warpgroup's z row: ring item w_iter + cw\n"
                "    mbar_wait(barW_full + (wa % NSLOT), (wa / NSLOT) & 1u);\n"
                "#else\n    if constexpr (G::SCHED != 6) mbar_wait(barA_full, t_local & 1);\n#endif\n")
    body = _sub(body, "      load_frag_bf16<KS, G::CHUNK_BYTES>(fa, sA_u, rho0, lane);\n",
                "#if TMN_K1_URING\n      load_frag_bf16<KS, 8192>(fa, sW_u + (wa % NSLOT) * SLOT_BYTES, 16 * wiw, lane);\n"
                "#else\n      load_frag_bf16<KS, G::CHUNK_BYTES>(fa, sA_u, rho0, lane);\n#endif\n")
    # the whole z-release block (main's `if constexpr (SCHED == 6) {..} else {..}`) is replaced, so the uring code sits at loop-body scope
    # (the pair-write patch declares `zown` here and uses it after the LayerNorm)
    release = ("    if constexpr (G::SCHED == 6) {                       // the z slots go back to the ring: the weight chunks behind them move up\n"
               "      if (lane == 0) {\n#pragma unroll\n"
               "        for (int kc = 0; kc < G::NKCA; ++kc) mbar_arrive(barW_empty + (int)((w_iter + (uint32_t)kc) % NSLOT));\n"
               "      }\n      w_iter += G::NKCA;\n    } else {\n"
               "      if (lane == 0) mbar_arrive(barA_empty);            // the producer may refill sA with the next tile now\n    }\n")
    body = _sub(body, release,
                "#if TMN_K1_URING\n"
                "    // release both z rows (each slot counts every consumer warp): the other row only once it has landed, so this arrival can never\n"
                "    // count toward the slot's previous use\n"
                "    { const uint32_t wo = w_iter + (uint32_t)(1 - cw); mbar_wait(barW_full + (wo % NSLOT), (wo / NSLOT) & 1u);\n"
                "      if (lane == 0) { mbar_arrive(barW_empty + (w_iter % NSLOT)); mbar_arrive(barW_empty + ((w_iter + 1) % NSLOT));\n"
                "        k1_arrive_peers(barW_empty + (w_iter % NSLOT), mc_rank); k1_arrive_peers(barW_empty + ((w_iter + 1) % NSLOT), mc_rank); } }\n"
                "    w_iter += G::NCWG;\n"
                "#else\n" + release + "#endif\n")
    return body


_WTMA = r"""#if TMN_K1_WTMA
      if (TMAST && p.vec) {   // per-warp plane store (TMN_K1_WTMA): this warp's 16 tokens x 32 channels, no warpgroup barrier
        const uint32_t wslot = (uint32_t)((t_local * NBLK + b) % TMN_K1_NSTB);
        const uint32_t wbuf = smem_u32(sStage) + (uint32_t)(cw * 4096 * TMN_K1_NSTB) + wslot * 4096u + (uint32_t)wiw * 1024u;
        if (lane == 0) tma_store_wait_read<TMN_K1_NSTB - 1>();   // the store issued from this buffer NSTB blocks ago has read it
        __syncwarp();
        const uint32_t wo = (uint32_t)chq * 32u + (uint32_t)((idx & 1) * 16);
        stsm_x4_t(wbuf + wo, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
        stsm_x4_t(wbuf + wo + 512u, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) { tma_store_3d(&p.tm_ab, sStage + cw * 4096 * TMN_K1_NSTB + wslot * 4096 + wiw * 1024, jw + 16 * wiw, iw, 32 * b); tma_store_commit(); }
      }
      if (!(TMAST && p.vec)) {
        stsm_x4_t(sbuf + sts_off0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
        stsm_x4_t(sbuf + sts_off1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
      }
      if (false) {
#else
"""


def _patch_wtma(body):
    old = ("      stsm_x4_t(sbuf + sts_off0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);      // channels 0..15 of the block\n"
           "      stsm_x4_t(sbuf + sts_off1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);      // channels 16..31\n"
           "      if (TMAST && p.vec) {\n")
    body = _sub(body, old, _WTMA + old + "#endif\n")
    return _sub(body, "if (TMAST && st_elect) tma_store_wait_all();", "if (TMAST && (TMN_K1_WTMA ? lane == 0 : st_elect)) tma_store_wait_all();")


def _patch_fold64(body):
    """TMN_K1_FOLD64 (n64 blocks; main's TMN_K1_FOLD is the n128 form): the LN_in affine is halved in shared memory (gamma / 2, beta / 2:
    the bf16 normalised rows and so both preactivations are exactly halved), the gate is tanh(g / 2) (p / 2) + p / 2 in one FMA per
    value (= sigmoid(g) p with one rounding fewer), and the binary mask zeroes the A rows instead of multiplying every output."""
    body = _sub(body, "  for (int i = tid; i < CZ; i += G::NTHR) { sGamma[i] = p.gamma[i]; sBeta[i] = p.beta[i]; }\n",
                "#if TMN_K1_FOLD64\n"
                "  static_assert(TMN_K1_BN == 64, \"FOLD64: n64 blocks\");\n"
                "  for (int i = tid; i < CZ; i += G::NTHR) { sGamma[i] = 0.5f * p.gamma[i]; sBeta[i] = 0.5f * p.beta[i]; }\n"
                "#else\n"
                "  for (int i = tid; i < CZ; i += G::NTHR) { sGamma[i] = p.gamma[i]; sBeta[i] = p.beta[i]; }\n"
                "#endif\n")
    body = _sub(body, "    if constexpr (TMN_K1_FOLD != 0) {                   // masked / invalid rows",
                "    if constexpr (TMN_K1_FOLD != 0 || TMN_K1_FOLD64 != 0) {   // masked / invalid rows")
    # The gate lines now sit in the `else` of the BIAS `if constexpr`, so the fold replaces that branch
    # and closes it itself; the biased branch is unreachable here (the static_assert below).
    old = ("        vA0 = math::gate(ac[4 * q + 0], ac[4 * (q + 4) + 0], mA); vA1 = math::gate(ac[4 * q + 1], ac[4 * (q + 4) + 1], mA);   // sigmoid(g) p m, fp32\n"
           "        vB0 = math::gate(ac[4 * q + 2], ac[4 * (q + 4) + 2], mB); vB1 = math::gate(ac[4 * q + 3], ac[4 * (q + 4) + 3], mB);\n"
           "        }\n"
           "        if ((TMN_K1_DIAG & 2) != 0) { vA0 = ac[4 * q]; vA1 = ac[4 * q + 1]; vB0 = ac[4 * q + 2]; vB1 = ac[4 * q + 3]; }\n"
           "        if (TMN_K1_NO_VSEL == 0) {")
    new = ("#if TMN_K1_FOLD64\n"
           "        vA0 = __fmaf_rn(math::tanh_approx(ac[4 * q + 0]), ac[4 * (q + 4) + 0], ac[4 * (q + 4) + 0]);\n"
           "        vA1 = __fmaf_rn(math::tanh_approx(ac[4 * q + 1]), ac[4 * (q + 4) + 1], ac[4 * (q + 4) + 1]);\n"
           "        vB0 = __fmaf_rn(math::tanh_approx(ac[4 * q + 2]), ac[4 * (q + 4) + 2], ac[4 * (q + 4) + 2]);\n"
           "        vB1 = __fmaf_rn(math::tanh_approx(ac[4 * q + 3]), ac[4 * (q + 4) + 3], ac[4 * (q + 4) + 3]);\n"
           "        }\n"
           "        if (false) {\n"
           "#else\n" + old + "\n#endif\n")
    body = _sub(body, old, new)
    # Halving the affine halves both preactivations, which a projection bias added at full scale would not follow.
    return _sub(body, "      uint32_t pk[4][2];\n",
                "      uint32_t pk[4][2];\n"
                "#if TMN_K1_FOLD64\n"
                "      static_assert(!BIAS, \"FOLD64 halves the LayerNorm affine and cannot carry the projection biases\");\n"
                "#endif\n")


def _patch(source):
    start = source.index("template <class G, bool HAS_MASK, int LNM, bool SAVE")
    end = source.index("// ============================================================================================================ K3", start)
    body = _patch_uring(source[start:end])
    body = _patch_wtma(body)
    body = _patch_fold64(body)
    body = _sub(body, "constexpr bool LNSER = KS >= 24;", "constexpr bool LNSER = TMN_K1_LNSER && KS >= 24;")
    body = _sub(body, "          else mma_group<SKCH, KS, J>(acc0, fa, (uint32_t)d, (uint32_t)(d >> 32));\n",  # (2.5.11: after the n128 branch)
                "          else\n#if TMN_K1_N128DIAG   // measurement only: the same FLOPs as m64n128 k-steps (half the K, garbage values)\n"
                "          { float a128[64];\n"
                "            static_for<KS / 2>([&](auto I) { constexpr int i = decltype(I)::value;\n"
                "              wgmma_m64n128k16_rs_off<(i >> 2) * 16384 + (i & 3) * 32>(a128, fa[i], (uint32_t)d, (uint32_t)(d >> 32), i > 0 ? 1 : 0); });\n"
                "            wgmma_commit(); wgmma_wait<0>(); fence_regs(a128);\n"
                "            for (int i = 0; i < 32; ++i) acc0[i] = a128[i] + a128[i + 32]; }\n"
                "#else\n          mma_group<SKCH, KS, J>(acc0, fa, (uint32_t)d, (uint32_t)(d >> 32));\n#endif\n")
    # the staging buffer written now was last read by the bulk store of block b - 2: only that one must have read it (wait_group.read 1),
    # not the one issued from the other buffer a block ago
    # TMN_K1_NSTB staging buffers per warpgroup, used round-robin over the CTA's whole block sequence
    body = _sub(body, "const uint32_t stage_u = smem_u32(sStage) + (uint32_t)(cw * (2 * G::STG));", "const uint32_t stage_u = smem_u32(sStage) + (uint32_t)(cw * G::STG * TMN_K1_NSTB);")
    body = _sub(body, "const uint32_t sbuf = stage_u + (uint32_t)((b & 1) * 4096);", "const uint32_t sbuf = stage_u + (uint32_t)(((t_local * NBLK + b) % TMN_K1_NSTB) * 4096);")
    # (2.5.11: the n64 path's store, not the n128 block's, which is followed by PF(7))
    body = _sub(body, "sStage + cw * (2 * G::STG) + (b & 1) * G::STG, jw, iw, G::CPB * b); tma_store_commit(); }\n      } else if (TMN_K1_WARPSTORE",
                "sStage + cw * 4096 * TMN_K1_NSTB + ((t_local * NBLK + b) % TMN_K1_NSTB) * 4096, jw, iw, G::CPB * b); tma_store_commit(); }\n"
                "      } else if (TMN_K1_WARPSTORE")
    body = _sub(body, "tma_store_wait_read<0>();                              // the store issued from the other\n",
                "tma_store_wait_read<TMN_K1_STWAIT>();                  // the store issued from the other\n")
    body = _sub(body, "mbar_init(barW_empty + s, 4 * G::NCWG); }", "mbar_init(barW_empty + s, 4 * G::NCWG * TMN_K1_MC); }")
    # every CTA of a cluster walks the leader's tile count (a follower past the last tile runs a dummy tile: OOB z loads read zeros, every row is
    # invalid, the plane store is clipped) -- the shared ring needs the same slot sequence in all of them
    body = _sub(body, "const int n_iter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;",
                "const int n_iter = (p.num_tiles - ((int)blockIdx.x / TMN_K1_MC) * TMN_K1_MC + (int)gridDim.x - 1) / (int)gridDim.x;\n"
                "  const uint32_t mc_rank = TMN_K1_MC > 1 ? k1_cta_rank() : 0u;")
    body = _sub(body, "  __syncthreads();\n", "  __syncthreads();\n  k1_cluster_sync();   // every CTA's barriers initialised before any multicast / remote arrival\n")
    body = _sub(body, "k1_load_weight_slot<G>(p, sW + s * SLOT_BYTES, barW_full + s, h, b);",
                "k1_load_weight_slot_mc<G>(p, sW + s * SLOT_BYTES, barW_full + s, h, b, mc_rank);")
    body = _sub(body, "    __syncwarp();\n    return;\n  }", "    __syncwarp();\n    k1_cluster_sync();\n    return;\n  }")
    body = _sub(body, "for (int j = 0; j < SPB; ++j) { __syncwarp(); if (lane == 0) mbar_arrive(barW_empty + slot_of(w_iter + j)); }",
                "for (int j = 0; j < SPB; ++j) { __syncwarp(); if (lane == 0) { mbar_arrive(barW_empty + slot_of(w_iter + j)); "
                "k1_arrive_peers(barW_empty + slot_of(w_iter + j), mc_rank); } }")
    body = _sub(body, "for (int j = 0; j < SPB; ++j) mbar_arrive(barW_empty + slot_of(wi + j));",
                "for (int j = 0; j < SPB; ++j) { mbar_arrive(barW_empty + slot_of(wi + j)); k1_arrive_peers(barW_empty + slot_of(wi + j), mc_rank); }")
    body = _sub(body, "if (TMAST && (TMN_K1_WTMA ? lane == 0 : st_elect)) tma_store_wait_all();", "if (TMAST && (TMN_K1_WTMA ? lane == 0 : st_elect)) tma_store_wait_all();\n  k1_cluster_sync();   // no CTA leaves while a peer may still arrive on its barriers")
    head = _sub(source[:start], "static constexpr int SMEM_A = SCHED == 6 ? 0 : NKCA * CHUNK_BYTES;", "static constexpr int SMEM_A = (SCHED == 6 || TMN_K1_URING) ? 0 : NKCA * CHUNK_BYTES;")
    head = _sub(head, "static constexpr int SMEM_STAGE = NCWG * 2 * STG;", "static constexpr int SMEM_STAGE = NCWG * STG * TMN_K1_NSTB;")
    head = _sub(head, "#pragma once\n", "#pragma once\n#ifndef TMN_K1_FOLD64\n#define TMN_K1_FOLD64 0\n#endif\n#ifndef TMN_K1_URING\n#define TMN_K1_URING 0\n#endif\n#ifndef TMN_K1_NSTB\n#define TMN_K1_NSTB 2\n#endif\n")
    return head + _HELPERS + body + source[end:]


@lru_cache(None)
def headers(skip=True):
    """skip: + the masked-row skip patch (h100_b200style_mskip.patch_k1, TMN_K1_SKIP; inert unless a build defines it). The pair-write
    K1 patches the unpatched text (skip=False) and applies the skip patch last."""
    from .h100_b200style_mskip import patch_k1

    base = K._headers(False)
    texts = {name: T.read_header(base / name) for name in _NAMES}
    texts["tmn_kernels.cuh"] = _patch(texts["tmn_kernels.cuh"])
    if skip:
        texts["tmn_kernels.cuh"] = patch_k1(texts["tmn_kernels.cuh"])
    digest = hashlib.sha256(b"".join(t.encode() for t in texts.values())).hexdigest()[:16]
    dest = T.cache_dir() / ("k1_uring_" + digest)
    for name, text in texts.items():
        T.publish_header(dest / name, text)
    return dest


@T.device_cache
def _kernel(d, h, cfg, mc, uring, extra=(), lnm=1, nstb=2):
    a, b, slots, sk, mb = cfg[:5]
    schedule = cfg[5] if len(cfg) > 5 else 1
    name = f"mw_b200style_k1_direct_mc{mc}" + ("_uring" if uring else "")
    body = (
        '#include "tmn_kernels.cuh"\n'
        f"using C=tmn::K1Cfg<{d},{h},false,{a},{b},{slots},{sk},{schedule}>;\n"
        f'extern "C" __global__ __launch_bounds__(C::NTHR,C::MINB) __cluster_dims__({mc},1,1) '
        f"void {name}(__grid_constant__ const tmn::K1ParamsQ p){{"
        f"tmn::sm90::k1_body<C,true,{lnm},true,false,1,tmn::K1ParamsQ>(p);}}\n"
    )
    flags = [
        "-std=c++17", "-O3", "-arch=sm_90a", "--cubin", "-lineinfo", f"-I{headers()}",
        f"-DMW_MINB={mb}", "-DMW_K1_STREAM=1", "-DTMN_MASK_TEMPLATE=1", "-DTMN_SIGMOID_TANH=1", "-DTMN_WSKIP=1",
        *([] if any(e.startswith("-DTMN_K1_BULK_STORE") for e in extra) else ["-DTMN_K1_BULK_STORE=1"]), f"-DTMN_K1_MC={mc}", f"-DTMN_K1_URING={int(uring)}", *extra,
    ]
    smem = ((0 if uring else a * b * d * 2) + slots * sk * 8192 + a * b // 64 * 4096 * nstb + 8 * d
            + ((2 + 2 * slots) * 8 + 127) // 128 * 128)
    if smem * mb > 232448:
        raise ValueError("K1 resources")
    kernel = T.load_unit(str(T.compile_text(body, flags)), name[3:]).kernel(name)
    kernel.set_max_dynamic_smem(smem)
    return kernel, smem


#: (cluster size, unified ring, K1 tile (BI, BJ, NSLOT, SKCH, MINB, schedule), warpgroup start offset) by (pair width, hidden width)
CONFIG = {(384, 256): (1, True, (2, 64, 4, 6, 1, 0), 1)}
#: TMN_K1_FOLD64 (one-FMA gate, halved LN_in affine, mask on the A rows) in the forward / pair-write K1
FOLD = True


def front(x, weights, token_mask, gi, bi, ab, xs, mc=None, uring=None, cfg=None, extra=(), slots=None, off=None, lnm=1, wdiag=0, kdiag=0, sched=None, warpstore=0, n128diag=0, nstb=2, wtma=0, lnser=1, plan=None):
    """``h100_b200style_direct.front`` (same arguments, same planes) through the cluster-shared weight ring. plan: masked-row skipping
    (``h100_b200style_mskip.plan`` of the token mask): masked row-pair tiles write zero planes and statistics only."""
    rows, n, d, h = x.shape[0] * x.shape[1], x.shape[1], x.shape[-1], ab.shape[0] // 2
    np_ = ab.shape[-1]
    if np_ != n and rows != n:
        raise ValueError("padded planes take one sample")
    dmc, dur, dcfg, doff = CONFIG.get((d, h), (1, False, K._config(d, n=n), None))
    off = doff if off is None else off
    mc = dmc if mc is None else mc
    uring = dur if uring is None else bool(uring)
    cfg = dcfg if cfg is None else tuple(cfg)
    if slots is not None:
        cfg = (*cfg[:2], slots, *cfg[3:])
    if FOLD and "-DTMN_K1_FOLD64=1" not in extra:
        extra = (*extra, "-DTMN_K1_FOLD64=1")
    if not lnser:
        extra = (*extra, "-DTMN_K1_LNSER=0")
    if wtma:
        extra = (*extra, "-DTMN_K1_WTMA=1")
    if nstb != 2:
        extra = (*extra, f"-DTMN_K1_NSTB={nstb}")
    if n128diag:
        extra = (*extra, "-DTMN_K1_N128DIAG=1")
    if warpstore:
        extra = (*extra, "-DTMN_K1_BULK_STORE=0", "-DTMN_K1_WARPSTORE=1")
    if sched is not None:
        cfg = (*cfg[:5], sched)
    if off is not None:
        extra = (*extra, f"-DTMN_K1_START_OFFSET={off}")
    if plan is not None:
        assert mc == 1, "masked-row skipping: no cluster multicast"
        extra = (*extra, "-DTMN_K1_SKIP=1")
    a, b, _, _, mb = cfg[:5]
    if wdiag:
        extra = (*extra, "-DTMN_K1_WDIAG=1")
    if kdiag:
        extra = (*extra, f"-DTMN_K1_DIAG={kdiag}")
    kernel, smem = _kernel(d, h, cfg, mc, uring, tuple(extra), lnm, nstb)
    tj = -(-np_ // b)
    tiles = (-(-(rows if rows != n else np_) // a)) * tj
    fields = [
        I._map(x, [64, b, 1 if uring else a], [d, n, rows], [d * 2, n * d * 2]),
        T._launch_module().TensorMap(b"\0" * 128),
        (T._launch_module().tensor_map(ab, [16, 1, 32], dims=[np_, rows if rows != n else np_, 2 * h], strides_bytes=[np_ * 2, (rows if rows != n else np_) * np_ * 2], swizzle="none", l2="128B") if wtma else
         I._map(ab, [64, 1, 32], [np_, rows if rows != n else np_, 2 * h], [np_ * 2, (rows if rows != n else np_) * np_ * 2])),
        token_mask, gi, bi, ab, xs, None,
        n, np_, tj, tiles, int(np_ % 8 == 0), n, 1, 1e-5, n * d, d, 1, 1,
        0 if rows == n else rows,
        *([0, plan, None, None, None, 0] if plan is not None else []),   # K1Params stats_t + skip fields (TMN_K1_SKIP builds)
        *(I._map(w, [64, 32], [d, h], [d * 2]) for w in weights),
    ]
    param = T._launch_module().Struct(fields)
    grid = min(-(-tiles // mc) * mc, mb * num_sms(x.device.index) // mc * mc)
    kernel.launch((grid, 1, 1), (128 * (a * b // 64 + 1), 1, 1), [param], smem)


def front_ss(x, weights, token_mask, gi, bi, ab, xs, stages=4, cache=3, wait=1, bn=128):
    """Measurement: the D512 shared-A front (``h100_b200style_ss_regtune``, A from shared memory, n128 MMAs) at this width, with its
    host-packed weights and bf16 pair mask built per call."""
    import torch
    from . import h100_b200style_ss_regtune as R
    from ._h100_pack import owned_bf16_mask, pack_into_cuda

    n, d, h = x.shape[1], x.shape[-1], ab.shape[0] // 2
    w1 = x.new_empty((4 * h, d))
    pack_into_cuda(w1, *weights)
    pm = owned_bf16_mask(token_mask, n, x.device, x.shape[0])
    old = R._config
    R._config = lambda d_, backward: (128, stages, bn, 0, wait, cache)
    try:
        R.front(x, w1, pm, gi, bi, ab, xs)
    finally:
        R._config = old
