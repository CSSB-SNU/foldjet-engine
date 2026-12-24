"""One program per atom: the geometric / topological features of its K neighbours, a two-layer MLP, the embeddings and a
LayerNorm, ending in the pair tensor. The torch path materialises 73 feature channels and a dozen intermediates per pair.

features (73): rbf(d_now) 32 | rbf(d_in) * both 32 | clamp(dv / 4, +-3) 3 | both, bonded, same_res, same_chain, min(d_now / 10, 3),
               min(d_in / 10, 3) * both
pair = LN( W2 silu(W1 feats + b1) + b2 + seq_emb[off] + sep_emb[sep] + W_ref [rbf(d_ref) * known, known] + b_ref )"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rbf(d, col):
    # 32 Gaussians: 24 near (0.8 .. 5 A, width 0.18), 8 far (5 .. 20 A, width 2)
    near = col < 24
    centre = tl.where(near, 0.8 + col * (4.2 / 23), 5.0 + (col - 24) * (15.0 / 7))
    width = tl.where(near, 0.18, 2.0)
    z = (d[:, None] - centre[None, :]) / width[None, :]
    return tl.exp(-z * z)


@triton.jit
def _kernel(
    x_ptr, xin_ptr, obs_ptr, res_ptr, chain_ptr, seq_ptr, ref_ptr, refok_ptr, bnbr_ptr, excl_ptr, exsep_ptr, nbr_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr, wr_ptr, br_ptr, seqemb_ptr, sepemb_ptr, lnw_ptr, lnb_ptr, out_ptr,
    P: tl.constexpr, K: tl.constexpr, M: tl.constexpr, E: tl.constexpr, DP: tl.constexpr, CLIP: tl.constexpr,
    BK: tl.constexpr, BE: tl.constexpr,
):
    atom = tl.program_id(0).to(tl.int64)
    base = atom // P * P
    j = tl.arange(0, BK)
    in_k = j < K
    other = base + tl.load(nbr_ptr + atom * K + j, mask=in_k, other=0).to(tl.int64)
    xyz = tl.arange(0, 4)  # tile sides are powers of two: column 3 is masked
    is3 = xyz < 3
    here = tl.load(x_ptr + atom * 3 + xyz, mask=is3, other=0.0)
    dv = tl.load(x_ptr + other[:, None] * 3 + xyz[None, :], mask=in_k[:, None] & is3[None, :], other=0.0) - here[None, :]
    d_now = tl.sqrt(tl.sum(dv * dv, axis=1))
    dv_in = tl.load(xin_ptr + other[:, None] * 3 + xyz[None, :], mask=in_k[:, None] & is3[None, :], other=0.0) - tl.load(xin_ptr + atom * 3 + xyz, mask=is3, other=0.0)[None, :]
    d_in = tl.sqrt(tl.sum(dv_in * dv_in, axis=1))
    both = tl.where((tl.load(obs_ptr + atom) != 0) & (tl.load(obs_ptr + other, mask=in_k, other=0) != 0), 1.0, 0.0)

    m = tl.arange(0, 8)
    mine = tl.load(bnbr_ptr + atom * M + m, mask=m < M, other=-1)
    local = (other - base)
    bonded = tl.sum(tl.where(local[:, None] == mine[None, :], 1, 0), axis=1) > 0
    res_i = tl.load(res_ptr + atom)
    chain_i = tl.load(chain_ptr + atom)
    same_res = res_i == tl.load(res_ptr + other, mask=in_k, other=-1)
    same_chain = chain_i == tl.load(chain_ptr + other, mask=in_k, other=-1)

    # feature columns, 128 wide (73 used)
    c = tl.arange(0, 128)
    near_now = _rbf(d_now, tl.arange(0, 32))
    near_in = _rbf(d_in, tl.arange(0, 32)) * both[:, None]
    low = tl.arange(0, 32)
    dv3 = tl.minimum(tl.maximum(dv / 4.0, -3.0), 3.0)
    tail = tl.arange(0, 16)  # columns 64 .. 79
    t = tl.zeros((BK, 16), tl.float32)
    t = tl.where(tail[None, :] == 0, tl.sum(tl.where(xyz[None, :] == 0, dv3, 0.0), axis=1)[:, None], t)
    t = tl.where(tail[None, :] == 1, tl.sum(tl.where(xyz[None, :] == 1, dv3, 0.0), axis=1)[:, None], t)
    t = tl.where(tail[None, :] == 2, tl.sum(tl.where(xyz[None, :] == 2, dv3, 0.0), axis=1)[:, None], t)
    t = tl.where(tail[None, :] == 3, both[:, None], t)
    t = tl.where(tail[None, :] == 4, tl.where(bonded, 1.0, 0.0)[:, None], t)
    t = tl.where(tail[None, :] == 5, tl.where(same_res, 1.0, 0.0)[:, None], t)
    t = tl.where(tail[None, :] == 6, tl.where(same_chain, 1.0, 0.0)[:, None], t)
    t = tl.where(tail[None, :] == 7, tl.minimum(d_now / 10.0, 3.0)[:, None], t)
    t = tl.where(tail[None, :] == 8, (tl.minimum(d_in / 10.0, 3.0) * both)[:, None], t)

    # W1 is [DP, 73]: three GEMMs over the column blocks 0-31, 32-63, 64-79
    out = tl.arange(0, DP)
    w_now = tl.load(w1_ptr + out[None, :] * 73 + low[:, None]).to(tl.bfloat16)
    w_in = tl.load(w1_ptr + out[None, :] * 73 + 32 + low[:, None]).to(tl.bfloat16)
    w_tail = tl.load(w1_ptr + out[None, :] * 73 + 64 + tail[:, None], mask=tail[:, None] < 9, other=0.0).to(tl.bfloat16)
    h = tl.dot(near_now.to(tl.bfloat16), w_now) + tl.dot(near_in.to(tl.bfloat16), w_in) + tl.dot(t.to(tl.bfloat16), w_tail)
    h = h + tl.load(b1_ptr + out)[None, :]
    h = h / (1.0 + tl.exp(-h))  # SiLU
    w2 = tl.load(w2_ptr + out[None, :] * DP + out[:, None]).to(tl.bfloat16)
    pair = tl.dot(h.to(tl.bfloat16), w2) + tl.load(b2_ptr + out)[None, :]

    # sequence offset and bond-separation embeddings
    off = tl.load(seq_ptr + other, mask=in_k, other=0) - tl.load(seq_ptr + atom)
    off = tl.minimum(tl.maximum(off, -CLIP), CLIP) + CLIP
    off = tl.where(same_chain, off, 2 * CLIP + 1)
    pair += tl.load(seqemb_ptr + off[:, None] * DP + out[None, :])
    e = tl.arange(0, BE)
    excl = tl.load(excl_ptr + atom * E + e, mask=e < E, other=-1)
    exsep = tl.load(exsep_ptr + atom * E + e, mask=e < E, other=0)
    sep = tl.sum(tl.where(local[:, None] == excl[None, :], exsep[None, :], 0), axis=1)
    pair += tl.load(sepemb_ptr + sep[:, None] * DP + out[None, :])

    # reference distances of two atoms of one residue (33 columns: 32 rbf + known)
    dr = tl.load(ref_ptr + other[:, None] * 3 + xyz[None, :], mask=in_k[:, None] & is3[None, :], other=0.0) - tl.load(ref_ptr + atom * 3 + xyz, mask=is3, other=0.0)[None, :]
    d_ref = tl.sqrt(tl.sum(dr * dr, axis=1))
    known = tl.where(same_res & (tl.load(refok_ptr + atom) != 0) & (tl.load(refok_ptr + other, mask=in_k, other=0) != 0), 1.0, 0.0)
    f_ref = _rbf(d_ref, tl.arange(0, 32)) * known[:, None]
    wr = tl.load(wr_ptr + out[None, :] * 33 + low[:, None]).to(tl.bfloat16)
    wr_known = tl.load(wr_ptr + out * 33 + 32)
    pair += tl.dot(f_ref.to(tl.bfloat16), wr) + known[:, None] * wr_known[None, :] + tl.load(br_ptr + out)[None, :]

    mean = tl.sum(pair, axis=1) / DP
    centred = pair - mean[:, None]
    var = tl.sum(centred * centred, axis=1) / DP
    pair = centred * tl.rsqrt(var + 1e-5)[:, None] * tl.load(lnw_ptr + out)[None, :] + tl.load(lnb_ptr + out)[None, :]
    tl.store(out_ptr + (atom * K + j)[:, None] * DP + out[None, :], pair.to(out_ptr.dtype.element_ty), mask=in_k[:, None])


@torch.compiler.disable
def atom_pair_features_fwd(x, x_in, obs, res, chain, seq, ref_xyz, ref_ok, bonded, excl, excl_sep, nbr, weights, *, clip: int,
                           num_warps: int = 4):
    """x, x_in, ref_xyz [B, P, 3] fp32; obs, ref_ok [B, P] bool; res, chain, seq [B, P], bonded [B, P, M<=8], excl, excl_sep
    [B, P, E], nbr [B, P, K] int64; weights = (w1 [DP, 73], b1, w2 [DP, DP], b2, w_ref [DP, 33], b_ref, seq_emb, sep_emb,
    ln_weight, ln_bias). Returns pair [B, P, K, DP] bf16."""
    B, P, K = nbr.shape
    M, E, DP = bonded.shape[2], excl.shape[2], weights[0].shape[0]
    out = torch.empty((B, P, K, DP), dtype=torch.bfloat16, device=x.device)
    flat = [t.contiguous() for t in (x, x_in)]
    _kernel[(B * P,)](
        flat[0], flat[1], obs.contiguous().view(torch.uint8), res.contiguous(), chain.contiguous(), seq.contiguous(),
        ref_xyz.contiguous(), ref_ok.contiguous().view(torch.uint8), bonded.contiguous(), excl.contiguous(), excl_sep.contiguous(),
        nbr.contiguous(), *[w.contiguous() for w in weights], out,
        P=P, K=K, M=M, E=E, DP=DP, CLIP=clip, BK=max(16, 1 << (K - 1).bit_length()), BE=max(16, 1 << (E - 1).bit_length()),
        num_warps=num_warps,
    )
    return out
