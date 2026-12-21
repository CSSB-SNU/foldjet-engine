"""The geometric-vector-perceptron part of ESM-IF1: the backbone graph features and the GVP message-passing encoder, with the
parameter names of facebookresearch/esm (``esm/inverse_folding/{features,gvp_modules,gvp_encoder}.py``, MIT, which adapt
drorlab/gvp-pytorch, MIT, and jingraham/neurips19-graph-protein-design, MIT).

Where the original flattens the batch into one graph of ``torch_geometric`` edges, this is the dense layout ``[B, L, K]`` of the k
nearest neighbours with a validity mask: an edge the original removes (no coordinates at either end, or padding) is masked, and the
mean over a node's incoming edges is a ``scatter_add`` over the neighbour index divided by the count of valid ones, which is what
``MessagePassing(aggr="mean")`` does. The first GVP of every message is applied to the concatenation, as the original does.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from foldjet_engine.kernels import esm_if1_step as fused_ops


#: the vector projection of a GVP as one GEMM over all rows (False: ``nn.Linear`` on the transposed view, a broadcast-weight batched GEMM; the A/B scripts flip it)
FOLD_VECTOR_ROWS = True


def nan_to_num(t: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isfinite(t), t, torch.zeros((), dtype=t.dtype, device=t.device))


def norm(t: torch.Tensor, dim: int, eps: float = 1e-8, keepdim: bool = False) -> torch.Tensor:
    return torch.sqrt(torch.sum(torch.square(t), dim=dim, keepdim=keepdim) + eps)


def normalize(t: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return nan_to_num(t / norm(t, dim=dim, keepdim=True))


def rbf(values: torch.Tensor, v_min: float, v_max: float, n_bins: int = 16) -> torch.Tensor:
    centers = torch.linspace(v_min, v_max, n_bins, device=values.device, dtype=values.dtype)
    std = (v_max - v_min) / n_bins
    z = (values.unsqueeze(-1) - centers) / std
    return torch.exp(-(z**2))


def rotation_frames(coords: torch.Tensor) -> torch.Tensor:
    """Local frames ``[B, L, 3, 3]`` (rows e1, e2, e3) of the N, CA, C positions."""
    v1 = coords[:, :, 2] - coords[:, :, 1]
    v2 = coords[:, :, 0] - coords[:, :, 1]
    e1 = normalize(v1)
    u2 = v2 - e1 * torch.sum(e1 * v2, dim=-1, keepdim=True)
    e2 = normalize(u2)
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-2)


def to_local(vectors: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    """``vectors [B, L, C, 3]`` projected on each residue's frame."""
    return torch.einsum("blcj,blaj->blca", vectors, frames)


def dihedral_angles(coords: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """``[B, L, 3]`` phi, psi, omega (0 where undefined) of N, CA, C coordinates, as ``DihedralFeatures._dihedrals``."""
    batch = coords.shape[0]
    x = coords[:, :, :3].reshape(batch, -1, 3)
    d = F.normalize(x[:, 1:] - x[:, :-1], dim=-1)
    u2, u1, u0 = d[:, :-2], d[:, 1:-1], d[:, 2:]
    n2 = F.normalize(torch.cross(u2, u1, dim=-1), dim=-1)
    n1 = F.normalize(torch.cross(u1, u0, dim=-1), dim=-1)
    cos = torch.clamp((n2 * n1).sum(-1), -1 + eps, 1 - eps)
    angle = torch.sign((u2 * n1).sum(-1)) * torch.acos(cos)
    angle = F.pad(angle, (1, 2))
    return angle.reshape(batch, -1, 3)


def gvp_dihedrals(coords: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """``GVPInputFeaturizer._dihedrals``: cos / sin of the angles with the ``normalize`` of this file (NaN-safe)."""
    batch = coords.shape[0]
    x = torch.flatten(coords[:, :, :3], 1, 2)
    d = normalize(x[:, 1:] - x[:, :-1])
    u2, u1, u0 = d[:, :-2], d[:, 1:-1], d[:, 2:]
    n2 = normalize(torch.cross(u2, u1, dim=-1))
    n1 = normalize(torch.cross(u1, u0, dim=-1))
    cos = torch.clamp(torch.sum(n2 * n1, -1), -1 + eps, 1 - eps)
    angle = torch.sign(torch.sum(u2 * n1, -1)) * torch.acos(cos)
    angle = F.pad(angle, [1, 2]).reshape(batch, -1, 3)
    return torch.cat([torch.cos(angle), torch.sin(angle)], -1)


def node_features(coords: torch.Tensor, coord_mask: torch.Tensor, with_coord_mask: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """``GVPInputFeaturizer.get_node_features``: scalars ``[B, L, 6 (+1)]`` and vectors ``[B, L, 3, 3]``."""
    scalar = gvp_dihedrals(coords)
    if with_coord_mask:
        scalar = torch.cat([scalar, coord_mask.to(scalar.dtype).unsqueeze(-1)], dim=-1)
    ca = coords[:, :, 1]
    forward = normalize(ca[:, 1:] - ca[:, :-1])
    backward = normalize(ca[:, :-1] - ca[:, 1:])
    forward = F.pad(forward, [0, 0, 0, 1])
    backward = F.pad(backward, [0, 0, 1, 0])
    orientations = torch.stack([forward, backward], dim=-2)
    n, origin, c = coords[:, :, 0], coords[:, :, 1], coords[:, :, 2]
    c, n = normalize(c - origin), normalize(n - origin)
    bisector = normalize(c + n)
    perp = normalize(torch.cross(c, n, dim=-1))
    side = -bisector * math.sqrt(1 / 3) - perp * math.sqrt(2 / 3)
    return scalar, torch.cat([orientations, side.unsqueeze(-2)], dim=-2)


class Normalize(nn.Module):
    """The layer norm of ``DihedralFeatures`` (unbiased variance, ``eps`` added to the std)."""

    def __init__(self, features: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.epsilon = epsilon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(-1, keepdim=True)
        sigma = torch.sqrt(x.var(-1, keepdim=True) + self.epsilon)
        return self.gain * (x - mu) / (sigma + self.epsilon) + self.bias


class DihedralFeatures(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.node_embedding = nn.Linear(6, embed_dim, bias=True)
        self.norm_nodes = Normalize(embed_dim)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        angles = dihedral_angles(coords)
        return self.norm_nodes(self.node_embedding(torch.cat([torch.cos(angles), torch.sin(angles)], 2)))


def _norm_no_nan(x: torch.Tensor, axis: int = -1, keepdims: bool = False, eps: float = 1e-8, sqrt: bool = True) -> torch.Tensor:
    out = torch.sum(torch.square(x), axis, keepdims) + eps
    return torch.sqrt(out) if sqrt else out


class GVP(nn.Module):
    """Geometric Vector Perceptron on tuples ``(s [..., S], v [..., V, 3])`` (every GVP of ESM-IF1 has vector inputs)."""

    def __init__(self, in_dims, out_dims, h_dim=None, vector_gate=False, activations=(F.relu, torch.sigmoid), eps=1e-8) -> None:
        super().__init__()
        self.si, self.vi = in_dims
        self.so, self.vo = out_dims
        self.h_dim = h_dim or max(self.vi, self.vo)
        self.wh = nn.Linear(self.vi, self.h_dim, bias=False)
        self.ws = nn.Linear(self.h_dim + self.si, self.so)
        if self.vo:
            self.wv = nn.Linear(self.h_dim, self.vo, bias=False)
            if vector_gate:
                self.wg = nn.Linear(self.so, self.vo)
        self.vector_gate = vector_gate
        self.scalar_act, self.vector_act = activations
        self.eps = eps

    def forward(self, x):
        s, v = x
        # one GEMM over all rows: ``self.wh(v.transpose(-1, -2))`` hands torch a non-contiguous 5-D input, which it turns into a batched GEMM with the weight
        # broadcast to every edge (thousands of 513 x 513 products, 4.4 ms each for a 256-residue backbone, instead of one [3 * rows, 513] product)
        vt = v.transpose(-1, -2)
        if FOLD_VECTOR_ROWS:
            vh = F.linear(vt.reshape(-1, vt.shape[-1]), self.wh.weight).view(*vt.shape[:-1], self.h_dim)
        else:
            vh = self.wh(vt)
        vn = _norm_no_nan(vh, axis=-2, eps=self.eps)
        s = self.ws(torch.cat([s, vn], -1))
        if self.scalar_act:
            s = self.scalar_act(s)
        v = self.wv(vh).transpose(-1, -2)
        if self.vector_act:
            g = self.wg(s).unsqueeze(-1) if self.vector_gate else _norm_no_nan(v, axis=-1, keepdims=True, eps=self.eps)
            v = v * self.vector_act(g)
        return s, v


class GVPLayerNorm(nn.Module):
    """``gvp_modules.LayerNorm``: a layer norm on the scalars, the vectors rescaled to unit mean-square length."""

    def __init__(self, dims, eps: float = 1e-8) -> None:
        super().__init__()
        self.s, self.v = dims
        self.scalar_norm = nn.LayerNorm(self.s)
        self.eps = eps

    def forward(self, x):
        s, v = x
        vn = _norm_no_nan(v, axis=-1, keepdims=True, sqrt=False, eps=self.eps)
        nonzero = vn > 2 * self.eps
        vn = torch.sum(vn * nonzero, dim=-2, keepdim=True) / (self.eps + torch.sum(nonzero, dim=-2, keepdim=True))
        vn = torch.sqrt(vn + self.eps)
        return self.scalar_norm(s), nonzero * (v / vn)


_DENSE_AGGREGATE_BYTES = 1 << 30  # the incidence matrix of the deterministic aggregation, per call


class GVPConv(nn.Module):
    """The message function of a graph convolution (3 GVPs); ``forward`` aggregates the dense messages as a mean at the destination."""

    def __init__(self, dims, edge_dims, n_layers: int = 3, vector_gate: bool = False, eps: float = 1e-8, activations=(F.relu, torch.sigmoid)) -> None:
        super().__init__()
        si, vi = dims
        se, ve = edge_dims
        self.vo = dims[1]
        modules = [GVP((2 * si + se, 2 * vi + ve), dims, vector_gate=vector_gate, activations=activations)]
        modules += [GVP(dims, dims, vector_gate=vector_gate) for _ in range(n_layers - 2)]
        modules.append(GVP(dims, dims, activations=(None, None)))
        self.message_func = nn.Sequential(*modules)
        self.fused = False  # set by ESMIF1.connect: the aggregation on the segmented-sum kernel

    def forward(self, s, v, edge_s, edge_v, index, valid):
        """``s [B, L, S]``, ``v [B, L, V, 3]``, edge tensors ``[B, L, K, ...]``, ``index [B, L, K]`` (destination node), ``valid [B, L, K]``."""
        batch, length, k = index.shape
        flat = index.reshape(batch, -1)
        s_i = torch.gather(s, 1, flat.unsqueeze(-1).expand(-1, -1, s.shape[-1])).reshape(batch, length, k, -1)
        v_i = torch.gather(v.flatten(2), 1, flat.unsqueeze(-1).expand(-1, -1, v.shape[2] * 3)).reshape(batch, length, k, -1, 3)
        s_j = s.unsqueeze(2).expand(-1, -1, k, -1)
        v_j = v.unsqueeze(2).expand(-1, -1, k, -1, -1)
        out_s, out_v = self.message_func((torch.cat([s_j, edge_s, s_i], -1), torch.cat([v_j, edge_v, v_i], -2)))
        merged = torch.cat([out_s, out_v.flatten(-2)], -1) * valid.unsqueeze(-1).to(out_s.dtype)
        merged_flat = merged.reshape(batch, length * k, -1)
        weight = valid.reshape(batch, -1).to(merged.dtype)
        if self.fused and fused_ops.segment_mean_usable(merged_flat):
            # the same mean as a segmented sum over the edges sorted by destination (a fixed order too): one read of the messages instead of the dense GEMM below
            total = fused_ops.segment_mean(merged_flat, flat, weight, length)
            so = out_s.shape[-1]
            return total[..., :so], total[..., so:].reshape(batch, length, -1, 3)
        if batch * length * length * k * merged.element_size() <= _DENSE_AGGREGATE_BYTES:
            # the mean at the destination as one GEMM with the (0/1) incidence matrix: a fixed summation order, so the result is the same bits on every
            # run (``scatter_add_`` accumulates with atomics in whatever order the threads arrive: a bf16 decoder amplifies that into other sequences)
            incidence = torch.zeros(batch, length, length * k, dtype=merged.dtype, device=merged.device)
            incidence.scatter_(1, flat.unsqueeze(1), 1.0)
            total = torch.bmm(incidence, merged_flat)
            count = torch.bmm(incidence, weight.unsqueeze(-1)).squeeze(-1)
        else:  # a very long backbone: the incidence matrix would not fit, atomics instead
            total = torch.zeros(batch, length, merged.shape[-1], dtype=merged.dtype, device=merged.device)
            total.scatter_add_(1, flat.unsqueeze(-1).expand(-1, -1, merged.shape[-1]), merged_flat)
            count = torch.zeros(batch, length, dtype=merged.dtype, device=merged.device)
            count.scatter_add_(1, flat, weight)
        total = total / count.clamp(min=1).unsqueeze(-1)
        so = out_s.shape[-1]
        return total[..., :so], total[..., so:].reshape(batch, length, -1, 3)


class GVPConvLayer(nn.Module):
    def __init__(self, node_dims, edge_dims, vector_gate: bool = True, n_message: int = 3, n_feedforward: int = 2, eps: float = 1e-4) -> None:
        super().__init__()
        self.conv = GVPConv(node_dims, edge_dims, n_layers=n_message, vector_gate=vector_gate, eps=eps)
        self.norm = nn.ModuleList([GVPLayerNorm(node_dims, eps=eps) for _ in range(2)])
        hid = 4 * node_dims[0], 2 * node_dims[1]
        ff = [GVP(node_dims, hid, vector_gate=vector_gate)]
        ff += [GVP(hid, hid, vector_gate=vector_gate) for _ in range(n_feedforward - 2)]
        ff.append(GVP(hid, node_dims, activations=(None, None)))
        self.ff_func = nn.Sequential(*ff)

    def forward(self, s, v, edge_s, edge_v, index, valid):
        ds, dv = self.conv(s, v, edge_s, edge_v, index, valid)
        s, v = self.norm[0]((s + ds, v + dv))
        ds, dv = self.ff_func((s, v))
        return self.norm[1]((s + ds, v + dv))


class GVPGraphEmbedding(nn.Module):
    def __init__(self, top_k: int, node_dims, edge_dims) -> None:
        super().__init__()
        self.top_k_neighbors = top_k
        self.embed_node = nn.Sequential(GVP((7, 3), node_dims, activations=(None, None)), GVPLayerNorm(node_dims, eps=1e-4))
        self.embed_edge = nn.Sequential(GVP((34, 1), edge_dims, activations=(None, None)), GVPLayerNorm(edge_dims, eps=1e-4))
        self.embed_confidence = nn.Linear(16, node_dims[0])

    @staticmethod
    def neighbours(x: torch.Tensor, coord_mask: torch.Tensor, padding_mask: torch.Tensor, k: int, eps: float = 1e-8):
        """``GVPInputFeaturizer._dist``: distances, indices, coordinate mask of the k nearest (valid first, then by sequence distance)."""
        batch, length = x.shape[:2]
        coord_2d = coord_mask.unsqueeze(1) & coord_mask.unsqueeze(2)
        residue = ~padding_mask
        residue_2d = residue.unsqueeze(1) & residue.unsqueeze(2)
        dx = x.unsqueeze(1) - x.unsqueeze(2)
        d = coord_2d * norm(dx, dim=-1, eps=eps)
        seq = torch.arange(length, device=x.device)
        d_seq = (seq.unsqueeze(1) - seq.unsqueeze(0)).abs()
        adjusted = nan_to_num(d) + (~coord_2d) * (1e8 + d_seq * 1e6) + (~residue_2d) * 1e10
        kk = min(k, length)
        values, index = torch.topk(adjusted, kk, dim=-1, largest=False)
        return values, index, values < 5e7

    def forward(self, coords: torch.Tensor, coord_mask: torch.Tensor, padding_mask: torch.Tensor, confidence: torch.Tensor):
        with torch.no_grad():
            scalar, vector = node_features(coords, coord_mask)
            ca = coords[:, :, 1]
            dist, index, edge_ok = self.neighbours(ca, coord_mask, padding_mask, self.top_k_neighbors)
            batch, length, k = index.shape
            src = torch.arange(length, device=index.device).view(1, length, 1).expand(batch, length, k)
            delta = (src - index).to(torch.float32)
            frequency = torch.exp(torch.arange(0, 16, 2, dtype=torch.float32, device=index.device) * -(math.log(10000.0) / 16))
            angles = delta.unsqueeze(-1) * frequency
            pos = torch.cat((torch.cos(angles), torch.sin(angles)), -1).to(coords.dtype)
            d_rbf = rbf(dist, 0.0, 20.0)
            x_dest = torch.gather(ca, 1, index.reshape(batch, -1, 1).expand(-1, -1, 3)).reshape(batch, length, k, 3)
            vectors = ca.unsqueeze(2) - x_dest
            ok = edge_ok.unsqueeze(-1)
            mean = (vectors * ok).sum((1, 2), keepdim=True) / ok.sum((1, 2), keepdim=True)
            vectors = vectors * ok + mean * ~ok
            edge_s = nan_to_num(torch.cat([d_rbf, pos], dim=-1))
            edge_v = nan_to_num(normalize(vectors)).unsqueeze(-2)
            coord_dest = torch.gather(coord_mask, 1, index.reshape(batch, -1)).reshape(batch, length, k)
            edge_s = torch.cat(
                [edge_s, (~coord_mask).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, k, -1).to(edge_s.dtype), (~coord_dest).unsqueeze(-1).to(edge_s.dtype)],
                dim=-1,
            )
            valid = edge_ok
        node_s, node_v = self.embed_node((scalar, vector))
        edge = self.embed_edge((edge_s, edge_v))
        node_s = node_s + self.embed_confidence(rbf(confidence, 0.0, 1.0))
        return (node_s, node_v), edge, index, valid


class GVPEncoder(nn.Module):
    def __init__(self, top_k: int, node_scalar: int, node_vector: int, edge_scalar: int, edge_vector: int, layers: int) -> None:
        super().__init__()
        node_dims, edge_dims = (node_scalar, node_vector), (edge_scalar, edge_vector)
        self.embed_graph = GVPGraphEmbedding(top_k, node_dims, edge_dims)
        self.encoder_layers = nn.ModuleList(GVPConvLayer(node_dims, edge_dims) for _ in range(layers))

    def forward(self, coords, coord_mask, padding_mask, confidence):
        (s, v), (edge_s, edge_v), index, valid = self.embed_graph(coords, coord_mask, padding_mask, confidence)
        for layer in self.encoder_layers:
            s, v = layer(s, v, edge_s, edge_v, index, valid)
        return s, v
