"""LigandMPNN (``model_type="ligand_mpnn"``): ProteinMPNN with a ligand-atom context, teacher-forced scoring path.

Per residue the ``M`` nearest ligand atoms (``atom_context_num``, 25 or 16 in the released weights; chosen by the caller, as the original's
``featurize`` does) enter in two steps after the shared 3-layer encoder: a per-residue graph over its ligand atoms (``y_layers``, the
original's ``DecLayerJ``) and a residue <- ligand-atom message layer (``context_layers``, the original's ``DecLayer`` with ``2 * hidden``
inputs); the result is added to the encoder's node states, then the standard teacher-forced decoder (shared with
:class:`~foldjet_engine.modules.mpnn.module.ProteinMPNN`) runs. The autoregressive sampler, side-chain context, membrane and symmetry paths
of the original are not implemented.

Each module is a :class:`~foldjet_engine.modules.primitives.BackendModule`; ``_forward_pytorch`` is the reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from foldjet_engine import _switches as _sw
from foldjet_engine.modules.mpnn._functional import KERNEL_WIDTH, MPNNLayerNorm, bf16_projection_unsupported, lecun_normal_
from foldjet_engine.modules.mpnn.layers import NodeMessageUpdate, ResidualTransition
from foldjet_engine.modules.mpnn.module import EncodedMPNN, ProteinMPNN, ProteinMPNNConfig
from foldjet_engine.modules.primitives import BackendModule, random_input

#: Groups (19 categories incl. 0) and periods (8 incl. 0) of the elements 0 (unknown) .. 118: the original's ``periodic_table_features``.
_ELEMENT_GROUP = (
    0, 1, 18, 1, 2, 13, 14, 15, 16, 17, 18, 1, 2, 13, 14, 15, 16, 17, 18, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18,
)  # fmt: skip
_ELEMENT_PERIOD = (
    0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
)  # fmt: skip
NUM_ELEMENTS = 120  # the one-hot width of the element block (0 .. 119)
TYPE_FEATURES = NUM_ELEMENTS + 19 + 8  # 147


def _type_one_hot_table() -> torch.Tensor:
    """``[120, 147]``: the original's concatenated element / group / period one-hot of every element index (rows beyond 118 have group 0 and
    period 0 like element 0 would; the original indexes its table only up to 118)."""
    table = torch.zeros(NUM_ELEMENTS, TYPE_FEATURES)
    for element in range(NUM_ELEMENTS):
        group = _ELEMENT_GROUP[element] if element < len(_ELEMENT_GROUP) else 0
        period = _ELEMENT_PERIOD[element] if element < len(_ELEMENT_PERIOD) else 0
        table[element, element] = 1.0
        table[element, NUM_ELEMENTS + group] = 1.0
        table[element, NUM_ELEMENTS + 19 + period] = 1.0
    return table


def radial_basis(distances: torch.Tensor, num_rbf: int = 16, d_min: float = 2.0, d_max: float = 22.0) -> torch.Tensor:
    centres = torch.linspace(d_min, d_max, num_rbf, device=distances.device, dtype=distances.dtype)
    sigma = (d_max - d_min) / num_rbf
    return torch.exp(-(((distances.unsqueeze(-1) - centres) / sigma) ** 2))


def virtual_cb(n: torch.Tensor, ca: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    b, cc = ca - n, c - ca
    a = torch.cross(b, cc, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def local_frame_angles(n: torch.Tensor, ca: torch.Tensor, c: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The original's ``_make_angle_features``: the four direction features of ligand atoms ``y [B, L, M, 3]`` in the residue frame built
    from (N, CA, C) at CA -> ``[B, L, M, 4]``."""
    v1, v2 = n - ca, c - ca
    e1 = F.normalize(v1, dim=-1)
    u2 = v2 - e1 * (e1 * v2).sum(-1, keepdim=True)
    e2 = F.normalize(u2, dim=-1)
    e3 = torch.cross(e1, e2, dim=-1)
    frame = torch.stack((e1, e2, e3), dim=-1)  # [B, L, 3 (xyz), 3 (axis)]
    local = torch.einsum("blqp,blyq->blyp", frame, y - ca[:, :, None, :])
    rxy = torch.sqrt(local[..., 0] ** 2 + local[..., 1] ** 2 + 1e-8)
    rxyz = torch.norm(local, dim=-1) + 1e-8
    return torch.stack((local[..., 0] / rxy, local[..., 1] / rxy, rxy / rxyz, local[..., 2] / rxyz), dim=-1)


@dataclass(frozen=True)
class LigandMPNNConfig(ProteinMPNNConfig):
    """Architecture of :class:`LigandMPNN`; the released ``ligandmpnn_v_32_*_{25,16}`` weights are ``k_neighbors=32``, ``neighbor_scale=30``
    and ``atom_context_num`` 25 / 16."""

    k_neighbors: int = 32
    neighbor_scale: int | None = 30
    atom_context_num: int = 25
    num_rbf: int = 16
    context_depth: int = 2
    #: ``1e-6`` reproduces the original's ``sqrt(d^2 + eps)`` backbone distances (the PyTorch backend only; the edge-feature kernel takes the
    #: exact norm, which differs from it on the d = 0 self edges: ~1e-4 in the log-probabilities).
    distance_epsilon: float = 0.0


@dataclass(frozen=True)
class LigandContext:
    """Per-residue ligand-atom inputs: ``coordinates [B, L, M, 3]``, element ``types [B, L, M]`` (int, 0 .. 119) and ``mask [B, L, M]``
    (0 / 1; padded slots have mask 0)."""

    coordinates: torch.Tensor
    types: torch.Tensor
    mask: torch.Tensor


class LigandContextFeatures(BackendModule):
    """The ligand-atom features of the original's ``ProteinFeaturesLigand`` (everything after the backbone edge features): per residue and
    ligand atom the node feature ``V [B, L, M, W]`` (radial bases of the distances from N / CA / C / O / CB, the element embedding, four
    local-frame direction features -> projection -> LayerNorm) and the atom feature ``Y_nodes [B, L, M, W]`` (element one-hot projection ->
    LayerNorm); :meth:`pair_features` is the atom-pair feature ``Y_edges [B, L, M, M, W]`` (radial basis of the atom distances ->
    projection -> LayerNorm).

    The element one-hot (element / group / period, 147 wide) of the original's ``Linear(147, .)`` is a lookup here: the one-hot matmul with a
    fixed ``[120, 147]`` table, then a row gather (the same sums)."""

    backends = ("pytorch",)

    def __init__(self, width: int = 128, num_rbf: int = 16, type_width: int = 64, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.width, self.num_rbf, self.type_width = width, num_rbf, type_width
        self.type_projection = nn.Linear(TYPE_FEATURES, type_width, bias=True)
        self.node_projection = nn.Linear(5 * num_rbf + type_width + 4, width, bias=True)
        self.node_norm = MPNNLayerNorm(width)
        self.atom_projection = nn.Linear(TYPE_FEATURES, width, bias=False)
        self.pair_projection = nn.Linear(num_rbf, width, bias=False)
        self.pair_norm = MPNNLayerNorm(width)
        self.atom_norm = MPNNLayerNorm(width)
        self.register_buffer("type_table", _type_one_hot_table(), persistent=False)
        self.set_backend(backend)

    def type_lookup_table(self, projection: nn.Linear) -> torch.Tensor:
        """``[120, out]``: ``projection(one_hot_147(element))`` of every element."""
        return F.linear(self.type_table.to(projection.weight.dtype), projection.weight, projection.bias)

    def type_lookup(self, projection: nn.Linear, types: torch.Tensor) -> torch.Tensor:
        """``projection(one_hot_147(types))`` as a table lookup."""
        return F.embedding(types.long(), self.type_lookup_table(projection))

    def pair_features(self, ligand_coordinates: torch.Tensor) -> torch.Tensor:
        """The atom-pair feature ``[B, L, M, M, W]``: radial basis of the atom distances -> projection -> LayerNorm."""
        y = ligand_coordinates
        pair_distances = torch.sqrt(torch.sum((y[:, :, :, None, :] - y[:, :, None, :, :]) ** 2, -1) + 1e-6)
        return self.pair_norm(self.pair_projection(radial_basis(pair_distances, self.num_rbf)))

    def _forward_pytorch(
        self, backbone: torch.Tensor, ligand_coordinates: torch.Tensor, ligand_types: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, ca, c, o = (backbone[:, :, i] for i in range(4))
        cb = virtual_cb(n, ca, c)
        y = ligand_coordinates

        def rbf_to_atoms(a: torch.Tensor) -> torch.Tensor:
            return radial_basis(torch.sqrt(torch.sum((a[:, :, None, :] - y) ** 2, -1) + 1e-6), self.num_rbf)

        features = torch.cat(
            (
                rbf_to_atoms(n),
                rbf_to_atoms(ca),
                rbf_to_atoms(c),
                rbf_to_atoms(o),
                rbf_to_atoms(cb),
                self.type_lookup(self.type_projection, ligand_types),
                local_frame_angles(n, ca, c, y),
            ),
            dim=-1,
        )
        node_features = self.node_norm(self.node_projection(features))
        atom_features = self.atom_norm(self.type_lookup(self.atom_projection, ligand_types))
        return node_features, atom_features


class PackedContextProjection(BackendModule, nn.Linear):
    """The packed ``[query, edge]`` message projection of the ligand layers, applied by blocks: ``W_q x + b`` per node, ``W_e e`` per edge,
    summed (edges are the trailing axis ``-2`` of ``edge_features``)."""

    backends = ("pytorch",)

    def __init__(self, node_width: int, edge_width: int, hidden_width: int, *, backend: str = "pytorch") -> None:
        self.node_width, self.edge_width = node_width, edge_width
        super().__init__(node_width + edge_width, hidden_width, bias=True)
        self.set_backend(backend)

    def _forward_pytorch(self, query_nodes: torch.Tensor, edge_features: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        node = F.linear(query_nodes, weight[:, : self.node_width], self.bias).unsqueeze(-2)
        return node + F.linear(edge_features, weight[:, self.node_width :])


#: Backward of the ligand kernels: the Triton kernels (True) or the PyTorch recompute under autograd (False; the A/B reference).
_BACKWARD_KERNELS = _sw.ENV.get("FOLDJET_LIGAND_BACKWARD", "triton") != "pytorch"
#: Which ligand kernels run at all (the A/B switch of the step benchmark): a subset of {"message", "pair", "node"}.
_KERNELS = set(_sw.ENV.get("FOLDJET_LIGAND_KERNELS", "message,pair,node").split(","))
#: Training keeps the message kernel's ``pre`` / ``projected`` (2 x 2 bytes x 128 per edge row) so its backward does not recompute them:
#: "1" always, "0" never (default: 3% faster, 5 GiB more at 10k tokens on an H100), "auto" on sm90 and when they fit ``_SAVE_BYTES`` (the other cards' tables were tuned without it).
_SAVE_ACTIVATIONS = _sw.ENV.get("FOLDJET_LIGAND_SAVE", "0")
_SAVE_BYTES = 6 << 30


def _save_activations(x1: torch.Tensor) -> bool:
    if _SAVE_ACTIVATIONS == "0":
        return False
    if _SAVE_ACTIVATIONS == "1":
        return True
    return torch.cuda.get_device_capability(x1.device) == (9, 0) and x1.numel() * 4 <= _SAVE_BYTES


def _autocast_bf16() -> bool:
    return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16


def _message_reduce_reference(x1, x2, base, mask, w1, w2, b2, scale):
    """``reduced [G, 128]`` of ``ligand_message_reduce`` written in PyTorch (the recompute of its backward)."""
    edge = F.linear(x1, w1[:, 128:256]) if x2 is None else F.linear(x1, w1[:, 128:256]) + F.linear(x2, w1[:, 256:384])
    hidden = F.gelu(F.linear(F.gelu(base.unsqueeze(1) + edge), w2, b2)) * mask.unsqueeze(-1)
    return hidden.sum(1) / scale


class _LigandMessageReduce(torch.autograd.Function):
    """Forward: the Triton kernel (``kernels/mpnn_ligand_message``, nothing edge-sized saved beyond the inputs). Backward: the two backward
    kernels of that family, which recompute the forward; with ``FOLDJET_LIGAND_BACKWARD=pytorch`` :func:`_message_reduce_reference` under autograd."""

    @staticmethod
    def forward(ctx, x1, x2, base, mask, w1, w2, b2, scale):
        from foldjet_engine.kernels.mpnn_ligand_message.triton import ligand_message_reduce

        ctx.scale, ctx.autocast = scale, _autocast_bf16()
        if _BACKWARD_KERNELS and any(ctx.needs_input_grad) and _save_activations(x1):
            from foldjet_engine.kernels.mpnn_ligand_message.triton import ligand_message_reduce_saving

            reduced, (pre, projected) = ligand_message_reduce_saving(x1, x2, base, mask, w1, w2, b2, scale)
            ctx.save_for_backward(x1, x2, base, mask, w1, w2, b2, pre, projected)
            return reduced
        ctx.save_for_backward(x1, x2, base, mask, w1, w2, b2)
        return ligand_message_reduce(x1, x2, base, mask, w1, w2, b2, scale)

    @staticmethod
    def backward(ctx, grad):
        x1, x2, base, mask, w1, w2, b2, *saved = ctx.saved_tensors
        if _BACKWARD_KERNELS:
            from foldjet_engine.kernels.mpnn_ligand_message.triton import ligand_message_backward

            dx1, dx2, dbase, dw1, dw2, db2 = ligand_message_backward(
                x1, x2, base, mask, w1, w2, b2, grad, ctx.scale, saved=tuple(saved) if saved else None
            )
            return dx1, dx2, dbase, None, dw1.to(w1.dtype), dw2.to(w2.dtype), db2.to(b2.dtype), None
        wanted = [i for i in (0, 1, 2, 4, 5, 6) if ctx.needs_input_grad[i]]
        inputs = [x1, x2, base, mask, w1, w2, b2]
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=ctx.autocast):
            leaves = [t.detach().requires_grad_(i in wanted) if t is not None else None for i, t in enumerate(inputs)]
            out = _message_reduce_reference(*leaves, ctx.scale)
            grads = torch.autograd.grad(out, [leaves[i] for i in wanted], grad)
        result = [None] * 8
        for i, g in zip(wanted, grads, strict=False):
            result[i] = g
        return tuple(result)


def _pair_features_reference(coordinates, w_pair, gamma, beta, w_y, b_y, eps):
    """The atom-pair chain of ``ligand_pair_features`` in PyTorch: ``[B, L, M, M, 128]``."""
    d = torch.sqrt(torch.sum((coordinates[:, :, :, None, :] - coordinates[:, :, None, :, :]) ** 2, -1) + 1e-6)
    normed = F.layer_norm(F.linear(radial_basis(d), w_pair), (w_pair.shape[0],), gamma, beta, eps)
    return F.linear(normed, w_y, b_y)


class _LigandPairFeatures(torch.autograd.Function):
    """Forward: ``kernels/mpnn_ligand_pair`` (the four statements in one kernel), returned as ``consumers`` handles of the one tensor, so that
    the backward receives each consumer's gradient apart and the backward kernel sums them as it reads (autograd would write their sum first).
    Backward: that kernel, or a PyTorch recompute under autograd (parameter gradients only: the coordinates are data)."""

    @staticmethod
    def forward(ctx, coordinates, w_pair, gamma, beta, w_y, b_y, eps, consumers):
        from foldjet_engine.kernels.mpnn_ligand_pair.triton import ligand_pair_features

        ctx.save_for_backward(coordinates, w_pair, gamma, beta, w_y, b_y)
        ctx.eps, ctx.autocast = eps, _autocast_bf16()
        out = ligand_pair_features(coordinates, w_pair, gamma, beta, w_y, b_y, eps)
        return (out,) if consumers == 1 else tuple(out.view(out.shape) for _ in range(consumers))

    @staticmethod
    def backward(ctx, *grads_out):
        coordinates, *params = ctx.saved_tensors
        if _BACKWARD_KERNELS:
            from foldjet_engine.kernels.mpnn_ligand_pair.triton import ligand_pair_features_backward

            dw_pair, dgamma, dbeta, dw_y, db_y = ligand_pair_features_backward(coordinates, *params[:3], params[3], grads_out, ctx.eps)
            return None, dw_pair.to(params[0].dtype), dgamma.to(params[1].dtype), dbeta.to(params[2].dtype), dw_y.to(params[3].dtype), db_y.to(params[4].dtype), None, None
        wanted = [i for i in range(1, 6) if ctx.needs_input_grad[i]]
        grad = sum(grads_out[1:], grads_out[0])
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=ctx.autocast):
            leaves = [t.detach().requires_grad_(True) for t in params]
            out = _pair_features_reference(coordinates, *leaves, ctx.eps)
            grads = torch.autograd.grad(out, [leaves[i - 1] for i in wanted], grad)
        result = [None] * 8
        for i, g in zip(wanted, grads, strict=False):
            result[i] = g
        return tuple(result)


def _node_features_reference(backbone, coordinates, types, type_table, w_node, b_node, gamma, beta, w_ctx, b_ctx, eps):
    """The residue / ligand-atom feature chain of ``ligand_node_features`` in PyTorch: ``[B, L, M, 128]``."""
    n, ca, c, o = (backbone[:, :, i] for i in range(4))
    cb = virtual_cb(n, ca, c)

    def rbf(a):
        return radial_basis(torch.sqrt(torch.sum((a[:, :, None, :] - coordinates) ** 2, -1) + 1e-6))

    features = torch.cat(
        (rbf(n), rbf(ca), rbf(c), rbf(o), rbf(cb), F.embedding(types.long(), type_table), local_frame_angles(n, ca, c, coordinates)), dim=-1
    )
    normed = F.layer_norm(F.linear(features, w_node, b_node), (w_node.shape[0],), gamma, beta, eps)
    return F.linear(normed, w_ctx, b_ctx)


class _LigandNodeFeatures(torch.autograd.Function):
    """Forward: ``kernels/mpnn_ligand_node``. Backward: a PyTorch recompute under autograd (parameter / table gradients only)."""

    @staticmethod
    def forward(ctx, backbone, coordinates, types, type_table, w_node, b_node, gamma, beta, w_ctx, b_ctx, eps):
        from foldjet_engine.kernels.mpnn_ligand_node.triton import ligand_node_features

        ctx.save_for_backward(backbone, coordinates, types, type_table, w_node, b_node, gamma, beta, w_ctx, b_ctx)
        ctx.eps, ctx.autocast = eps, _autocast_bf16()
        return ligand_node_features(backbone, coordinates, types, type_table, w_node, b_node, gamma, beta, w_ctx, b_ctx, eps)

    @staticmethod
    def backward(ctx, grad):
        backbone, coordinates, types, *params = ctx.saved_tensors
        wanted = [i for i in range(3, 10) if ctx.needs_input_grad[i]]
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=ctx.autocast):
            leaves = [t.detach().requires_grad_(True) for t in params]
            out = _node_features_reference(backbone, coordinates, types, *leaves, ctx.eps)
            grads = torch.autograd.grad(out, [leaves[i - 3] for i in wanted], grad)
        result = [None] * 11
        for i, g in zip(wanted, grads, strict=False):
            result[i] = g
        return tuple(result)


class LigandMessageLayer(BackendModule):
    """One ligand layer: the original's ``DecLayerJ`` (``edge_width = hidden``: atoms <- atom pairs, masked sum over the second atom) or
    ``DecLayer(hidden, 2 * hidden)`` (``edge_width = 2 * hidden``: residue <- its ligand atoms). Both are a node message
    (:class:`NodeMessageUpdate`: ``norm(x + dropout(sum_k mask_k W_3 gelu(W_2 gelu(W_1 [x, e_k])) / scale))``) then a residual transition
    with the row mask, the same update as the ProteinMPNN decoder layer with a dense edge set instead of a gathered one.

    ``edge_features`` is one tensor ``[..., K, E]`` or, for the context layer, the pair ``(a, b)`` of its two ``[..., K, E / 2]`` halves
    (the concatenation is only formed by the reference).

    ``"triton"``: the edge GEMM, GELU, hidden projection, GELU and masked sum as one kernel (``kernels/mpnn_ligand_message``, the node-side
    block of the first projection a GEMM beside it), then the output projection, dropout, residual norm, transition and row mask as the one
    ``kernels/mpnn_transition`` kernel the decoder layers use. Training: the same forward, the first kernel's backward as two kernels.
    Range: CUDA, width 128, at most 128 ligand atoms, bf16 (``master`` fp32 parameters under bf16 autocast), a 0 / 1 edge mask, no
    determinism flag needed.
    """

    backends = ("pytorch", "triton")
    backend_versions: ClassVar[dict[str, int]] = {"triton": 2}

    def __init__(self, width: int, edge_width: int, dropout: float, neighbor_scale: int, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.neighbor_scale = neighbor_scale
        self.node_message = NodeMessageUpdate(PackedContextProjection(width, edge_width, width), width, width, dropout)
        self.node_transition = ResidualTransition(width, dropout)
        self.set_backend(backend)

    def _forward_pytorch(
        self,
        node_states: torch.Tensor,
        edge_features: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        row_mask: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        """``node_states [..., W]``, ``edge_features [..., K, E]``, ``row_mask [...]``, ``edge_mask [..., K]`` (floats)."""
        if isinstance(edge_features, tuple):
            edge_features = torch.cat([edge_features[0], edge_features[1].to(edge_features[0].dtype)], -1)
        preactivation = self.node_message.input_projection(node_states, edge_features)
        node_states = self.node_message(node_states, preactivation, edge_mask, self.neighbor_scale)
        return self.node_transition(node_states, row_mask)

    def _supports_triton(self, node_states, edge_features, row_mask, edge_mask) -> str | None:
        parts = edge_features if isinstance(edge_features, tuple) else (edge_features,)
        if not (node_states.is_cuda and all(p.is_cuda for p in parts)):
            return "the Triton kernels run on CUDA tensors only"
        projection, hidden = self.node_message.input_projection, self.node_message.hidden_projection
        width = KERNEL_WIDTH
        if projection.weight.shape != (width, width + width * len(parts)) or hidden.weight.shape != (width, width):
            return "the ligand message kernel is built for width 128 and one 128-wide edge block per input tensor"
        if any(p.shape[-1] != width for p in parts) or node_states.shape[-1] != width:
            return "the ligand message kernel takes [..., 128] node and edge features"
        atoms = parts[0].shape[-2]
        if not 0 < atoms <= 128 or parts[0].numel() == 0 or parts[0].numel() >= 2**31 - 4096:
            return f"{atoms} atoms per group: the ligand message kernel takes 1 to 128 within 32-bit offsets"
        if tuple(edge_mask.shape) != tuple(parts[0].shape[:-1]) or edge_mask.requires_grad:
            return "edge_mask must be a constant of the edge features' leading shape"
        why = bf16_projection_unsupported(projection.weight, projection.bias, hidden.weight, hidden.bias)
        if why is not None:
            return why
        return self.node_transition._supports_triton(node_states, row_mask)

    def _forward_triton(self, node_states, edge_features, row_mask, edge_mask) -> torch.Tensor:
        from foldjet_engine.kernels.mpnn_transition.triton import residual_transition

        if "message" not in _KERNELS:
            return self._forward_pytorch(node_states, edge_features, row_mask, edge_mask)
        x1, x2 = edge_features if isinstance(edge_features, tuple) else (edge_features, None)
        message, transition = self.node_message, self.node_transition
        projection, hidden = message.input_projection, message.hidden_projection
        lead, atoms = x1.shape[:-2], x1.shape[-2]
        groups = x1.numel() // (atoms * KERNEL_WIDTH)
        base = F.linear(node_states, projection.weight[:, :KERNEL_WIDTH], projection.bias)
        reduced = _LigandMessageReduce.apply(
            x1.reshape(groups, atoms, KERNEL_WIDTH),
            None if x2 is None else x2.reshape(groups, atoms, KERNEL_WIDTH),
            base.reshape(groups, KERNEL_WIDTH),
            edge_mask.reshape(groups, atoms),
            projection.weight,
            hidden.weight,
            hidden.bias,
            float(self.neighbor_scale),
        )
        bias_scale = edge_mask.sum(dim=-1) / self.neighbor_scale
        norm = transition.norm
        return residual_transition(
            node_states,
            transition.expand_projection.weight,
            transition.expand_projection.bias,
            transition.output_projection.weight,
            transition.output_projection.bias,
            norm.weight,
            norm.bias,
            eps=norm.eps,
            probability=transition.dropout.p if transition.training else 0.0,
            row_mask=row_mask,
            out_dtype=torch.float32 if _autocast_bf16() else node_states.dtype,
            message=reduced.reshape(*lead, KERNEL_WIDTH),
            message_weight=message.output_projection.weight,
            message_bias=message.output_projection.bias,
            message_scale=bias_scale,
            message_gamma=message.norm.weight,
            message_beta=message.norm.bias,
        )


#: Under torch.compile with grad enabled, the "triton" backend runs the reference composition up to this many residue rows (batch * length).
TRITON_COMPILED_TRAIN_ROWS = 1024


class LigandMPNN(ProteinMPNN):
    """LigandMPNN scoring: :class:`ProteinMPNN` (backbone features, 3 encoder layers, decoder, output) plus the ligand context.

    ``encode_backbone`` takes the ligand context (:class:`LigandContext`, or ``None`` for no ligand: one fully masked atom, which the
    original also evaluates through its context layers); ``score_sequence`` is ProteinMPNN's. The ``"pytorch"`` backend is the
    reference; the shared encoder / decoder layers keep their own ``"triton"`` backends.
    """

    # history: docs/version_history/modules.mpnn.ligand.md
    version = 1  # human-managed: bump when a change alters this class's accuracy or speed results
    backend_versions: ClassVar[dict[str, int]] = {"triton": 5}

    def __init__(self, config: LigandMPNNConfig | None = None, *, backend: str = "pytorch") -> None:
        config = config or LigandMPNNConfig()
        super().__init__(config)
        width, scale = config.hidden_width, config.neighbor_scale or config.k_neighbors
        if config.node_width != width or config.edge_width != width:
            raise ValueError("LigandMPNN takes node = edge = hidden width")
        self.backbone_features.distance_epsilon = config.distance_epsilon
        self.backbone_features.coordinate_noise = 0.0  # the training noise is drawn once in encode_backbone (backbone and ligand atoms)
        self.ligand_features = LigandContextFeatures(width, config.num_rbf)
        self.context_node_projection = nn.Linear(width, width, bias=True)  # W_v
        self.context_input_projection = nn.Linear(width, width, bias=True)  # W_c
        self.atom_node_projection = nn.Linear(width, width, bias=True)  # W_nodes_y
        self.atom_pair_projection = nn.Linear(width, width, bias=True)  # W_edges_y
        self.context_output_projection = nn.Linear(width, width, bias=False)  # V_C
        self.context_output_norm = MPNNLayerNorm(width)  # V_C_norm
        self.context_dropout = nn.Dropout(config.dropout)
        self.atom_layers = nn.ModuleList(
            [LigandMessageLayer(width, width, config.dropout, scale) for _ in range(config.context_depth)]
        )
        self.context_layers = nn.ModuleList(
            [LigandMessageLayer(width, 2 * width, config.dropout, scale) for _ in range(config.context_depth)]
        )
        for layer in (
            self.context_node_projection,
            self.context_input_projection,
            self.atom_node_projection,
            self.atom_pair_projection,
            self.context_output_projection,
            self.ligand_features.type_projection,
            self.ligand_features.node_projection,
            self.ligand_features.atom_projection,
            self.ligand_features.pair_projection,
        ):
            lecun_normal_(layer)
        self.set_backend(backend)

    def set_backend(self, backend: str = "pytorch"):
        super().set_backend(backend)
        for layer in (*getattr(self, "atom_layers", ()), *getattr(self, "context_layers", ())):  # the layer drives its message children
            for sub in layer.modules():
                if sub is not layer and isinstance(sub, BackendModule):
                    sub.set_backend("pytorch")
        return self

    @staticmethod
    def _no_ligand(backbone: torch.Tensor) -> LigandContext:
        batch, length = backbone.shape[:2]
        return LigandContext(
            backbone.new_zeros(batch, length, 1, 3),
            torch.zeros(batch, length, 1, dtype=torch.long, device=backbone.device),
            backbone.new_zeros(batch, length, 1),
        )

    def _supports_triton(self, backbone: torch.Tensor, *args, **kwargs) -> str | None:
        if backbone.device.type != "cuda":
            return "the Triton kernels run on CUDA tensors only"
        c = self.config
        if (c.node_width, c.edge_width, c.hidden_width) != (128, 128, 128):
            return "the message kernels are built for node / edge / hidden width 128"
        coordinates = kwargs.get("ligand_coordinates")
        if coordinates is not None and not 0 < coordinates.shape[2] <= 128:
            return f"{coordinates.shape[2]} ligand atoms per residue: the ligand kernels take 1 to 128"
        features = self.ligand_features
        if features.node_projection.weight.shape != (128, 5 * features.num_rbf + features.type_width + 4) or features.num_rbf != 16:
            return "the ligand node kernel is built for 16 radial centres and 64 type channels"
        return bf16_projection_unsupported(
            features.pair_projection.weight, self.atom_pair_projection.weight, self.atom_pair_projection.bias, features.pair_norm.weight,
            features.node_projection.weight, features.node_projection.bias, features.node_norm.weight, features.type_projection.weight,
            self.context_node_projection.weight, self.context_node_projection.bias,
        )

    def _forward_triton(self, backbone: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # compiled training of short inputs: the reference composition under inductor beats the kernels up to TRITON_COMPILED_TRAIN_ROWS
        # residue rows (RTX 5090, CUDA graph: 2.0 vs 3.1 ms at 64, 10.9 vs 12.2 ms at 1024, 39.6 vs 37.7 ms at 4096), at about twice the memory.
        # Those are triton backend 1; with backend 2 the kernels are ahead at 1024 (10.0 vs 10.4 ms) and still behind at 512 (6.4 vs 5.4 ms).
        rows = backbone.shape[0] * backbone.shape[1]
        if not (torch.compiler.is_compiling() and torch.is_grad_enabled() and rows <= TRITON_COMPILED_TRAIN_ROWS):
            return self._forward_pytorch(backbone, *args, **kwargs)  # the composition; the children run their "triton" backends
        switched = [(module, module.backend) for module in self.modules() if isinstance(module, BackendModule)]
        for module, _ in switched:
            module.backend = "pytorch"
        try:
            return self._forward_pytorch(backbone, *args, **kwargs)
        finally:
            for module, backend in switched:
                module.backend = backend

    def _supports_cuda(self, *args, **kwargs) -> str | None:
        return "LigandMPNN has no hand-written CUDA backend (Triton only)"

    def ligand_context(
        self, encoder_nodes: torch.Tensor, backbone: torch.Tensor, residue_mask: torch.Tensor, ligand: LigandContext | None,
        shared: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The ligand-context update of the encoder's node states: ``h + norm(V_C(context layers))``.

        ``shared`` = ``(set_atoms [U, M], atom_index [B, L, M])`` of :func:`~foldjet_engine.modules.mpnn.ligand_share.share_ligand_context`:
        the atom-pair features and atom layers run on the ``U`` distinct atom sets (shape ``[1, U, M]``) instead of every residue, and each
        context layer reads a residue's atom states through ``atom_index``."""
        ligand = ligand or self._no_ligand(backbone)
        if self.backend == "triton":  # the ligand kernels give parameter gradients only: coordinates, types and the mask are data (no coordinate gradient through the ligand features)
            ligand = LigandContext(ligand.coordinates.detach(), ligand.types, ligand.mask.detach())
            backbone = backbone.detach()
        dtype = encoder_nodes.dtype
        atom_mask = ligand.mask.to(dtype)
        # the atom side: what the atom-pair features and the atom layers see -- every residue's atoms, or one representative per distinct set
        atom_side, atom_side_mask = ligand, atom_mask
        if shared is not None:
            set_atoms, atom_index = shared
            atoms = ligand.mask.shape[-1]
            if set_atoms.ndim != 2 or set_atoms.shape[1] != atoms or atom_index.shape != ligand.mask.shape:
                raise ValueError("ligand_set_atoms [U, M] / ligand_atom_index [B, L, M] do not match the ligand inputs")
            sets, slots = set_atoms.shape[0], set_atoms.flatten()
            atom_side = LigandContext(
                ligand.coordinates.reshape(-1, 3).index_select(0, slots).reshape(1, sets, atoms, 3),
                ligand.types.reshape(-1).index_select(0, slots).reshape(1, sets, atoms),
                ligand.mask.reshape(-1).index_select(0, slots).reshape(1, sets, atoms),
            )
            atom_side_mask = atom_side.mask.to(dtype)
        pair_mask = atom_side_mask[:, :, :, None] * atom_side_mask[:, :, None, :]
        if self.backend == "triton" and "node" in _KERNELS:
            features = self.ligand_features
            type_table = features.type_lookup_table(features.type_projection)
            context_edges = _LigandNodeFeatures.apply(
                backbone, ligand.coordinates, ligand.types, type_table, features.node_projection.weight, features.node_projection.bias,
                features.node_norm.weight, features.node_norm.bias, self.context_node_projection.weight, self.context_node_projection.bias,
                features.node_norm.eps,
            )
            # the atom feature depends on the element only: the chain on the 120 elements, then a row gather
            atom_table = self.atom_node_projection(features.atom_norm(features.type_lookup_table(features.atom_projection)))
            atom_nodes = F.embedding(atom_side.types.long(), atom_table)
        else:
            residue_atom_features, atom_features = self.ligand_features(backbone, ligand.coordinates, ligand.types)
            context_edges = self.context_node_projection(residue_atom_features)  # W_v
            if shared is not None:
                atom_features = atom_features.flatten(0, 2).index_select(0, slots).reshape(1, sets, atoms, -1)
            atom_nodes = self.atom_node_projection(atom_features)
        context_nodes = self.context_input_projection(encoder_nodes)  # W_c
        depth = len(self.atom_layers)
        if self.backend == "triton" and "pair" in _KERNELS:  # the pair chain, its W_edges_y included, as one kernel
            features = self.ligand_features
            atom_pairs = _LigandPairFeatures.apply(
                atom_side.coordinates, features.pair_projection.weight, features.pair_norm.weight, features.pair_norm.bias,
                self.atom_pair_projection.weight, self.atom_pair_projection.bias, features.pair_norm.eps,
                depth if torch.is_grad_enabled() else 1,  # one handle per layer only for a backward: compile copies the extra handles
            )
        else:
            atom_pairs = (self.atom_pair_projection(self.ligand_features.pair_features(atom_side.coordinates)),) * depth
        row_mask = residue_mask.to(dtype)
        triton = self.backend == "triton"
        if len(atom_pairs) < depth:
            atom_pairs = atom_pairs * depth
        for atom_layer, context_layer, pairs in zip(self.atom_layers, self.context_layers, atom_pairs, strict=False):
            atom_nodes = atom_layer(atom_nodes, pairs, atom_side_mask, pair_mask)
            residue_atoms = atom_nodes
            if shared is not None:  # each residue's slot takes its atom's state (a masked slot takes a masked, zero, one)
                residue_atoms = atom_nodes.to(context_edges.dtype).flatten(0, 2).index_select(0, atom_index.flatten())
                residue_atoms = residue_atoms.reshape(*atom_index.shape, atom_nodes.shape[-1])
            context_edges_in = (context_edges, residue_atoms) if triton else torch.cat([context_edges, residue_atoms.to(context_edges.dtype)], -1)
            context_nodes = context_layer(context_nodes, context_edges_in, row_mask, atom_mask)
        update = self.context_output_projection(context_nodes)
        return encoder_nodes + self.context_output_norm(self.context_dropout(update))

    def encode_backbone(
        self,
        backbone: torch.Tensor,
        residue_mask: torch.Tensor,
        residue_index: torch.Tensor,
        chain_index: torch.Tensor,
        segment_lengths: torch.Tensor | None = None,
        *,
        ligand_coordinates: torch.Tensor | None = None,
        ligand_types: torch.Tensor | None = None,
        ligand_mask: torch.Tensor | None = None,
        ligand_set_atoms: torch.Tensor | None = None,
        ligand_atom_index: torch.Tensor | None = None,
        checkpoint_layers: bool = False,
    ) -> EncodedMPNN:
        """``ligand_coordinates [B, L, M, 3]``, ``ligand_types [B, L, M]`` (element index 0 .. 118) and ``ligand_mask [B, L, M]`` of the
        ``M`` nearest ligand atoms of every residue; all ``None``: no ligand.

        ``ligand_set_atoms`` / ``ligand_atom_index`` (:func:`~foldjet_engine.modules.mpnn.ligand_share.share_ligand_context`, of these very
        ligand tensors) share the atom-atom stack between residues with the same atoms. Used in inference only (eval mode, grad disabled);
        otherwise ignored: in training every residue has its own coordinate noise and dropout, and a gradient through the representative
        would not reach the other residues' coordinates."""
        if (ligand_set_atoms is None) != (ligand_atom_index is None):
            raise ValueError("pass ligand_set_atoms and ligand_atom_index together")
        shared = None
        if ligand_set_atoms is not None and ligand_coordinates is not None and not self.training and not torch.is_grad_enabled():
            shared = (ligand_set_atoms, ligand_atom_index)
        ligand = None if ligand_coordinates is None else LigandContext(ligand_coordinates, ligand_types, ligand_mask)
        if self.training and self.config.coordinate_noise > 0:  # the original perturbs X and Y alike
            noise = self.config.coordinate_noise
            backbone = backbone + noise * torch.randn_like(backbone)
            if ligand is not None:
                ligand = LigandContext(ligand.coordinates + noise * torch.randn_like(ligand.coordinates), ligand.types, ligand.mask)
        encoded = super().encode_backbone(
            backbone, residue_mask, residue_index, chain_index, segment_lengths, checkpoint_layers=checkpoint_layers
        )
        node_states = self.ligand_context(encoded.node_states, backbone, residue_mask, ligand, shared)
        return EncodedMPNN(
            node_states=node_states,
            edge_states=encoded.edge_states,
            neighbor_indices=encoded.neighbor_indices,
            residue_mask=encoded.residue_mask,
            edge_mask=encoded.edge_mask,
            _owner_id=encoded._owner_id,
            _module_training=encoded._module_training,
            _training_messages=encoded._training_messages,
        )

    def _forward_pytorch(  # type: ignore[override]
        self,
        backbone: torch.Tensor,
        sequence: torch.Tensor,
        residue_mask: torch.Tensor,
        residue_index: torch.Tensor,
        chain_index: torch.Tensor,
        decoding_order: torch.Tensor,
        patch_index: torch.Tensor,
        segment_lengths: torch.Tensor | None = None,
        *,
        ligand_coordinates: torch.Tensor | None = None,
        ligand_types: torch.Tensor | None = None,
        ligand_mask: torch.Tensor | None = None,
        ligand_set_atoms: torch.Tensor | None = None,
        ligand_atom_index: torch.Tensor | None = None,
        fixed_decoding_order_length: int | torch.Tensor = 0,
        checkpoint_layers: bool = False,
        return_log_prob: bool = False,
    ) -> torch.Tensor:
        """Logits ``[B, 21, L]`` (or log-probabilities ``[B, L, 21]``) of the teacher-forced scoring path (the original's ``score`` with
        ``use_sequence=True``)."""
        encoded = self.encode_backbone(
            backbone, residue_mask, residue_index, chain_index, segment_lengths, ligand_coordinates=ligand_coordinates, ligand_types=ligand_types,
            ligand_mask=ligand_mask, ligand_set_atoms=ligand_set_atoms, ligand_atom_index=ligand_atom_index, checkpoint_layers=checkpoint_layers,
        )
        return self.score_sequence(
            encoded,
            sequence,
            decoding_order,
            patch_index,
            fixed_decoding_order_length=fixed_decoding_order_length,
            checkpoint_layers=checkpoint_layers,
            return_log_prob=return_log_prob,
        )

    def make_inputs(self, *, length, samples, depth, dtype, device, generator, stream=None) -> dict:
        """:meth:`ProteinMPNN.make_inputs` plus ``atom_context_num`` ligand atoms per residue: random points within ~6 A of the residue's CA,
        random element indices 1 .. 118, about a fifth of the slots masked (the first slot of every residue is valid)."""
        inputs = super().make_inputs(length=length, samples=samples, depth=depth, dtype=dtype, device=device, generator=generator, stream=stream)
        atoms = self.config.atom_context_num
        offsets = random_input((samples, length, atoms, 3), dtype=torch.float32, device=device, generator=generator)
        inputs["ligand_coordinates"] = (inputs["backbone"][:, :, 1:2].float() + 6.0 * offsets).to(dtype)
        inputs["ligand_types"] = torch.randint(1, 119, (samples, length, atoms), device=device, generator=generator)
        mask = (torch.rand((samples, length, atoms), device=device, generator=generator) < 0.8).to(dtype)
        mask[:, :, 0] = 1.0
        inputs["ligand_mask"] = mask
        return inputs
