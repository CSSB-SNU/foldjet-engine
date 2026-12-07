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

from foldjet_engine.modules.mpnn._functional import MPNNLayerNorm, lecun_normal_
from foldjet_engine.modules.mpnn.layers import NodeMessageUpdate, ResidualTransition
from foldjet_engine.modules.mpnn.module import EncodedMPNN, ProteinMPNN, ProteinMPNNConfig
from foldjet_engine.modules.primitives import BackendModule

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
    local-frame direction features -> projection -> LayerNorm), the atom feature ``Y_nodes [B, L, M, W]`` (element one-hot projection ->
    LayerNorm) and the atom-pair feature ``Y_edges [B, L, M, M, W]`` (radial basis of the atom distances -> projection -> LayerNorm).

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

    def type_lookup(self, projection: nn.Linear, types: torch.Tensor) -> torch.Tensor:
        """``projection(one_hot_147(types))`` as a table lookup."""
        table = F.linear(self.type_table.to(projection.weight.dtype), projection.weight, projection.bias)
        return F.embedding(types.long(), table)

    def _forward_pytorch(
        self, backbone: torch.Tensor, ligand_coordinates: torch.Tensor, ligand_types: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        pair_distances = torch.sqrt(torch.sum((y[:, :, :, None, :] - y[:, :, None, :, :]) ** 2, -1) + 1e-6)
        pair_features = self.pair_norm(self.pair_projection(radial_basis(pair_distances, self.num_rbf)))
        atom_features = self.atom_norm(self.type_lookup(self.atom_projection, ligand_types))
        return node_features, atom_features, pair_features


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


class LigandMessageLayer(BackendModule):
    """One ligand layer: the original's ``DecLayerJ`` (``edge_width = hidden``: atoms <- atom pairs, masked sum over the second atom) or
    ``DecLayer(hidden, 2 * hidden)`` (``edge_width = 2 * hidden``: residue <- its ligand atoms). Both are a node message
    (:class:`NodeMessageUpdate`: ``norm(x + dropout(sum_k mask_k W_3 gelu(W_2 gelu(W_1 [x, e_k])) / scale))``) then a residual transition
    with the row mask, the same update as the ProteinMPNN decoder layer with a dense edge set instead of a gathered one."""

    backends = ("pytorch",)
    backend_versions: ClassVar[dict[str, int]] = {}

    def __init__(self, width: int, edge_width: int, dropout: float, neighbor_scale: int, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.neighbor_scale = neighbor_scale
        self.node_message = NodeMessageUpdate(PackedContextProjection(width, edge_width, width), width, width, dropout)
        self.node_transition = ResidualTransition(width, dropout)
        self.set_backend(backend)

    def _forward_pytorch(
        self, node_states: torch.Tensor, edge_features: torch.Tensor, row_mask: torch.Tensor, edge_mask: torch.Tensor
    ) -> torch.Tensor:
        """``node_states [..., W]``, ``edge_features [..., K, E]``, ``row_mask [...]``, ``edge_mask [..., K]`` (floats)."""
        preactivation = self.node_message.input_projection(node_states, edge_features)
        node_states = self.node_message(node_states, preactivation, edge_mask, self.neighbor_scale)
        return self.node_transition(node_states, row_mask)


class LigandMPNN(ProteinMPNN):
    """LigandMPNN scoring: :class:`ProteinMPNN` (backbone features, 3 encoder layers, decoder, output) plus the ligand context.

    ``encode_backbone`` takes the ligand context (:class:`LigandContext`, or ``None`` for no ligand: one fully masked atom, which the
    original also evaluates through its context layers); ``score_sequence`` is ProteinMPNN's. The ``"pytorch"`` backend is the
    reference; the shared encoder / decoder layers keep their own ``"triton"`` backends.
    """

    version = 1
    backend_versions: ClassVar[dict[str, int]] = {}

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
        return None

    def _supports_cuda(self, *args, **kwargs) -> str | None:
        return "LigandMPNN has no hand-written CUDA backend (Triton only)"

    def ligand_context(
        self, encoder_nodes: torch.Tensor, backbone: torch.Tensor, residue_mask: torch.Tensor, ligand: LigandContext | None
    ) -> torch.Tensor:
        """The ligand-context update of the encoder's node states: ``h + norm(V_C(context layers))``."""
        ligand = ligand or self._no_ligand(backbone)
        dtype = encoder_nodes.dtype
        atom_mask = ligand.mask.to(dtype)
        pair_mask = atom_mask[:, :, :, None] * atom_mask[:, :, None, :]
        residue_atom_features, atom_features, pair_features = self.ligand_features(backbone, ligand.coordinates, ligand.types)
        context_edges = self.context_node_projection(residue_atom_features)  # W_v
        context_nodes = self.context_input_projection(encoder_nodes)  # W_c
        atom_nodes = self.atom_node_projection(atom_features)
        atom_pairs = self.atom_pair_projection(pair_features)
        row_mask = residue_mask.to(dtype)
        for atom_layer, context_layer in zip(self.atom_layers, self.context_layers):
            atom_nodes = atom_layer(atom_nodes, atom_pairs, atom_mask, pair_mask)
            context_nodes = context_layer(
                context_nodes, torch.cat([context_edges, atom_nodes.to(context_edges.dtype)], -1), row_mask, atom_mask
            )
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
        ligand: LigandContext | None = None,
        checkpoint_layers: bool = False,
    ) -> EncodedMPNN:
        if self.training and self.config.coordinate_noise > 0:  # the original perturbs X and Y alike
            noise = self.config.coordinate_noise
            backbone = backbone + noise * torch.randn_like(backbone)
            if ligand is not None:
                ligand = LigandContext(ligand.coordinates + noise * torch.randn_like(ligand.coordinates), ligand.types, ligand.mask)
        encoded = super().encode_backbone(
            backbone, residue_mask, residue_index, chain_index, segment_lengths, checkpoint_layers=checkpoint_layers
        )
        node_states = self.ligand_context(encoded.node_states, backbone, residue_mask, ligand)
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
        ligand: LigandContext | None = None,
        fixed_decoding_order_length: int | torch.Tensor = 0,
        checkpoint_layers: bool = False,
        return_log_prob: bool = False,
    ) -> torch.Tensor:
        """Logits ``[B, 21, L]`` (or log-probabilities ``[B, L, 21]``) of the teacher-forced scoring path (the original's ``score`` with
        ``use_sequence=True``)."""
        encoded = self.encode_backbone(
            backbone, residue_mask, residue_index, chain_index, segment_lengths, ligand=ligand, checkpoint_layers=checkpoint_layers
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
