"""Backbone geometry and relative-position features of ProteinMPNN: the exact ``cdist`` KNN graph and its edge features."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from foldjet_engine.modules.mpnn._functional import MPNNLayerNorm, gather_neighbors, mpnn_sm80_unsupported, projection_input
from foldjet_engine.modules.primitives import BackendModule, wide


@dataclass(frozen=True)
class NeighborGraph:
    """Backbone-derived fixed-width neighbor graph.

    ``edge_features`` has shape ``[B, L, K, C]`` while ``neighbor_indices`` and ``edge_mask`` have shape ``[B, L, K]``. A zero in
    ``edge_mask`` marks a padded or otherwise invalid edge whose feature is guaranteed to be zero.
    """

    edge_features: torch.Tensor
    neighbor_indices: torch.Tensor
    edge_mask: torch.Tensor


def _virtual_cb(backbone: torch.Tensor) -> torch.Tensor:
    nitrogen, alpha_carbon, carbon = backbone[:, :, 0], backbone[:, :, 1], backbone[:, :, 2]
    n_to_ca = alpha_carbon - nitrogen
    ca_to_c = carbon - alpha_carbon
    cross = torch.cross(n_to_ca, ca_to_c, dim=-1)
    return alpha_carbon - 0.58273431 * cross + 0.56802827 * n_to_ca - 0.54067466 * ca_to_c


class RelativePositionEmbedding(BackendModule):
    """Embedding form of the source one-hot relative-position projection: one table row per edge plus the shared bias
    (``embedding(bucket) + bias``, the one-hot GEMM of the source written as a lookup).

    ``"triton"``: the same lookup, its backward's table / bias reduction on the Triton bucket reduction
    (``kernels/mpnn_relative_position``) instead of ATen's sorted ``embedding_dense_backward``. Range: a CUDA table of at most 512 rows
    and 128 channels, fp32 or bf16, with a bias of its dtype.
    """

    backends = ("pytorch", "triton", "cuda")

    #: The reduction privatises a whole table per program: the real table is 66 x 16.
    _MAX_BUCKETS = 512
    _MAX_WIDTH = 128

    def __init__(self, width: int, max_relative_offset: int = 32, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.max_relative_offset = max_relative_offset
        self.num_buckets = 2 * max_relative_offset + 2
        self.embedding = nn.Embedding(self.num_buckets, width)
        self.bias = nn.Parameter(torch.empty(width))
        self.reset_parameters()
        self.set_backend(backend)

    def reset_parameters(self) -> None:
        # Match nn.Linear(num_buckets, width), then store its transpose as a contiguous lookup table [bucket, channel].
        linear_layout = torch.empty(
            self.embedding.embedding_dim, self.num_buckets, device=self.embedding.weight.device, dtype=self.embedding.weight.dtype
        )
        nn.init.kaiming_uniform_(linear_layout, a=math.sqrt(5.0))
        bound = 1.0 / math.sqrt(self.num_buckets)
        with torch.no_grad():
            self.embedding.weight.copy_(linear_layout.T)
            self.bias.uniform_(-bound, bound)

    def _bucket(self, relative_offset: torch.Tensor, same_chain: torch.Tensor) -> torch.Tensor:
        return (
            torch.clamp(relative_offset + self.max_relative_offset, 0, 2 * self.max_relative_offset) * same_chain
            + (1 - same_chain) * (2 * self.max_relative_offset + 1)
        ).long()

    def _forward_pytorch(self, relative_offset: torch.Tensor, same_chain: torch.Tensor) -> torch.Tensor:
        return F.embedding(self._bucket(relative_offset, same_chain), self.embedding.weight) + self.bias

    def _supports_triton(self, relative_offset: torch.Tensor, same_chain: torch.Tensor) -> str | None:
        table, bias = self.embedding.weight, self.bias
        if relative_offset.device.type != "cuda" or table.device != relative_offset.device or bias.device != relative_offset.device:
            return "the Triton kernels run on CUDA tensors only"
        if relative_offset.numel() == 0:
            return "the bucket reduction needs a non-empty index"
        buckets, width = table.shape
        if not 0 < buckets <= self._MAX_BUCKETS or not 0 < width <= self._MAX_WIDTH:
            return f"table {tuple(table.shape)}: the reduction is built for at most {self._MAX_BUCKETS} rows and {self._MAX_WIDTH} channels"
        if table.dtype != bias.dtype or table.dtype not in {torch.float32, torch.bfloat16}:
            return f"table {table.dtype}, bias {bias.dtype}: the reduction takes an fp32 or bf16 table with a bias of its dtype"
        if not (table.is_contiguous() and bias.is_contiguous()):
            return "the table and the bias must be contiguous"
        return None

    def _forward_triton(self, relative_offset: torch.Tensor, same_chain: torch.Tensor) -> torch.Tensor:
        from foldjet_engine.kernels.mpnn_relative_position.triton import relative_position_embed_op

        bucket = self._bucket(relative_offset, same_chain).contiguous()
        return relative_position_embed_op(bucket, self.embedding.weight, self.bias, "triton")

    def _supports_cuda(self, relative_offset: torch.Tensor, same_chain: torch.Tensor) -> str | None:
        """A100: the same lookup, its backward's bucket reduction on the sm_80 one-hot matmul
        (``kernels/integrations/mpnn_msg_sm80.relative_position_embed``): a 16-channel table of at most 79 buckets."""
        from foldjet_engine.kernels.integrations import mpnn_msg_sm80

        why = mpnn_sm80_unsupported(relative_offset, mpnn_msg_sm80._relpos_loads) or self._supports_triton(relative_offset, same_chain)
        if why is not None:
            return why
        buckets, width = self.embedding.weight.shape
        if width != 16 or buckets > 79:
            return f"table {tuple(self.embedding.weight.shape)}: the sm_80 reduction is built for 16 channels and at most 79 buckets"
        return None

    def _forward_cuda(self, relative_offset: torch.Tensor, same_chain: torch.Tensor) -> torch.Tensor:
        from foldjet_engine.kernels.integrations import mpnn_msg_sm80

        bucket = self._bucket(relative_offset, same_chain).contiguous()
        return mpnn_msg_sm80.relative_position_embed(bucket, self.embedding.weight, self.bias)


class BackboneFeatures(BackendModule):
    """KNN-first geometric features with O(B*L*K) atom-pair work: the backbone -> the neighbour graph (:class:`NeighborGraph`).

    ``"triton"``: the KNN (exact top-k selection of the masked CA distances, one Triton kernel up to 4096 residues, a chunked two-kernel route beyond it on cards whose tables carry it (``knn_chunked``), else the ranking matrix and ATen's ``topk``; ties: lowest index first)
    and, after the neighbour indices, ONE fused kernel family (``kernels/mpnn_edge_features``) per edge tile: the 25 atom-pair
    distances, the 16-centre radial basis, the 416 -> 128 projection (the relative-position block as a gather of the precomputed
    ``(embedding + bias) @ W[:, :16].T`` rows), the LayerNorm and the edge-mask zeroing, with a backward (coordinate gradient included) that recomputes the radial basis for the weight gradient
    from the stored projection output (nothing ``[B, L, K, 416]``-sized is kept). Range: a CUDA fp32 / bf16 backbone, 16 radial
    centres, edge width 128, no projection bias, an fp32 / bf16 projection and LayerNorm affine, fp32 inputs without autocast or bf16
    (autocast or bf16 weights). ``edge_features`` is returned in the projection's operand dtype (bf16 under bf16 autocast, where the
    PyTorch LayerNorm returns fp32 that the next projection casts to bf16 anyway).
    """

    backends = ("pytorch", "triton")

    _pair_a: torch.Tensor
    _pair_b: torch.Tensor

    _PAIR_A = (1, 0, 2, 3, 4, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2)
    _PAIR_B = (1, 0, 2, 3, 4, 0, 2, 3, 4, 2, 3, 4, 2, 3, 2, 1, 1, 1, 1, 0, 0, 0, 4, 4, 3)

    def __init__(
        self,
        edge_width: int,
        position_width: int = 16,
        num_rbf: int = 16,
        k_neighbors: int = 30,
        coordinate_noise: float = 0.0,
        distance_epsilon: float = 0.0,
        *,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.distance_epsilon = distance_epsilon
        self.edge_width = edge_width
        self.position_width = position_width
        self.num_rbf = num_rbf
        self.k_neighbors = k_neighbors
        self.coordinate_noise = coordinate_noise
        self.relative_position = RelativePositionEmbedding(position_width)
        self.edge_projection = nn.Linear(position_width + num_rbf * 25, edge_width, bias=False)
        self.edge_norm = MPNNLayerNorm(edge_width)
        self.register_buffer("_pair_a", torch.tensor(self._PAIR_A, dtype=torch.long), persistent=False)
        self.register_buffer("_pair_b", torch.tensor(self._PAIR_B, dtype=torch.long), persistent=False)
        self.set_backend(backend)

    def _segment_ids(self, alpha_carbon: torch.Tensor, segment_lengths: torch.Tensor | None) -> torch.Tensor | None:
        if segment_lengths is None:
            return None
        if alpha_carbon.shape[0] != 1:
            raise ValueError(
                "segment_lengths is only supported for physical batch size 1; use a padded batch and residue_mask for multiple graphs"
            )
        lengths = segment_lengths.to(alpha_carbon.device)
        return torch.arange(lengths.numel(), device=alpha_carbon.device).repeat_interleave(lengths, output_size=alpha_carbon.shape[1])

    def _nearest_neighbors(
        self,
        alpha_carbon: torch.Tensor,
        residue_mask: torch.Tensor,
        segment_lengths: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact k nearest CA neighbours (masked and cross-segment pairs ranked last)."""
        length = alpha_carbon.shape[1]
        pair_mask = (residue_mask[:, None] * residue_mask[:, :, None]).to(alpha_carbon.dtype)  # a bool key mask is as good as a float one
        segment = self._segment_ids(alpha_carbon, segment_lengths)
        if segment is not None:
            pair_mask = pair_mask * (segment[:, None] == segment[None, :])
        distances = torch.cdist(alpha_carbon, alpha_carbon) * pair_mask
        row_max = distances.max(dim=-1, keepdim=True).values
        adjusted = distances + (1.0 - pair_mask) * (row_max + 100.0)
        distances, neighbor_indices = torch.topk(adjusted, min(self.k_neighbors, length), dim=-1, largest=False)
        edge_mask = torch.gather(pair_mask, 2, neighbor_indices)
        return distances, neighbor_indices, edge_mask

    def _nearest_neighbors_triton(
        self,
        alpha_carbon: torch.Tensor,
        residue_mask: torch.Tensor,
        segment_lengths: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The same k nearest CA neighbours (``neighbor_indices``, ``edge_mask``): the ranking matrix from one Triton pass, ATen's exact
        ``topk`` on it, the mask gathered by a second small kernel. Distances are the direct fp32 ones (the reference's ``cdist`` is a
        matmul form at this size), so a selection can differ from it only between neighbours whose distances agree to ~1e-3 A; ties
        among equal distances are ``torch.topk``'s, among the always-last masked pairs they are arbitrary as in the reference."""
        from foldjet_engine.kernels.mpnn_edge_features.triton.knn import (
            MAX_SELECT_LENGTH,
            adjusted_distances_op,
            edge_mask_op,
            knn_select_op,
        )

        length = alpha_carbon.shape[1]
        segment = self._segment_ids(alpha_carbon, segment_lengths)
        has_segment = segment is not None
        segment = segment.to(torch.int32) if has_segment else residue_mask.new_zeros(1, dtype=torch.int32)
        mask = residue_mask.to(torch.float32).contiguous()
        k = min(self.k_neighbors, length)
        if length <= MAX_SELECT_LENGTH and length >= 16:
            neighbor_indices = knn_select_op(alpha_carbon.contiguous(), mask, segment, has_segment, k)
            edge_mask = edge_mask_op(neighbor_indices, mask, segment, has_segment).to(alpha_carbon.dtype)
            return neighbor_indices, edge_mask
        from foldjet_engine.kernels.mpnn_edge_features.triton.knn_chunked import fits, knn_select_chunked_op, tuned_for_this_card

        if fits(alpha_carbon.shape[0], length, k) and tuned_for_this_card():
            neighbor_indices = knn_select_chunked_op(alpha_carbon.contiguous(), mask, segment, has_segment, k)
            edge_mask = edge_mask_op(neighbor_indices, mask, segment, has_segment).to(alpha_carbon.dtype)
            return neighbor_indices, edge_mask
        adjusted = adjusted_distances_op(alpha_carbon.contiguous(), mask, segment, has_segment)
        neighbor_indices = torch.topk(adjusted, min(self.k_neighbors, length), dim=-1, largest=False).indices
        edge_mask = edge_mask_op(neighbor_indices, mask, segment, has_segment).to(alpha_carbon.dtype)
        return neighbor_indices, edge_mask

    def _radial_basis(self, distances: torch.Tensor) -> torch.Tensor:
        centers = torch.linspace(2.0, 22.0, self.num_rbf, device=distances.device, dtype=wide(distances)).view(1, 1, 1, 1, -1)
        sigma = 20.0 / self.num_rbf
        return torch.exp(-(((distances.unsqueeze(-1) - centers) / sigma) ** 2))

    def _atoms(self, backbone: torch.Tensor, residue_mask: torch.Tensor) -> torch.Tensor:
        """Noised, residue-masked backbone with the virtual CB appended: ``[B, L, 5, 3]`` (N, CA, C, O, CB)."""
        if self.training and self.coordinate_noise > 0:
            backbone = backbone + self.coordinate_noise * torch.randn_like(backbone)
        return self._masked_atoms(backbone, residue_mask)

    @staticmethod
    def _masked_atoms(backbone: torch.Tensor, residue_mask: torch.Tensor) -> torch.Tensor:
        backbone = torch.where(residue_mask.bool().unsqueeze(-1).unsqueeze(-1), backbone, torch.zeros_like(backbone))
        return torch.cat((backbone, _virtual_cb(backbone).unsqueeze(2)), dim=2)

    def _supports_triton(
        self,
        backbone: torch.Tensor,
        residue_mask: torch.Tensor,
        residue_index: torch.Tensor,
        chain_index: torch.Tensor,
        segment_lengths: torch.Tensor | None = None,
    ) -> str | None:
        weight, norm = self.edge_projection.weight, self.edge_norm
        if backbone.device.type != "cuda" or weight.device != backbone.device or norm.weight.device != backbone.device:
            return "the Triton kernels run on CUDA tensors only"
        if self.distance_epsilon:
            return "the edge-feature kernel computes the exact distance norm (no distance epsilon)"
        if backbone.dim() != 4 or backbone.shape[2:] != (4, 3):
            return f"backbone {tuple(backbone.shape)}: the edge-feature kernel is built for [B, L, 4, 3] backbones"
        if backbone.dtype not in {torch.float32, torch.bfloat16}:
            return f"backbone {backbone.dtype}: the edge-feature kernel takes fp32 or bf16 coordinates"
        if torch.is_grad_enabled() and backbone.requires_grad and torch.are_deterministic_algorithms_enabled():
            return "the coordinate gradient scatters with fp32 atomic adds (not deterministic)"
        if self.edge_width != 128 or self.num_rbf != 16:
            return f"edge width {self.edge_width}, {self.num_rbf} radial centres: the kernel is built for 128 channels and 16 centres"
        if self.edge_projection.bias is not None:
            return "the edge projection of the kernel has no bias"
        if weight.dtype not in {torch.float32, torch.bfloat16} or norm.weight is None or norm.bias is None:
            return f"projection {weight.dtype}: the kernel takes an fp32 or bf16 projection and a LayerNorm with its affine"
        if norm.weight.dtype != norm.bias.dtype or norm.weight.dtype not in {torch.float32, torch.bfloat16}:
            return "the LayerNorm affine must be fp32 or bf16, weight and bias alike"
        if not (weight.is_contiguous() and norm.weight.is_contiguous() and norm.bias.is_contiguous()):
            return "the projection and the LayerNorm affine must be contiguous"
        if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16:
            return f"autocast {torch.get_autocast_dtype('cuda')}: the kernel takes bf16 autocast or none"
        if backbone.shape[0] * backbone.shape[1] * 15 >= 2**31 - 1:
            return "the kernel indexes atoms with 32-bit offsets (B * L * 15 < 2^31)"
        if residue_index.dtype.is_floating_point or chain_index.dtype.is_floating_point:
            return "residue_index and chain_index must be integer tensors"
        return None

    def _forward_triton(
        self,
        backbone: torch.Tensor,
        residue_mask: torch.Tensor,
        residue_index: torch.Tensor,
        chain_index: torch.Tensor,
        segment_lengths: torch.Tensor | None = None,
    ) -> NeighborGraph:
        from foldjet_engine.kernels.mpnn_edge_features.triton import backbone_atoms_op, edge_features_op

        if self.training and self.coordinate_noise > 0:
            backbone = backbone + self.coordinate_noise * torch.randn_like(backbone)
        if torch.is_grad_enabled() and backbone.requires_grad:
            atoms = self._masked_atoms(backbone, residue_mask).contiguous()  # autograd carries the virtual CB and the mask
        else:
            atoms = backbone_atoms_op(backbone.contiguous(), residue_mask.contiguous())
        neighbor_indices, edge_mask = self._nearest_neighbors_triton(atoms.detach()[:, :, 1], residue_mask, segment_lengths)
        weight = self.edge_projection.weight
        lowp = weight.dtype is torch.bfloat16 or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16)
        position = self.relative_position
        edge_features = edge_features_op(
            atoms,
            neighbor_indices.contiguous(),
            residue_index.contiguous(),
            chain_index.contiguous(),
            edge_mask.contiguous(),
            self._pair_a,
            self._pair_b,
            position.embedding.weight,
            position.bias,
            weight,
            self.edge_norm.weight,
            self.edge_norm.bias,
            self.edge_norm.eps,
            lowp,
        )
        return NeighborGraph(edge_features=edge_features, neighbor_indices=neighbor_indices, edge_mask=edge_mask)

    def _forward_pytorch(
        self,
        backbone: torch.Tensor,
        residue_mask: torch.Tensor,
        residue_index: torch.Tensor,
        chain_index: torch.Tensor,
        segment_lengths: torch.Tensor | None = None,
    ) -> NeighborGraph:
        """Build edge features and validity metadata for the backbone KNN graph."""
        atoms = self._atoms(backbone, residue_mask)
        ca_distances, neighbor_indices, edge_mask = self._nearest_neighbors(atoms[:, :, 1], residue_mask, segment_lengths)

        batch, length = atoms.shape[:2]
        neighbor_atoms = gather_neighbors(atoms.reshape(batch, length, 15), neighbor_indices).reshape(
            batch, length, neighbor_indices.shape[2], 5, 3
        )
        source = atoms[:, :, None, self._pair_a, :]
        target = neighbor_atoms[:, :, :, self._pair_b, :]
        if self.distance_epsilon:  # the original's sqrt(sum d^2 + eps) (it differs from the exact norm on the self edges, d = 0)
            pair_distances = torch.sqrt(((source - target) ** 2).sum(-1) + self.distance_epsilon)
        else:
            pair_distances = torch.linalg.vector_norm(source - target, dim=-1)
            pair_distances = torch.cat((ca_distances.unsqueeze(-1), pair_distances[..., 1:]), dim=-1)
        neighbor_residue_index = gather_neighbors(residue_index.unsqueeze(-1), neighbor_indices).squeeze(-1)
        neighbor_chain_index = gather_neighbors(chain_index.unsqueeze(-1), neighbor_indices).squeeze(-1)
        relative_offset = residue_index.unsqueeze(-1) - neighbor_residue_index
        same_chain = (chain_index.unsqueeze(-1) == neighbor_chain_index).long()
        position_features = self.relative_position(relative_offset, same_chain)

        weight = self.edge_projection.weight
        radial_features = self._radial_basis(pair_distances).flatten(start_dim=-2)
        if position_features.requires_grad and not pair_distances.requires_grad:
            # Fixed geometry: the radial block is a constant operand, so the two blocks project apart.
            edge_features = F.linear(position_features, weight[:, : self.position_width], self.edge_projection.bias)
            edge_features = edge_features + F.linear(projection_input(radial_features, weight), weight[:, self.position_width :])
        else:
            edge_features = self.edge_projection(projection_input(torch.cat((position_features, radial_features), dim=-1), weight))
        edge_features = self.edge_norm(edge_features)
        edge_features = torch.where(edge_mask.bool().unsqueeze(-1), edge_features, torch.zeros_like(edge_features))
        return NeighborGraph(edge_features=edge_features, neighbor_indices=neighbor_indices, edge_mask=edge_mask)


class CABackboneFeatures(BackendModule):
    """Calpha-only geometric features (dauparas ``CA_ProteinFeatures``): the Calpha trace -> the neighbour graph (:class:`NeighborGraph`).

    The edge of residue ``i`` to its ``k`` nearest neighbours ``j`` (Calpha distance, masked and padded residues ranked last) is

    * the relative-position embedding (16, the full model's),
    * nine 16-centre radial bases of the distances between the Calpha of ``i`` and of ``j`` and of the residues just before and just after each of
      them (``Ca_{i-1}``, ``Ca_i``, ``Ca_{i+1}`` against ``Ca_{j-1}``, ``Ca_j``, ``Ca_{j+1}``; the shifted copies are zero beyond the ends), and
    * seven orientation numbers: the direction of ``j`` in the local frame of ``i`` (3) and the quaternion of the frame of ``j`` in the frame of
      ``i`` (4), the frames built from the trace's own bonds (a Calpha-Calpha step outside 3.6-4.0 A is a chain break and contributes none),

    projected 167 -> ``edge_width`` and layer-normalised, as the full model's edge features are. Only the Calpha of a ``[B, L, 4, 3]`` backbone is
    read (the full model's interface, so the encoder, the decoder and every other child are the full model's and run on its backends).
    Reference mathematics; no Triton / CUDA form (a few elementwise passes per residue, a sliver of the encoder's time). Distances use the original's
    ``sqrt(sum d^2 + eps)``.
    """

    backends = ("pytorch",)

    def __init__(
        self,
        edge_width: int,
        position_width: int = 16,
        num_rbf: int = 16,
        k_neighbors: int = 48,
        coordinate_noise: float = 0.0,
        *,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.edge_width = edge_width
        self.position_width = position_width
        self.num_rbf = num_rbf
        self.k_neighbors = k_neighbors
        self.coordinate_noise = coordinate_noise
        self.relative_position = RelativePositionEmbedding(position_width)
        self.edge_projection = nn.Linear(position_width + num_rbf * 9 + 7, edge_width, bias=False)
        self.edge_norm = MPNNLayerNorm(edge_width)
        self.set_backend(backend)

    @staticmethod
    def _distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(((a - b) ** 2).sum(-1) + 1e-6)

    def _radial_basis(self, distances: torch.Tensor) -> torch.Tensor:
        centres = torch.linspace(2.0, 22.0, self.num_rbf, device=distances.device, dtype=distances.dtype)
        return torch.exp(-(((distances.unsqueeze(-1) - centres) / (20.0 / self.num_rbf)) ** 2))

    @staticmethod
    def _quaternions(rotation: torch.Tensor) -> torch.Tensor:
        diagonal = torch.diagonal(rotation, dim1=-2, dim2=-1)
        rxx, ryy, rzz = diagonal.unbind(-1)
        magnitudes = 0.5 * torch.sqrt(torch.abs(1 + torch.stack([rxx - ryy - rzz, -rxx + ryy - rzz, -rxx - ryy + rzz], -1)))
        signs = torch.sign(
            torch.stack(
                [rotation[..., 2, 1] - rotation[..., 1, 2], rotation[..., 0, 2] - rotation[..., 2, 0], rotation[..., 1, 0] - rotation[..., 0, 1]], -1
            )
        )
        w = torch.sqrt(F.relu(1 + diagonal.sum(-1, keepdim=True))) / 2.0
        return F.normalize(torch.cat((signs * magnitudes, w), -1), dim=-1)

    def _orientations(self, trace: torch.Tensor, neighbor_indices: torch.Tensor) -> torch.Tensor:
        """The seven orientation numbers per edge ``[B, L, K, 7]`` (the original's ``_orientations_coarse``, without the unused per-node angles)."""
        steps = trace[:, 1:] - trace[:, :-1]
        length = torch.linalg.vector_norm(steps, dim=-1)
        steps = steps * ((length > 3.6) & (length < 4.0)).unsqueeze(-1)  # a chain break is no bond
        unit = F.normalize(steps, dim=-1)
        u_2, u_1 = unit[:, :-2], unit[:, 1:-1]
        n_2 = F.normalize(torch.cross(u_2, u_1, dim=-1), dim=-1)
        o_1 = F.normalize(u_2 - u_1, dim=-1)
        frames = torch.stack((o_1, n_2, torch.cross(o_1, n_2, dim=-1)), 2).reshape(*o_1.shape[:2], 9)
        frames = F.pad(frames, (0, 0, 1, 2))  # [B, L, 9]
        neighbor_frames = gather_neighbors(frames, neighbor_indices).reshape(*neighbor_indices.shape, 3, 3)
        neighbor_trace = gather_neighbors(trace, neighbor_indices)
        frames = frames.reshape(*frames.shape[:2], 3, 3)
        local = torch.matmul(frames.unsqueeze(2), (neighbor_trace - trace.unsqueeze(2)).unsqueeze(-1)).squeeze(-1)
        relative = torch.matmul(frames.unsqueeze(2).transpose(-1, -2), neighbor_frames)
        return torch.cat((F.normalize(local, dim=-1), self._quaternions(relative)), dim=-1)

    def _supports_triton(self, *args, **kwargs) -> str | None:
        return "no Triton form: Calpha-only features run the reference statements"

    def _forward_pytorch(
        self,
        backbone: torch.Tensor,
        residue_mask: torch.Tensor,
        residue_index: torch.Tensor,
        chain_index: torch.Tensor,
        segment_lengths: torch.Tensor | None = None,
    ) -> NeighborGraph:
        if segment_lengths is not None:
            raise ValueError("segment_lengths is not supported for the Calpha-only features")
        mask = residue_mask.to(backbone.dtype)
        trace = backbone[:, :, 1] * mask.unsqueeze(-1)
        if self.training and self.coordinate_noise > 0:
            trace = trace + self.coordinate_noise * torch.randn_like(trace)
        _batch, length = trace.shape[:2]
        pair_mask = mask.unsqueeze(1) * mask.unsqueeze(2)
        distances = pair_mask * self._distances(trace.unsqueeze(1), trace.unsqueeze(2))
        row_max = distances.max(dim=-1, keepdim=True).values
        adjusted = distances + (1.0 - pair_mask) * row_max
        _, neighbor_indices = torch.topk(adjusted, min(self.k_neighbors, length), dim=-1, largest=False)
        edge_mask = torch.gather(pair_mask, 2, neighbor_indices)

        before = torch.zeros_like(trace)
        after = torch.zeros_like(trace)
        before[:, 1:] = trace[:, :-1]
        after[:, :-1] = trace[:, 1:]
        sources = (trace, before, after)
        neighbors = [gather_neighbors(each, neighbor_indices) for each in sources]
        radial = [self._radial_basis(self._distances(trace.unsqueeze(2), neighbors[0]))]
        for a, b in ((1, 1), (2, 2), (1, 0), (1, 2), (0, 1), (0, 2), (2, 1), (2, 0)):
            radial.append(self._radial_basis(self._distances(sources[a].unsqueeze(2), neighbors[b])))
        neighbor_residue_index = gather_neighbors(residue_index.unsqueeze(-1), neighbor_indices).squeeze(-1)
        neighbor_chain_index = gather_neighbors(chain_index.unsqueeze(-1), neighbor_indices).squeeze(-1)
        position = self.relative_position(
            residue_index.unsqueeze(-1) - neighbor_residue_index, (chain_index.unsqueeze(-1) == neighbor_chain_index).long()
        )
        features = torch.cat((position, *radial, self._orientations(trace, neighbor_indices)), dim=-1)
        edge_features = self.edge_norm(self.edge_projection(features))
        edge_features = torch.where(edge_mask.bool().unsqueeze(-1), edge_features, torch.zeros_like(edge_features))
        return NeighborGraph(edge_features=edge_features, neighbor_indices=neighbor_indices, edge_mask=edge_mask)
