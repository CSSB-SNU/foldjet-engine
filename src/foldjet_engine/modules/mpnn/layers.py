"""Message-passing layers of ProteinMPNN: packed projections, the node / edge message MLPs, the transition, encoder and decoder layers.

Each is a :class:`~foldjet_engine.modules.primitives.BackendModule`; ``_forward_pytorch`` is the reference.
"""

from __future__ import annotations

from typing import ClassVar, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from foldjet_engine.modules.mpnn._functional import (
    _INT32_MAX,
    KERNEL_WIDTH,
    EdgeLayerNorm,
    MPNNLayerNorm,
    _flat_neighbor_indices,
    bf16_parameter_dtype_unsupported,
    bf16_projection_unsupported,
    gather_neighbors,
    lecun_normal_,
    mpnn_sm80_unsupported,
    mpnn_triton_unsupported,
    project_packed_neighbor_inputs,
    projection_input,
)
from foldjet_engine.modules.primitives import BackendModule


class PackedEncoderProjection(BackendModule, nn.Linear):
    """Single packed ``[query, edge, neighbor]`` message projection, applied by blocks (the neighbour block gathered after its GEMM)."""

    backends = ("pytorch",)

    def __init__(self, node_width: int, edge_width: int, hidden_width: int, *, backend: str = "pytorch") -> None:
        self.node_width = node_width
        self.edge_width = edge_width
        super().__init__(2 * node_width + edge_width, hidden_width, bias=True)
        self.set_backend(backend)

    def _forward_pytorch(
        self,
        query_nodes: torch.Tensor,
        edge_features: torch.Tensor,
        neighbor_nodes: torch.Tensor,
        neighbor_indices: torch.Tensor,
    ) -> torch.Tensor:
        return project_packed_neighbor_inputs(
            query_nodes, edge_features, neighbor_nodes, neighbor_indices, self, self.node_width, self.edge_width
        )

    def edge_only(self, edge_features: torch.Tensor) -> torch.Tensor:
        """The projection when the node states are zero (encoder layer 0 in training): the edge block plus the bias."""
        start = self.node_width
        stop = start + self.edge_width
        return F.linear(edge_features, self.weight[:, start:stop], self.bias)


def _decoder_edge_inputs(
    projection: PackedDecoderProjection,
    edge_states: torch.Tensor,
    neighbor_indices: torch.Tensor,
    future_mask: torch.Tensor,
    past_mask: torch.Tensor,
    *tensors: torch.Tensor,
) -> str | None:
    """Why the decoder-preactivation kernels (``kernels/mpnn_decoder_preact``) cannot take these inputs, or ``None``: CUDA bf16 contiguous
    edge states ``[B, L, K, 128]`` with K <= 128 (48 neighbours, or L of a shorter chain), int64 contiguous neighbour indices of their
    leading shape, constant masks with one value per edge,
    node tensors ``[B, L, 128]`` on the same device, a packed weight of width 128 with bf16 (or, under bf16 autocast, fp32 / bf16) dtype."""
    if not (edge_states.is_cuda and neighbor_indices.is_cuda and future_mask.is_cuda and past_mask.is_cuda):
        return "the Triton kernels run on CUDA tensors only"
    if edge_states.dtype is not torch.bfloat16 or edge_states.dim() != 4 or edge_states.shape[-1] != KERNEL_WIDTH:
        return f"edge states {edge_states.dtype} {tuple(edge_states.shape)}: the decoder kernels take bf16 [B, L, K, {KERNEL_WIDTH}]"
    if not 0 < edge_states.shape[-2] <= 128:
        return f"{edge_states.shape[-2]} neighbours: the decoder kernels are built for 1 to 128"
    if not edge_states.is_contiguous() or not 0 < edge_states.numel() <= _INT32_MAX:
        return "the edge states must be contiguous, non-empty and within 32-bit offsets"
    lead = tuple(edge_states.shape[:-1])
    if neighbor_indices.dtype is not torch.long or tuple(neighbor_indices.shape) != lead or not neighbor_indices.is_contiguous():
        return "the neighbour indices must be contiguous int64 of the edge states' leading shape"
    for name, mask in (("future", future_mask), ("past", past_mask)):
        if mask.numel() != edge_states.numel() // KERNEL_WIDTH or mask.requires_grad:
            return f"the {name} mask must be a constant with one value per edge"
        if mask.dtype is torch.float64:
            return f"the {name} mask is float64: the decoder kernels read fp32 / bf16 / bool masks"
    for t in tensors:
        if t.device != edge_states.device or t.dim() != 3 or tuple(t.shape[:2]) != lead[:2] or t.shape[-1] != KERNEL_WIDTH:
            return f"node tensor {tuple(t.shape)}: the decoder kernels take [B, L, {KERNEL_WIDTH}] matching the edge states"
    weight = projection.weight
    if tuple(weight.shape) != (KERNEL_WIDTH, 4 * KERNEL_WIDTH) or projection.bias is None:
        return "the packed decoder projection must be [128, 512] with a bias (node / edge / hidden width 128)"
    why = bf16_projection_unsupported(weight, projection.bias)
    if why is not None:
        return why
    if torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled():
        return "the decoder preactivation backward scatters with fp32 atomic adds (not deterministic)"
    return None


def _per_edge(mask: torch.Tensor) -> torch.Tensor:
    """A mask ``[B, L, K(, 1)]`` as the flat per-edge weight vector the kernels read (fp32 / bf16 as is, anything else as fp32)."""
    mask = mask.reshape(-1)
    return mask if mask.dtype in {torch.float32, torch.bfloat16} else mask.to(torch.float32)


class PackedDecoderProjection(BackendModule, nn.Linear):
    """Single packed ``[query, edge, sequence, neighbor]`` projection, applied by blocks under the decoding masks.

    ``"triton"``: the node-side blocks (query term with the bias, the sequence + current-node block, the encoder-node block; ``[B, L, 128]``,
    computed in fp32 under autocast) stay GEMMs; everything edge-sized is ONE kernel (``kernels/mpnn_decoder_preact``): the neighbour gathers,
    the mask-weighted sum and the edge-block GEMM, writing the bf16 preactivation (autograd backward: ``dE``, ``dW_edge``, the node-side
    gradients by fp32 atomic scatter-adds, not deterministic). Range: :func:`_decoder_edge_inputs`.
    """

    backends = ("pytorch", "triton")

    def __init__(self, node_width: int, edge_width: int, hidden_width: int, *, backend: str = "pytorch") -> None:
        self.node_width = node_width
        self.edge_width = edge_width
        super().__init__(3 * node_width + edge_width, hidden_width, bias=True)
        self.set_backend(backend)

    def _forward_pytorch(
        self,
        query_nodes: torch.Tensor,
        edge_features: torch.Tensor,
        sequence_features: torch.Tensor,
        encoder_nodes: torch.Tensor,
        neighbor_indices: torch.Tensor,
        future_mask: torch.Tensor,
        past_mask: torch.Tensor,
    ) -> torch.Tensor:
        weight = self.weight
        node_width = self.node_width
        edge_width = self.edge_width

        sequence_start = node_width + edge_width
        sequence_stop = 2 * node_width + edge_width
        sequence_projection = F.linear(sequence_features, weight[:, sequence_start:sequence_stop])
        sequence_neighbors = gather_neighbors(sequence_projection, neighbor_indices)

        output = F.linear(query_nodes, weight[:, :node_width], self.bias).unsqueeze(2)
        edge_projection = F.linear(edge_features, weight[:, node_width:sequence_start])
        edge_mask = (future_mask + past_mask).to(edge_projection.dtype)
        output = output + edge_mask * edge_projection

        past_compute = past_mask.to(sequence_neighbors.dtype)
        output = output + past_compute * sequence_neighbors
        neighbor_weight = weight[:, sequence_stop:]
        current_neighbors = gather_neighbors(F.linear(query_nodes, neighbor_weight), neighbor_indices)
        encoder_neighbors = gather_neighbors(F.linear(encoder_nodes, neighbor_weight), neighbor_indices)
        future_compute = future_mask.to(encoder_neighbors.dtype)
        return output + past_compute * current_neighbors + future_compute * encoder_neighbors

    def node_side(
        self, query_nodes: torch.Tensor, sequence_features: torch.Tensor, encoder_nodes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The three node-sized terms of the preactivation: ``q = W_q x + b``, ``S = W_seq s + W_nbr x`` (gathered under the past mask) and
        ``enc = W_nbr x_enc`` (gathered under the future mask), each ``[B, L, 128]``; fp32 under autocast (fewer roundings than the
        reference's per-block bf16 GEMMs), the node dtype otherwise."""
        node_width, edge_width = self.node_width, self.edge_width
        weight = self.weight
        sequence_start = node_width + edge_width
        sequence_stop = sequence_start + node_width
        with torch.autocast("cuda", enabled=False):
            dtype = torch.float32 if torch.is_autocast_enabled("cuda") else query_nodes.dtype
            query = F.linear(query_nodes.to(dtype), weight[:, :node_width].to(dtype), self.bias.to(dtype))
            both = torch.cat([sequence_features.to(dtype), query_nodes.to(dtype)], dim=-1)
            both_weight = torch.cat([weight[:, sequence_start:sequence_stop], weight[:, sequence_stop:]], dim=1).to(dtype)
            sequence = F.linear(both, both_weight)
            encoder = F.linear(encoder_nodes.to(dtype), weight[:, sequence_stop:].to(dtype))
        return query, sequence, encoder

    def _supports_triton(
        self,
        query_nodes: torch.Tensor,
        edge_features: torch.Tensor,
        sequence_features: torch.Tensor,
        encoder_nodes: torch.Tensor,
        neighbor_indices: torch.Tensor,
        future_mask: torch.Tensor,
        past_mask: torch.Tensor,
    ) -> str | None:
        return _decoder_edge_inputs(
            self, edge_features, neighbor_indices, future_mask, past_mask, query_nodes, sequence_features, encoder_nodes
        )

    def _forward_triton(
        self,
        query_nodes: torch.Tensor,
        edge_features: torch.Tensor,
        sequence_features: torch.Tensor,
        encoder_nodes: torch.Tensor,
        neighbor_indices: torch.Tensor,
        future_mask: torch.Tensor,
        past_mask: torch.Tensor,
    ) -> torch.Tensor:
        from foldjet_engine.kernels.mpnn_decoder_preact.triton import triton_decoder_preact

        batch, length = query_nodes.shape[:2]
        flat_indices = neighbor_indices if batch == 1 else _flat_neighbor_indices(neighbor_indices, batch, length)
        query, sequence, encoder = self.node_side(query_nodes, sequence_features, encoder_nodes)
        edge_start = self.node_width
        return triton_decoder_preact(
            edge_features,
            query,
            sequence,
            encoder,
            flat_indices,
            self.weight[:, edge_start : edge_start + self.edge_width],
            _per_edge(future_mask),
            _per_edge(past_mask),
        )

    def decode_step(self, *, backend: str | None = None) -> DecoderStepProjection:
        """This projection's decoding-step form (:class:`DecoderStepProjection`), sharing its ``weight`` and ``bias`` (no copy, no draw
        from any generator): the autoregressive step's entry point, where the query row and the neighbour tables are separate inputs.
        ``backend`` defaults to this projection's own."""
        return DecoderStepProjection.from_projection(self, backend=backend)


def _decode_step_inputs(
    projection: DecoderStepProjection,
    edge_states: torch.Tensor,
    neighbor_indices: torch.Tensor,
    future_mask: torch.Tensor,
    past_mask: torch.Tensor,
    query_nodes: torch.Tensor,
    sequence_table: torch.Tensor,
    encoder_table: torch.Tensor,
) -> str | None:
    """Why the decoding step cannot run on the preactivation kernel, or ``None``: :func:`_decoder_edge_inputs` for the step's own
    ``[B, S, K, 128]`` edge states, its indices, masks and query rows, plus two node TABLES ``[B, L, 128]`` (L the positions the
    neighbours span, free of S), contiguous, of one floating dtype, on the edge states' device."""
    why = _decoder_edge_inputs(projection, edge_states, neighbor_indices, future_mask, past_mask, query_nodes)
    if why is not None:
        return why
    batch = edge_states.shape[0]
    for name, table in (("sequence", sequence_table), ("encoder", encoder_table)):
        if table.dim() != 3 or table.shape[0] != batch or table.shape[-1] != KERNEL_WIDTH:
            return f"{name} table {tuple(table.shape)}: the step reads node tables [{batch}, L, {KERNEL_WIDTH}]"
        if not table.is_contiguous() or table.device != edge_states.device or not table.is_floating_point():
            return f"the {name} table must be a contiguous floating tensor on the edge states' device"
    if sequence_table.shape[1] != encoder_table.shape[1]:
        return f"the sequence table spans {sequence_table.shape[1]} positions and the encoder table {encoder_table.shape[1]}"
    return None


class DecoderStepProjection(BackendModule, nn.Linear):
    """The packed decoder projection at the positions of ONE autoregressive decoding step: the query row and the neighbour tables apart.

    Same parameters as :class:`PackedDecoderProjection` (same names, same ``[hidden, 3 * node + edge]`` shape, so a state dict loads into
    either; :meth:`PackedDecoderProjection.decode_step` builds one that SHARES the projection's ``weight`` and ``bias``). What differs is
    the forward: the teacher-forced one derives the query term and both neighbour tables from a single node tensor, so at decoding step
    ``t`` -- where only the decoded row is a query while the neighbours are read from tables spanning every position -- it cannot be
    called at all. Here::

        pre[b, s, k] = q[b, s] + (f + p) E[b, s, k] We^T + p S[n] + f enc[n],   n = neighbor_indices[b, s, k]

    with ``q = W_q x + b`` built from the step's own ``query_nodes`` ``[B, S, 128]`` and ``S`` / ``enc`` given as node TABLES
    ``[B, L, 128]`` (:meth:`sequence_term`, :meth:`encoder_term`): the same three node-sized terms as
    :meth:`PackedDecoderProjection.node_side`, in the same precision, which is why the step form applied position by position reproduces
    that projection's own forward over the full tensor (tests/gpu/test_mpnn_decode_step.py).

    A decoding step rewrites ONE row of the sequence table (the position just decoded, whose sequence embedding and node state are final)
    and reads the tables whole, so a step costs O(B K), not O(B L); the arguments are the same, in the same order, as
    ``PackedDecoderProjection.forward``, with ``sequence_features`` / ``encoder_nodes`` replaced by their tables.

    ``"triton"``: the node-side query GEMM, then ONE kernel for everything edge-sized (``kernels/mpnn_decoder_preact``
    ``mpnn_decoder_preact_fwd_gemm_gather``: the neighbour gathers, the mask-weighted sum and the edge-block GEMM, one fp32 accumulation
    rounded once to bf16). Range: :func:`_decode_step_inputs`. Nothing here synchronises, allocates by a host-read value or changes shape
    with the step index, so a step built on it is CUDA-graph capturable; the per-row index offsets of a ``B > 1`` call are cached on the
    instance (built eagerly, computed inline under capture).
    """

    backends = ("pytorch", "triton")

    def __init__(
        self,
        node_width: int,
        edge_width: int,
        hidden_width: int,
        *,
        backend: str = "pytorch",
        device=None,
        dtype=None,
    ) -> None:
        self.node_width = node_width
        self.edge_width = edge_width
        super().__init__(3 * node_width + edge_width, hidden_width, bias=True, device=device, dtype=dtype)
        self._row_offsets: torch.Tensor | None = None
        self._row_offsets_key: tuple | None = None
        self._sequence_block_cache: torch.Tensor | None = None
        self._sequence_block_key: tuple | None = None
        self.set_backend(backend)

    @classmethod
    def from_projection(cls, projection: PackedDecoderProjection, *, backend: str | None = None) -> DecoderStepProjection:
        """A step form over ``projection``'s own ``weight`` and ``bias`` tensors (shared, not copied): the projection is built on the meta
        device, so nothing is allocated and no generator is drawn from (a decode must not shift the sampling stream)."""
        step = cls(
            projection.node_width,
            projection.edge_width,
            projection.out_features,
            backend=projection.backend if backend is None else backend,
            device="meta",
        )
        step.weight = projection.weight
        step.bias = projection.bias
        return step

    # ------------------------------------------------------------------------------------------------- the node-sized tables
    @staticmethod
    def _node_dtype(reference: torch.Tensor) -> torch.dtype:
        """The dtype the node-sized terms are computed in: the node tensor's own, outside autocast, which is what
        :meth:`PackedDecoderProjection.node_side` computes them in (the decoder's node states reach a step in fp32 under bf16 autocast,
        so the three GEMMs are fp32 there). The two must agree exactly: that is what makes a step the projection's own forward."""
        return reference.dtype

    def query_term(self, query_nodes: torch.Tensor) -> torch.Tensor:
        """``q = W_q x + b`` of the decoded rows: ``[B, S, 128]`` (``node_side``'s first term, at S positions instead of L)."""
        dtype = self._node_dtype(query_nodes)
        with torch.autocast(query_nodes.device.type, enabled=False):
            return F.linear(query_nodes.to(dtype), self.weight[:, : self.node_width].to(dtype), self.bias.to(dtype))

    def _sequence_block(self) -> torch.Tensor:
        """The packed weight's adjacent sequence and neighbour blocks as one contiguous ``[128, 2 * 128]`` (``node_side``'s concatenation
        of the two, which is this slice). Cached on the weight's ``(data_ptr, _version)``, the key the engine's weight caches use
        (`capture.weights_changed`): a decoding step would otherwise copy it once per layer per step, inside the captured graph. Not
        cached when the first call is a capture, so a replay never reads a tensor of the graph's own pool."""
        weight = self.weight
        key = (weight.data_ptr(), weight._version)
        if self._sequence_block_key != key or self._sequence_block_cache is None:
            block = weight[:, self.node_width + self.edge_width :].contiguous()
            if weight.is_cuda and torch.cuda.is_current_stream_capturing():
                return block
            self._sequence_block_cache, self._sequence_block_key = block, key
        return self._sequence_block_cache

    def sequence_term(self, sequence_features: torch.Tensor, node_states: torch.Tensor) -> torch.Tensor:
        """``S = W_seq s + W_nbr x`` as ONE GEMM over the packed weight's adjacent sequence and neighbour blocks (``node_side``'s second
        term): the whole table from ``[B, L, *]`` inputs, or the single row a finished position writes from ``[B, 1, *]`` ones."""
        dtype = self._node_dtype(node_states)
        with torch.autocast(node_states.device.type, enabled=False):
            both = torch.cat([sequence_features.to(dtype), node_states.to(dtype)], dim=-1)
            return F.linear(both, self._sequence_block().to(dtype))

    def encoder_term(self, encoder_nodes: torch.Tensor) -> torch.Tensor:
        """``enc = W_nbr x_enc``, the table the future-masked neighbours are read from (``node_side``'s third term): ``[B, L, 128]``."""
        dtype = self._node_dtype(encoder_nodes)
        start = 2 * self.node_width + self.edge_width
        with torch.autocast(encoder_nodes.device.type, enabled=False):
            return F.linear(encoder_nodes.to(dtype), self.weight[:, start:].to(dtype))

    # ------------------------------------------------------------------------------------------------------------- the step
    def _forward_pytorch(
        self,
        query_nodes: torch.Tensor,
        edge_states: torch.Tensor,
        sequence_table: torch.Tensor,
        encoder_table: torch.Tensor,
        neighbor_indices: torch.Tensor,
        future_mask: torch.Tensor,
        past_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Statement for statement :meth:`PackedDecoderProjection._forward_pytorch`, with its two past-masked gathers merged into the one
        the sequence table already holds: so this reference rounds where that one rounds (bf16 under bf16 autocast) and the ``"triton"``
        kernel's single fp32 accumulation stays the more accurate of the two."""
        node_width, edge_width = self.node_width, self.edge_width
        weight = self.weight
        output = F.linear(query_nodes, weight[:, :node_width], self.bias).unsqueeze(2)
        edge_projection = F.linear(edge_states, weight[:, node_width : node_width + edge_width])
        dtype = edge_projection.dtype
        output = output + (future_mask + past_mask).to(dtype) * edge_projection
        output = output + past_mask.to(dtype) * gather_neighbors(sequence_table, neighbor_indices).to(dtype)
        return output + future_mask.to(dtype) * gather_neighbors(encoder_table, neighbor_indices).to(dtype)

    def _supports_triton(
        self,
        query_nodes: torch.Tensor,
        edge_states: torch.Tensor,
        sequence_table: torch.Tensor,
        encoder_table: torch.Tensor,
        neighbor_indices: torch.Tensor,
        future_mask: torch.Tensor,
        past_mask: torch.Tensor,
    ) -> str | None:
        return _decode_step_inputs(
            self, edge_states, neighbor_indices, future_mask, past_mask, query_nodes, sequence_table, encoder_table
        )

    def _flat_indices(self, neighbor_indices: torch.Tensor, batch: int, length: int) -> torch.Tensor:
        """``neighbor_indices`` shifted into the tables' flattened ``[B*L]`` node axis (the identity at ``B == 1``). The offsets are
        cached per ``(B, L, device)``; a capture with no cache yet computes them inline, so the replay rebuilds them rather than reading
        a tensor of the graph's own pool."""
        if batch == 1:
            return neighbor_indices
        key = (batch, length, neighbor_indices.device)
        offsets = self._row_offsets if self._row_offsets_key == key else None
        if offsets is None:
            offsets = (torch.arange(batch, device=neighbor_indices.device) * length).view(batch, 1, 1)
            if not torch.cuda.is_current_stream_capturing():
                self._row_offsets, self._row_offsets_key = offsets, key
        return neighbor_indices + offsets

    def _forward_triton(
        self,
        query_nodes: torch.Tensor,
        edge_states: torch.Tensor,
        sequence_table: torch.Tensor,
        encoder_table: torch.Tensor,
        neighbor_indices: torch.Tensor,
        future_mask: torch.Tensor,
        past_mask: torch.Tensor,
    ) -> torch.Tensor:
        from foldjet_engine.kernels.mpnn_decoder_preact.triton import triton_decoder_preact

        edge_start = self.node_width
        return triton_decoder_preact(
            edge_states,
            self.query_term(query_nodes),
            sequence_table,
            encoder_table,
            self._flat_indices(neighbor_indices, edge_states.shape[0], sequence_table.shape[1]),
            self.weight[:, edge_start : edge_start + self.edge_width],
            _per_edge(future_mask),
            _per_edge(past_mask),
        )


class EdgeDropout(BackendModule, nn.Dropout):
    """``nn.Dropout`` (state-dict compatible) of the encoder edge messages.

    ``"triton"``: the bit-packed training dropout (``kernels/mpnn_edge_dropout``): ATen's native dropout forward, unchanged, with only
    the boolean mask kept for backward packed to one bit per element and the Triton backward. Range: a contiguous fp32 / bf16 CUDA input
    that requires grad, 0 < p < 1, not in place, not under deterministic algorithms, within 32-bit offsets; first-order gradients only.
    Evaluation, no-grad and p = 0 are the identity in every backend, so there is nothing to pack and the call is the reference statement.
    """

    backends = ("pytorch", "triton", "cuda")

    def __init__(self, p: float = 0.5, inplace: bool = False, *, backend: str = "pytorch") -> None:
        super().__init__(p=p, inplace=inplace)
        self.set_backend(backend)

    def _identity(self) -> bool:
        return not self.training or self.p == 0.0 or not torch.is_grad_enabled()

    def _forward_pytorch(self, input: torch.Tensor) -> torch.Tensor:
        return F.dropout(input, self.p, self.training, self.inplace)

    def _supports_triton(self, input: torch.Tensor) -> str | None:
        if self._identity():
            return None
        if not 0.0 < self.p < 1.0:
            return f"p = {self.p}: the packed mask needs 0 < p < 1"
        if not input.requires_grad:
            return "the packed-mask dropout needs an input that requires grad"
        if self.inplace:
            return "the packed-mask dropout is not in place"
        if torch.are_deterministic_algorithms_enabled():
            return "the packed-mask backward is not deterministic"
        if not input.is_cuda or input.dtype not in {torch.float32, torch.bfloat16} or not input.is_contiguous():
            return f"input {input.dtype} on {input.device}: the packed mask takes a contiguous fp32 / bf16 CUDA tensor"
        if not 0 < input.numel() <= _INT32_MAX - (8 * 256 - 1):
            return "the input must be non-empty and within the kernels' 32-bit offsets"
        return None

    def _forward_triton(self, input: torch.Tensor) -> torch.Tensor:
        if self._identity():
            return self._forward_pytorch(input)
        from foldjet_engine.kernels.mpnn_edge_dropout.triton import edge_dropout_bitpack

        return edge_dropout_bitpack(input, self.p)

    def _supports_cuda(self, input: torch.Tensor) -> str | None:
        """A100: the same contract, the mask packing and the backward on ``kernels/integrations/mpnn_edge_sm80.edge_dropout_bitpack``."""
        if self._identity():
            return None
        from foldjet_engine.kernels.integrations import mpnn_edge_sm80

        return mpnn_sm80_unsupported(input, mpnn_edge_sm80._loads) or self._supports_triton(input)

    def _forward_cuda(self, input: torch.Tensor) -> torch.Tensor:
        if self._identity():
            return self._forward_pytorch(input)
        from foldjet_engine.kernels.integrations import mpnn_edge_sm80

        return mpnn_edge_sm80.edge_dropout_bitpack(input, self.p)


class _MessageUpdate(nn.Module):
    """The parameters of a three-projection message MLP plus its residual normalization (``input_projection`` is the packed projection,
    applied by the layer)."""

    def __init__(
        self,
        input_projection: nn.Linear,
        hidden_width: int,
        output_width: int,
        dropout: float,
        norm_class: type[MPNNLayerNorm] = MPNNLayerNorm,
        dropout_class: type[nn.Dropout] = nn.Dropout,
    ) -> None:
        super().__init__()
        self.input_projection = input_projection
        self.hidden_projection = nn.Linear(hidden_width, hidden_width, bias=True)
        self.output_projection = nn.Linear(hidden_width, output_width, bias=True)
        self.norm = norm_class(output_width)
        self.dropout = dropout_class(dropout)
        self.activation = nn.GELU()
        for projection in (self.input_projection, self.hidden_projection, self.output_projection):
            lecun_normal_(projection)
            nn.init.zeros_(projection.bias)


class NodeMessageUpdate(BackendModule, _MessageUpdate):
    """The node message: per edge GELU -> hidden projection -> GELU, masked and summed over the neighbours and divided by the graph width
    ``neighbor_scale`` (ProteinMPNN's rule, not the number of valid edges), then the output projection (its bias scaled by the valid-edge
    fraction), dropout, residual and normalization::

        h = sum_k mask_k gelu(W_h gelu(pre_k) + b_h) / K
        return norm(nodes + dropout(W_o h + (sum_k mask_k / K) b_o))

    ``"triton"``: the first four lines (GELU, the hidden projection, GELU, the masked neighbour sum / K) on the engine's message kernels
    (``kernels/mpnn_message``): eval the one-kernel no-save fusion (``triton_message_hidden_reduce_inference``), train the two-kernel
    forward that keeps the projection plus its Triton backward (``triton_message_hidden_reduce``), or with ``replay_in_backward`` the
    variant that keeps nothing and recomputes the projection once in backward (``triton_message_hidden_reduce_memory``); the output
    projection, dropout, residual and norm as in ``"pytorch"``. Range: bf16 CUDA preactivation ``[..., 48, 128]`` (exactly 48
    neighbours), hidden projection [128, 128] in bf16 (fp32 masters under bf16 autocast), a 0 / 1 edge mask of the preactivation's
    leading shape (handed to the kernels as fp32).
    """

    backends = ("pytorch", "triton", "cuda")

    def __init__(
        self,
        input_projection: nn.Linear,
        hidden_width: int,
        output_width: int,
        dropout: float,
        *,
        replay_in_backward: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__(input_projection, hidden_width, output_width, dropout)
        self.replay_in_backward = replay_in_backward
        self.set_backend(backend)

    def _forward_pytorch(
        self, node_states: torch.Tensor, preactivation: torch.Tensor, edge_mask: torch.Tensor, neighbor_scale: int
    ) -> torch.Tensor:
        """``node_states`` ``[B, L, C]``, ``preactivation`` (the packed projection) ``[B, L, K, H]``, ``edge_mask`` ``[B, L, K]``."""
        reduced_hidden = self.reduced_hidden_features(preactivation, edge_mask, neighbor_scale)
        bias_scale = edge_mask.sum(dim=-1, keepdim=True) / neighbor_scale
        return self.apply_reduced_hidden(node_states, reduced_hidden, bias_scale)

    def reduced_hidden_features(self, preactivation: torch.Tensor, edge_mask: torch.Tensor, scale: int) -> torch.Tensor:
        """GELU -> hidden projection -> GELU per edge, masked and summed over the neighbours, divided by ``scale``: ``[..., K, H]`` ->
        ``[..., H]``."""
        hidden = F.gelu(preactivation)
        hidden = F.gelu(F.linear(hidden, self.hidden_projection.weight, self.hidden_projection.bias))
        hidden = hidden * edge_mask.unsqueeze(-1)
        return hidden.sum(dim=-2) / scale

    #: The neighbour count the message kernels are built for.
    _KERNEL_NEIGHBORS = 48

    def _supports_triton(
        self, node_states: torch.Tensor, preactivation: torch.Tensor, edge_mask: torch.Tensor, neighbor_scale: int
    ) -> str | None:
        why = mpnn_triton_unsupported(preactivation)
        if why is not None:
            return why
        if preactivation.dim() < 3 or preactivation.shape[-2] != self._KERNEL_NEIGHBORS:
            return f"preactivation {tuple(preactivation.shape)}: the message kernels are built for [..., {self._KERNEL_NEIGHBORS}, 128]"
        if tuple(edge_mask.shape) != tuple(preactivation.shape[:-1]) or edge_mask.device != preactivation.device:
            return "edge_mask must be [..., K] on the preactivation's device"
        if edge_mask.requires_grad:
            return "the message kernels take a constant (non-differentiable) edge mask"
        proj = self.hidden_projection
        if tuple(proj.weight.shape) != (KERNEL_WIDTH, KERNEL_WIDTH) or proj.bias is None:
            return "the hidden projection must be [128, 128] with a bias"
        return bf16_projection_unsupported(proj.weight, proj.bias)

    def _forward_triton(
        self, node_states: torch.Tensor, preactivation: torch.Tensor, edge_mask: torch.Tensor, neighbor_scale: int
    ) -> torch.Tensor:
        from foldjet_engine.kernels.mpnn_message.triton import (
            triton_message_hidden_reduce,
            triton_message_hidden_reduce_inference,
            triton_message_hidden_reduce_memory,
        )

        pre = preactivation.contiguous()
        mask = edge_mask.to(torch.float32).contiguous()  # a 0 / 1 mask: exact in fp32, the dtype the kernels read
        w, b = self.hidden_projection.weight, self.hidden_projection.bias
        grad = torch.is_grad_enabled() and any(t.requires_grad for t in (pre, w, b))
        if not grad:
            reduce = triton_message_hidden_reduce_inference
        else:
            reduce = triton_message_hidden_reduce_memory if self.replay_in_backward else triton_message_hidden_reduce
        reduced_hidden = reduce(pre, w, b, mask, neighbor_scale)
        bias_scale = edge_mask.sum(dim=-1, keepdim=True) / neighbor_scale
        return self.apply_reduced_hidden(node_states, reduced_hidden, bias_scale)

    def _supports_cuda(
        self, node_states: torch.Tensor, preactivation: torch.Tensor, edge_mask: torch.Tensor, neighbor_scale: int
    ) -> str | None:
        """A100: the same contract, the four lines on ``kernels/integrations/mpnn_msg_sm80.message_hidden_reduce`` (one forward kernel, one
        replaying backward kernel)."""
        from foldjet_engine.kernels.integrations import mpnn_msg_sm80

        return mpnn_sm80_unsupported(preactivation, mpnn_msg_sm80._message_loads) or self._supports_triton(
            node_states, preactivation, edge_mask, neighbor_scale
        )

    def _forward_cuda(
        self, node_states: torch.Tensor, preactivation: torch.Tensor, edge_mask: torch.Tensor, neighbor_scale: int
    ) -> torch.Tensor:
        from foldjet_engine.kernels.integrations import mpnn_msg_sm80

        pre = preactivation.contiguous()
        mask = edge_mask.to(torch.float32).contiguous()
        w, b = self.hidden_projection.weight, self.hidden_projection.bias
        reduced_hidden = mpnn_msg_sm80.message_hidden_reduce(pre, w, b, mask, neighbor_scale)
        bias_scale = edge_mask.sum(dim=-1, keepdim=True) / neighbor_scale
        return self.apply_reduced_hidden(node_states, reduced_hidden, bias_scale)

    def apply_reduced_hidden(
        self,
        node_states: torch.Tensor,
        reduced_hidden: torch.Tensor,
        bias_scale: torch.Tensor | float,
    ) -> torch.Tensor:
        """The output projection of the reduced hidden features (the bias times ``bias_scale``), dropout, residual and normalization."""
        reduced_hidden = projection_input(reduced_hidden, self.output_projection.weight)
        if isinstance(bias_scale, torch.Tensor):
            bias_scale = projection_input(bias_scale, self.output_projection.weight)
        update = F.linear(reduced_hidden, self.output_projection.weight).to(reduced_hidden.dtype)
        if self.output_projection.bias is not None:
            update = update + bias_scale * self.output_projection.bias
        return self.norm(node_states + self.dropout(update))


class EdgeMessageUpdate(BackendModule, _MessageUpdate):
    """The edge message: per edge the two exact-GELU projections, dropout, residual and normalization::

        return norm(edges + dropout(W_o gelu(W_h gelu(pre) + b_h) + b_o))

    ``"triton"``: the update ``W_o gelu(W_h gelu(pre) + b_h) + b_o`` on the engine's edge-MLP kernels (``kernels/mpnn_edge_mlp``): eval the
    one-kernel back-to-back GEMM that saves nothing (``triton_edge_mlp_update``), train the kernel that saves the projection for its
    backward (``triton_edge_mlp_update_compute``), or with ``replay_in_backward`` the back-to-back kernel again, its projection
    recomputed in backward; dropout (:class:`EdgeDropout`), residual and norm (:class:`EdgeLayerNorm`) are the children's own backend.
    Range: bf16 CUDA preactivation ``[..., 128]`` within 32-bit offsets, both projections [128, 128] + bias in bf16 (fp32 masters under
    bf16 autocast).
    """

    backends = ("pytorch", "triton", "cuda")

    def __init__(
        self,
        input_projection: nn.Linear,
        hidden_width: int,
        output_width: int,
        dropout: float,
        *,
        replay_in_backward: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__(input_projection, hidden_width, output_width, dropout, EdgeLayerNorm, EdgeDropout)
        self.replay_in_backward = replay_in_backward
        self.set_backend(backend)

    def _forward_pytorch(self, edge_states: torch.Tensor, preactivation: torch.Tensor) -> torch.Tensor:
        """``edge_states`` ``[B, L, K, C]``, ``preactivation`` (the packed projection) ``[B, L, K, H]``."""
        hidden = F.gelu(preactivation)
        hidden = F.gelu(F.linear(hidden, self.hidden_projection.weight, self.hidden_projection.bias))
        update = F.linear(hidden, self.output_projection.weight, self.output_projection.bias)
        return self.norm(edge_states + self.dropout(update))

    def _projections(self) -> tuple[torch.Tensor, ...]:
        h, o = self.hidden_projection, self.output_projection
        return h.weight, h.bias, o.weight, o.bias

    def _supports_triton(self, edge_states: torch.Tensor, preactivation: torch.Tensor) -> str | None:
        why = mpnn_triton_unsupported(preactivation)
        if why is not None:
            return why
        params = self._projections()
        if any(p is None for p in params):
            return "both projections must have a bias"
        if tuple(params[0].shape) != (KERNEL_WIDTH, KERNEL_WIDTH) or tuple(params[2].shape) != (KERNEL_WIDTH, KERNEL_WIDTH):
            return "both projections must be [128, 128]"
        return bf16_projection_unsupported(*params)

    def _forward_triton(self, edge_states: torch.Tensor, preactivation: torch.Tensor) -> torch.Tensor:
        from foldjet_engine.kernels.mpnn_edge_mlp.triton import triton_edge_mlp_update, triton_edge_mlp_update_compute

        pre = preactivation.contiguous()
        params = self._projections()
        grad = torch.is_grad_enabled() and any(t.requires_grad for t in (pre, *params))
        update = (triton_edge_mlp_update_compute if grad and not self.replay_in_backward else triton_edge_mlp_update)(pre, *params)
        return self.norm(edge_states + self.dropout(update))

    def _supports_cuda(self, edge_states: torch.Tensor, preactivation: torch.Tensor) -> str | None:
        """A100: the same contract, the update on ``kernels/integrations/mpnn_edge_sm80.edge_mlp_update`` (saves the projection; with
        ``replay_in_backward`` recomputes it); dropout and norm are the children's own backend."""
        from foldjet_engine.kernels.integrations import mpnn_edge_sm80

        return mpnn_sm80_unsupported(preactivation, mpnn_edge_sm80._loads) or self._supports_triton(edge_states, preactivation)

    def _forward_cuda(self, edge_states: torch.Tensor, preactivation: torch.Tensor) -> torch.Tensor:
        from foldjet_engine.kernels.integrations import mpnn_edge_sm80

        update = mpnn_edge_sm80.edge_mlp_update(preactivation.contiguous(), *self._projections(), memory=self.replay_in_backward)
        return self.norm(edge_states + self.dropout(update))


class ResidualTransition(BackendModule):
    """Position-wise feed-forward transition with residual normalization: ``norm(x + dropout(W_2 gelu(W_1 x + b_1) + b_2))``, times the
    per-residue mask when ``row_mask`` is given.

    ``"triton"`` (``kernels/mpnn_transition``): the whole expression in one kernel (both projections, the GELU, dropout, the residual,
    the LayerNorm and the mask; the 512-wide hidden stays in registers), and in backward one kernel that recomputes the hidden. Dropout
    draws from its own Philox stream (the ``mpnn_edge_tail`` convention: an explicit seed, the mask redrawn in backward). Range: CUDA
    ``[..., width 128]`` fp32 or bf16 states, projections ``128 -> 512 -> 128`` and the norm affine fp32 or bf16, contiguous; the GEMMs
    are bf16 with fp32 accumulation, so under bf16 autocast, or with bf16 states and bf16 parameters (not fp32 outside autocast).
    """

    backends = ("pytorch", "triton")
    backend_versions: ClassVar[dict[str, int]] = {"triton": 1}

    def __init__(self, width: int, dropout: float, *, backend: str = "pytorch") -> None:
        super().__init__()
        self.expand_projection = nn.Linear(width, width * 4, bias=True)
        self.output_projection = nn.Linear(width * 4, width, bias=True)
        self.norm = MPNNLayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        nn.init.kaiming_normal_(self.expand_projection.weight, nonlinearity="relu")
        nn.init.zeros_(self.expand_projection.bias)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.set_backend(backend)

    def _forward_pytorch(self, states: torch.Tensor, row_mask: torch.Tensor | None = None) -> torch.Tensor:
        update = self.output_projection(self.activation(self.expand_projection(states)))
        output = self.norm(states + self.dropout(update))
        if row_mask is None:
            return output
        return row_mask.unsqueeze(-1).to(output.dtype) * output

    def _supports_triton(self, states: torch.Tensor, row_mask: torch.Tensor | None = None) -> str | None:
        if states.device.type != "cuda":
            return "the Triton kernels run on CUDA tensors only"
        if states.dtype not in {torch.float32, torch.bfloat16}:
            return f"states {states.dtype}: the transition kernel takes fp32 or bf16 states"
        width = self.expand_projection.in_features
        if width != KERNEL_WIDTH or self.expand_projection.out_features != 4 * KERNEL_WIDTH:
            return f"width {width}: the transition kernel is built for 128 -> 512 -> 128"
        if states.dim() < 2 or states.shape[-1] != KERNEL_WIDTH or states.numel() == 0 or states.numel() > _INT32_MAX:
            return f"states {tuple(states.shape)}: the kernel is built for non-empty [..., {KERNEL_WIDTH}] within 32-bit offsets"
        params = (
            self.expand_projection.weight,
            self.expand_projection.bias,
            self.output_projection.weight,
            self.output_projection.bias,
            self.norm.weight,
            self.norm.bias,
        )
        if any(p is None or p.device != states.device or p.dtype not in {torch.float32, torch.bfloat16} for p in params):
            return "the transition kernel takes fp32 / bf16 parameters on the states' device"
        if not all(p.is_contiguous() for p in params):
            return "the transition parameters must be contiguous"
        autocast_bf16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        if not autocast_bf16 and not (states.dtype is torch.bfloat16 and params[0].dtype is torch.bfloat16 and params[2].dtype is torch.bfloat16):
            return "the transition kernel's GEMMs are bf16: run it under bf16 autocast or with bf16 states and bf16 projections"
        if row_mask is not None and (tuple(row_mask.shape) != tuple(states.shape[:-1]) or row_mask.device != states.device or row_mask.requires_grad):
            return "row_mask must be a constant [...] tensor of the states' leading shape on their device"
        return None

    def _forward_triton(self, states: torch.Tensor, row_mask: torch.Tensor | None = None) -> torch.Tensor:
        from foldjet_engine.kernels.mpnn_transition.triton import residual_transition

        autocast_bf16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        norm = self.norm
        return residual_transition(
            states,
            self.expand_projection.weight,
            self.expand_projection.bias,
            self.output_projection.weight,
            self.output_projection.bias,
            norm.weight,
            norm.bias,
            eps=norm.eps,
            probability=self.dropout.p if self.training else 0.0,
            row_mask=row_mask,
            out_dtype=torch.float32 if autocast_bf16 else states.dtype,
        )


class EncoderLayer(BackendModule):
    """Node and edge updates for one MPNN encoder layer.

    ``"triton"`` with ``fused`` (the default): the two edge-sized updates each in one kernel. The node message on the fused node-message
    kernel (``kernels/mpnn_node_message``: the edge block of the packed projection with the two node-side blocks added and the neighbour
    gather folded in, GELU, hidden projection, GELU, masked neighbour sum / K); the edge update on the fused edge-tail kernel
    (``kernels/mpnn_edge_tail``: the same projection, both MLP projections, dropout, residual, LayerNorm). The node-side blocks of the
    packed projections ([B, L, 128]) stay GEMMs; the output projection, residual norm and transition of the node message are the
    reference statements. Train keeps the GEMM outputs for backward (``edge_tail_compute`` / ``triton_node_message_reduce_compute``;
    the former runs fused kernels, ``kernels/mpnn_edge_tail/triton/train_fused.py``, where the card's launch tables carry the row bucket), or
    with ``replay_in_backward`` recomputes them (``triton_edge_tail_update`` / ``triton_node_message_reduce``). Evaluation under ``no_grad`` keeps nothing
    and, on a card whose launch tables carry the kernel (the RTX 5090), runs the node message's output projection, residual norm and the transition
    as one kernel and the edge update as ONE no-save kernel (``kernels/mpnn_edge_tail/triton/inference.py``: one edge-sized read and write instead of
    the three saved-activation kernels' eight); other cards keep the saved-activation kernels.
    The fused edge tail draws its dropout from its own Philox stream and keeps the residual in bf16, the module's ``dropout`` / ``norm``
    contribute only their probability and parameters. Range (``_supports_triton``): bf16 CUDA edge states [B, L, K, 128] with K <= 128
    within 32-bit offsets, bf16 node states (fp32 under bf16 autocast), bf16 projection parameters (fp32 masters under bf16 autocast),
    contiguous int64 neighbour indices and a float mask of the edge shape. Without ``fused`` the layer is the reference composition whose
    children (:class:`NodeMessageUpdate`, :class:`EdgeMessageUpdate`) run their own ``"triton"`` backends.
    """

    backends = ("pytorch", "triton", "cuda")

    def __init__(
        self,
        node_width: int,
        edge_width: int,
        hidden_width: int,
        dropout: float,
        neighbor_scale: int,
        *,
        fused: bool = True,
        replay_in_backward: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.neighbor_scale = neighbor_scale
        self.fused = fused
        self.replay_in_backward = replay_in_backward
        self.node_message = NodeMessageUpdate(
            PackedEncoderProjection(node_width, edge_width, hidden_width),
            hidden_width,
            node_width,
            dropout,
            replay_in_backward=replay_in_backward,
        )
        self.node_transition = ResidualTransition(node_width, dropout)
        self.edge_message = EdgeMessageUpdate(
            PackedEncoderProjection(node_width, edge_width, hidden_width),
            hidden_width,
            edge_width,
            dropout,
            replay_in_backward=replay_in_backward,
        )
        self.set_backend(backend)

    def _supports_triton(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        neighbor_indices: torch.Tensor,
        residue_mask: torch.Tensor,
        neighbor_mask: torch.Tensor,
        *,
        zero_nodes: bool = False,
    ) -> str | None:
        if not self.fused:
            return None
        if not (node_states.is_cuda and edge_states.is_cuda and neighbor_indices.is_cuda and neighbor_mask.is_cuda):
            return "the Triton kernels run on CUDA tensors only"
        if edge_states.dtype is not torch.bfloat16 or edge_states.dim() != 4 or edge_states.shape[-1] != KERNEL_WIDTH:
            return f"edge states {edge_states.dtype} {tuple(edge_states.shape)}: the fused kernels take bf16 [B, L, K, {KERNEL_WIDTH}]"
        if not 0 < edge_states.numel() <= _INT32_MAX:
            return "the edge states must be non-empty and within the kernels' 32-bit offsets"
        if edge_states.shape[-2] > 128:
            return f"{edge_states.shape[-2]} neighbours: the fused node message holds one neighbour group (K <= 128) in registers"
        autocast_bf16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        if node_states.dim() != 3 or node_states.shape[:2] != edge_states.shape[:2] or node_states.shape[-1] != KERNEL_WIDTH:
            return f"node states {tuple(node_states.shape)}: the fused kernels take [B, L, {KERNEL_WIDTH}] matching the edge states"
        if node_states.dtype is not torch.bfloat16 and not (autocast_bf16 and node_states.dtype is torch.float32):
            return f"node states {node_states.dtype}: the fused kernels take bf16 node projections (fp32 states only under bf16 autocast)"
        if not edge_states.is_contiguous():
            return "the edge states must be contiguous"
        if neighbor_indices.dtype is not torch.long or tuple(neighbor_indices.shape) != tuple(edge_states.shape[:-1]):
            return "the neighbour indices must be int64 of the edge states' leading shape"
        if not neighbor_indices.is_contiguous():
            return "the neighbour indices must be contiguous"
        if tuple(neighbor_mask.shape) != tuple(edge_states.shape[:-1]) or neighbor_mask.dtype not in {torch.float32, torch.bfloat16}:
            return "the neighbour mask must be a float tensor of the edge states' leading shape"
        if not neighbor_mask.is_contiguous() or neighbor_mask.requires_grad:
            return "the neighbour mask must be a contiguous constant"
        node_projection = self.node_message.input_projection
        edge_projection = self.edge_message.input_projection
        hidden, out = self.node_message.hidden_projection, self.edge_message.output_projection
        edge_hidden = self.edge_message.hidden_projection
        norm = self.edge_message.norm
        for width_ok in (
            node_projection.weight.shape == (KERNEL_WIDTH, 3 * KERNEL_WIDTH),
            edge_projection.weight.shape == (KERNEL_WIDTH, 3 * KERNEL_WIDTH),
            hidden.weight.shape == (KERNEL_WIDTH, KERNEL_WIDTH),
            edge_hidden.weight.shape == (KERNEL_WIDTH, KERNEL_WIDTH),
            out.weight.shape == (KERNEL_WIDTH, KERNEL_WIDTH),
        ):
            if not width_ok:
                return "the fused kernels are built for node / edge / hidden width 128"
        parameters = (hidden.weight, hidden.bias, node_projection.weight, edge_projection.weight)
        parameters += (edge_hidden.weight, edge_hidden.bias, out.weight, out.bias, norm.weight, norm.bias)
        if any(p is None for p in parameters):
            return "every projection needs a bias and the norm its affine"
        why = bf16_parameter_dtype_unsupported(
            hidden.weight,
            hidden.bias,
            node_projection.weight,
            edge_projection.weight,
            edge_hidden.weight,
            edge_hidden.bias,
            out.weight,
            out.bias,
        )
        if why is not None:
            return why
        if norm.weight.dtype not in {torch.float32, torch.bfloat16} or norm.bias.dtype != norm.weight.dtype:
            return f"norm affine {norm.weight.dtype} / {norm.bias.dtype}: the fused tail takes an fp32 or bf16 affine of one dtype"
        if not all(p.is_cuda and p.is_contiguous() for p in parameters):
            return "the projection and norm parameters must be contiguous CUDA tensors"
        return None

    @staticmethod
    def _node_side_projection(
        projection: PackedEncoderProjection, node_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The two node-side blocks of a packed projection ([B, L, 128], the bias with the query block) and its edge block."""
        node_width, edge_width = projection.node_width, projection.edge_width
        weight = projection.weight
        query = F.linear(node_states, weight[:, :node_width], projection.bias)
        neighbor = F.linear(node_states, weight[:, node_width + edge_width :])
        return query, neighbor, weight[:, node_width : node_width + edge_width]

    def _inference_unsupported(self, node_states: torch.Tensor, residue_mask: torch.Tensor) -> str | None:
        """Why the no-grad evaluation path (:meth:`_forward_triton_inference`) cannot take this layer, or ``None``: the node message's
        output projection and norm run inside the transition kernel (one eps for both norms), whose own range applies to the states
        (fp32 under bf16 autocast, as the layers after the first have them)."""
        message, transition = self.node_message, self.node_transition
        if message.norm.eps != transition.norm.eps or message.norm.weight is None or message.norm.bias is None:
            return "the fused node update takes one norm eps and the message norm's affine"
        out = message.output_projection
        if tuple(out.weight.shape) != (KERNEL_WIDTH, KERNEL_WIDTH) or out.bias is None or not (out.weight.is_contiguous() and out.bias.is_contiguous()):
            return "the message output projection must be a contiguous [128, 128] with a bias"
        if not (message.norm.weight.is_contiguous() and message.norm.bias.is_contiguous()):
            return "the message norm affine must be contiguous"
        if message.norm.weight.dtype not in {torch.float32, torch.bfloat16} or message.norm.bias.dtype != message.norm.weight.dtype:
            return "the message norm affine must be fp32 or bf16 of one dtype"
        for projection in (message.input_projection, self.edge_message.input_projection):
            if tuple(projection.weight.shape) != (KERNEL_WIDTH, 3 * KERNEL_WIDTH) or projection.bias is None or not projection.weight.is_contiguous():
                return "the node-side projection kernel takes a contiguous packed [128, 384] weight with a bias"
        autocast_bf16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        return transition._supports_triton(node_states.float() if autocast_bf16 else node_states, residue_mask)

    @staticmethod
    def _node_side_projection_inference(
        projection: PackedEncoderProjection, node_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """:meth:`_node_side_projection` in ONE kernel (``kernels/mpnn_node_message/triton/projection.py``: both blocks, bf16 results as the autocast
        ``F.linear`` pair gives them, no weight-cast kernels)."""
        from foldjet_engine.kernels.mpnn_node_message.triton.projection import triton_node_projection

        node_width, edge_width = projection.node_width, projection.edge_width
        query, neighbor = triton_node_projection(
            node_states.reshape(-1, node_width).contiguous(), projection.weight, projection.bias, node_width + edge_width
        )
        return query.view(node_states.shape), neighbor.view(node_states.shape), projection.weight[:, node_width : node_width + edge_width]

    def _forward_triton_inference(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        flat_indices: torch.Tensor,
        residue_mask: torch.Tensor,
        neighbor_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """No-grad evaluation: the node message's output projection, residual norm and the transition in ONE kernel (as the decoder layers
        have it), and the edge update on the no-save one-kernel edge tail (``kernels/mpnn_edge_tail/triton/inference.py``)."""
        from foldjet_engine.kernels.mpnn_edge_tail.triton.inference import triton_edge_tail_inference
        from foldjet_engine.kernels.mpnn_node_message.triton import triton_node_message_reduce_compute
        from foldjet_engine.kernels.mpnn_transition.triton import residual_transition

        autocast_bf16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        message, transition = self.node_message, self.node_transition
        query, neighbor, edge_weight = self._node_side_projection_inference(cast(PackedEncoderProjection, message.input_projection), node_states)
        hidden = message.hidden_projection
        reduced_hidden = triton_node_message_reduce_compute(
            edge_states, query, neighbor, flat_indices, edge_weight, hidden.weight, hidden.bias, neighbor_mask, self.neighbor_scale
        )
        bias_scale = neighbor_mask.sum(dim=-1, keepdim=True) / self.neighbor_scale
        norm = transition.norm
        node_states = residual_transition(
            node_states.float() if autocast_bf16 else node_states,  # the reference adds the fp32 update to the (bf16) zero node states
            transition.expand_projection.weight,
            transition.expand_projection.bias,
            transition.output_projection.weight,
            transition.output_projection.bias,
            norm.weight,
            norm.bias,
            eps=norm.eps,
            probability=0.0,
            row_mask=residue_mask,
            out_dtype=torch.float32 if autocast_bf16 else node_states.dtype,
            message=reduced_hidden,
            message_weight=message.output_projection.weight,
            message_bias=message.output_projection.bias,
            message_scale=bias_scale,
            message_gamma=message.norm.weight,
            message_beta=message.norm.bias,
        )

        query, neighbor, edge_weight = self._node_side_projection_inference(cast(PackedEncoderProjection, self.edge_message.input_projection), node_states)
        edge_message = self.edge_message
        width = edge_states.shape[-1]
        edge_states = triton_edge_tail_inference(
            edge_states.reshape(-1, width),
            query.reshape(-1, width),
            neighbor.reshape(-1, width),
            flat_indices.reshape(-1),
            edge_weight,
            edge_message.hidden_projection.weight,
            edge_message.hidden_projection.bias,
            edge_message.output_projection.weight,
            edge_message.output_projection.bias,
            edge_message.norm.weight,
            edge_message.norm.bias,
            edge_message.norm.eps,
        ).reshape(edge_states.shape)
        return node_states, edge_states

    def _forward_triton(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        neighbor_indices: torch.Tensor,
        residue_mask: torch.Tensor,
        neighbor_mask: torch.Tensor,
        *,
        zero_nodes: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.fused:
            return self._forward_pytorch(node_states, edge_states, neighbor_indices, residue_mask, neighbor_mask, zero_nodes=zero_nodes)
        from foldjet_engine.kernels.mpnn_edge_tail.triton import triton_edge_tail_update
        from foldjet_engine.kernels.mpnn_edge_tail.triton.compute import edge_tail_compute
        from foldjet_engine.kernels.mpnn_edge_tail.triton.inference import tuned_for_this_card
        from foldjet_engine.kernels.mpnn_node_message.triton import (
            triton_node_message_reduce,
            triton_node_message_reduce_compute,
        )

        batch, length = node_states.shape[:2]
        flat_indices = neighbor_indices if batch == 1 else _flat_neighbor_indices(neighbor_indices, batch, length)

        if not torch.is_grad_enabled() and not self.training and tuned_for_this_card() and self._inference_unsupported(node_states, residue_mask) is None:
            return self._forward_triton_inference(node_states, edge_states, flat_indices, residue_mask, neighbor_mask)

        # The node message. A zero node state needs no special case here: its query block reduces to the bias, its neighbour block to zero.
        query, neighbor, edge_weight = self._node_side_projection(
            cast(PackedEncoderProjection, self.node_message.input_projection), node_states
        )
        hidden = self.node_message.hidden_projection
        message_arguments = (
            edge_states, query, neighbor, flat_indices, edge_weight, hidden.weight, hidden.bias, neighbor_mask, self.neighbor_scale
        )  # fmt: skip
        if self.replay_in_backward:
            reduced_hidden = triton_node_message_reduce(*message_arguments)
        else:
            # the edge update reads the edge states through this handle: its edge gradient returns to the node message's backward
            reduced_hidden, edge_states = triton_node_message_reduce_compute(*message_arguments, pass_edge_states=True)
        bias_scale = neighbor_mask.sum(dim=-1, keepdim=True) / self.neighbor_scale
        node_states = self.node_message.apply_reduced_hidden(node_states, reduced_hidden, bias_scale)
        node_states = self.node_transition(node_states, residue_mask)

        # The edge update: projection, both MLP projections, dropout, residual and LayerNorm in one kernel.
        query, neighbor, edge_weight = self._node_side_projection(
            cast(PackedEncoderProjection, self.edge_message.input_projection), node_states
        )
        edge_message = self.edge_message
        probability = edge_message.dropout.p if self.training else 0.0
        seed = (
            torch.randint(0, 2**31 - 1, (1,), device=edge_states.device, dtype=torch.int64)
            if probability > 0.0
            else torch.zeros(1, device=edge_states.device, dtype=torch.int64)
        )
        tail_arguments = (
            edge_weight,
            edge_message.hidden_projection.weight,
            edge_message.hidden_projection.bias,
            edge_message.output_projection.weight,
            edge_message.output_projection.bias,
            edge_message.norm.weight,
            edge_message.norm.bias,
        )
        if self.replay_in_backward:
            edge_states = triton_edge_tail_update(
                edge_states, query, neighbor, flat_indices, *tail_arguments, seed, edge_message.norm.eps, probability
            )
        else:
            width = edge_states.shape[-1]
            edge_states = edge_tail_compute(
                edge_states.reshape(-1, width),
                query.reshape(-1, width),
                neighbor.reshape(-1, width),
                flat_indices.reshape(-1),
                *tail_arguments,
                edge_message.norm.eps,
                probability,
                seed,
            ).reshape(edge_states.shape)
        return node_states, edge_states

    def _supports_cuda(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        neighbor_indices: torch.Tensor,
        residue_mask: torch.Tensor,
        neighbor_mask: torch.Tensor,
        *,
        zero_nodes: bool = False,
    ) -> str | None:
        """A100: the ``"triton"`` contract, with the fused node message on ``kernels/integrations/mpnn_msg_sm80.node_message_reduce`` and
        the fused edge tail on ``kernels/integrations/mpnn_edge_sm80.edge_tail_update`` (``replay_in_backward``: the replaying backward).
        Without ``fused`` the layer is the reference composition whose children run their own ``"cuda"`` backends."""
        from foldjet_engine.kernels.integrations import mpnn_edge_sm80, mpnn_msg_sm80

        if not self.fused:
            return mpnn_sm80_unsupported(edge_states)
        why = mpnn_sm80_unsupported(edge_states, mpnn_msg_sm80._node_loads) or mpnn_sm80_unsupported(edge_states, mpnn_edge_sm80._loads)
        return why or self._supports_triton(node_states, edge_states, neighbor_indices, residue_mask, neighbor_mask, zero_nodes=zero_nodes)

    def _forward_cuda(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        neighbor_indices: torch.Tensor,
        residue_mask: torch.Tensor,
        neighbor_mask: torch.Tensor,
        *,
        zero_nodes: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.fused:
            return self._forward_pytorch(node_states, edge_states, neighbor_indices, residue_mask, neighbor_mask, zero_nodes=zero_nodes)
        from foldjet_engine.kernels.integrations import mpnn_edge_sm80, mpnn_msg_sm80

        batch, length = node_states.shape[:2]
        flat_indices = neighbor_indices if batch == 1 else _flat_neighbor_indices(neighbor_indices, batch, length)

        query, neighbor, edge_weight = self._node_side_projection(
            cast(PackedEncoderProjection, self.node_message.input_projection), node_states
        )
        hidden = self.node_message.hidden_projection
        reduced_hidden = mpnn_msg_sm80.node_message_reduce(
            edge_states, query, neighbor, flat_indices, edge_weight, hidden.weight, hidden.bias, neighbor_mask, self.neighbor_scale
        )
        bias_scale = neighbor_mask.sum(dim=-1, keepdim=True) / self.neighbor_scale
        node_states = self.node_message.apply_reduced_hidden(node_states, reduced_hidden, bias_scale)
        node_states = self.node_transition(node_states, residue_mask)

        query, neighbor, edge_weight = self._node_side_projection(
            cast(PackedEncoderProjection, self.edge_message.input_projection), node_states
        )
        edge_message = self.edge_message
        probability = edge_message.dropout.p if self.training else 0.0
        seed = (
            torch.randint(0, 2**31 - 1, (1,), device=edge_states.device, dtype=torch.int64)
            if probability > 0.0
            else torch.zeros(1, device=edge_states.device, dtype=torch.int64)
        )
        edge_states = mpnn_edge_sm80.edge_tail_update(
            edge_states,
            query,
            neighbor,
            flat_indices,
            edge_weight,
            edge_message.hidden_projection.weight,
            edge_message.hidden_projection.bias,
            edge_message.output_projection.weight,
            edge_message.output_projection.bias,
            edge_message.norm.weight,
            edge_message.norm.bias,
            seed,
            edge_message.norm.eps,
            probability,
            recompute=self.replay_in_backward,
        )
        return node_states, edge_states

    def _forward_pytorch(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        neighbor_indices: torch.Tensor,
        residue_mask: torch.Tensor,
        neighbor_mask: torch.Tensor,
        *,
        zero_nodes: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``zero_nodes``: the incoming node states are known to be zero (encoder layer 0 in training), so the node message takes only
        the edge block of its packed projection plus the bias."""
        input_projection = cast(PackedEncoderProjection, self.node_message.input_projection)
        if zero_nodes:
            preactivation = input_projection.edge_only(edge_states)
        else:
            preactivation = input_projection(node_states, edge_states, node_states, neighbor_indices)
        node_states = self.node_message(node_states, preactivation, neighbor_mask, self.neighbor_scale)
        node_states = self.node_transition(node_states, residue_mask)

        edge_projection = cast(PackedEncoderProjection, self.edge_message.input_projection)
        edge_preactivation = edge_projection(node_states, edge_states, node_states, neighbor_indices)
        edge_states = self.edge_message(edge_states, edge_preactivation)
        return node_states, edge_states


class DecoderLayer(BackendModule):
    """Teacher-forced node update for one MPNN decoder layer.

    ``"triton"``, training and evaluation alike: the decoder message (``kernels/mpnn_decoder_preact/triton/message``: the node-side blocks of
    the packed projection in one kernel; then ONE kernel from the encoder edge states to the reduced hidden features -- gathers,
    mask-weighted sum, edge GEMM, GELU, hidden projection, GELU, masked neighbour sum, nothing edge-sized written or saved; its backward
    recomputes), then the message's output projection, dropout, residual norm, the transition and the residue mask as ONE kernel
    (``kernels/mpnn_transition`` with its update prologue). The child modules only hold the parameters (their forwards are not called).
    ``pass_edge_states`` (every backend): return ``(node_states, edges)``, the edge states for the next layer, which reads the same tensor. On
    ``"triton"`` that handle returns the next layer's edge gradient to this layer's backward, where the one-kernel backward adds it in its own
    pass; on ``"pytorch"`` it is the input tensor.
    Dropout draws from the kernels' Philox stream. Range: :func:`_decoder_edge_inputs`, the hidden and output projections [128, 128] with a
    bias, and :class:`ResidualTransition`'s range.
    """

    backends = ("pytorch", "triton")
    backend_versions: ClassVar[dict[str, int]] = {"triton": 3}

    def __init__(
        self,
        node_width: int,
        edge_width: int,
        hidden_width: int,
        dropout: float,
        neighbor_scale: int,
        *,
        replay_in_backward: bool = False,
        backend: str = "pytorch",
    ) -> None:
        super().__init__()
        self.neighbor_scale = neighbor_scale
        self.node_message = NodeMessageUpdate(
            PackedDecoderProjection(node_width, edge_width, hidden_width),
            hidden_width,
            node_width,
            dropout,
            replay_in_backward=replay_in_backward,
        )
        self.node_transition = ResidualTransition(node_width, dropout)
        self.set_backend(backend)

    def _forward_pytorch(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        sequence_features: torch.Tensor,
        encoder_nodes: torch.Tensor,
        neighbor_indices: torch.Tensor,
        future_mask: torch.Tensor,
        past_mask: torch.Tensor,
        residue_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        *,
        pass_edge_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        input_projection = cast(PackedDecoderProjection, self.node_message.input_projection)
        preactivation = input_projection(
            node_states, edge_states, sequence_features, encoder_nodes, neighbor_indices, future_mask, past_mask
        )
        node_states = self.node_message(node_states, preactivation, edge_mask, self.neighbor_scale)
        node_states = self.node_transition(node_states, residue_mask)
        return (node_states, edge_states) if pass_edge_states else node_states

    def _supports_triton(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        sequence_features: torch.Tensor,
        encoder_nodes: torch.Tensor,
        neighbor_indices: torch.Tensor,
        future_mask: torch.Tensor,
        past_mask: torch.Tensor,
        residue_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        *,
        pass_edge_states: bool = False,
    ) -> str | None:
        projection = cast(PackedDecoderProjection, self.node_message.input_projection)
        why = _decoder_edge_inputs(
            projection, edge_states, neighbor_indices, future_mask, past_mask, node_states, sequence_features, encoder_nodes
        )
        if why is not None:
            return why
        if edge_mask.numel() != edge_states.numel() // KERNEL_WIDTH or edge_mask.requires_grad or edge_mask.device != edge_states.device:
            return "edge_mask must be a constant with one value per edge on the edge states' device"
        proj = self.node_message.hidden_projection
        if tuple(proj.weight.shape) != (KERNEL_WIDTH, KERNEL_WIDTH) or proj.bias is None:
            return "the hidden projection must be [128, 128] with a bias"
        why = self.node_transition._supports_triton(node_states, residue_mask)
        if why is not None:
            return why
        out, norm = self.node_message.output_projection, self.node_message.norm
        if tuple(out.weight.shape) != (KERNEL_WIDTH, KERNEL_WIDTH) or out.bias is None or norm.weight is None or norm.bias is None:
            return "the message output projection must be [128, 128] with a bias, its norm affine"
        if norm.eps != self.node_transition.norm.eps or self.node_message.dropout.p != self.node_transition.dropout.p:
            return "the fused node update takes one norm eps and one dropout probability for the message and the transition"
        if not all(p.is_contiguous() and p.device == node_states.device for p in (out.weight, out.bias, norm.weight, norm.bias)):
            return "the message output projection and norm parameters must be contiguous on the states' device"
        return bf16_projection_unsupported(proj.weight, proj.bias, projection.weight, projection.bias, out.weight, out.bias)

    def _forward_triton(
        self,
        node_states: torch.Tensor,
        edge_states: torch.Tensor,
        sequence_features: torch.Tensor,
        encoder_nodes: torch.Tensor,
        neighbor_indices: torch.Tensor,
        future_mask: torch.Tensor,
        past_mask: torch.Tensor,
        residue_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        *,
        pass_edge_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        from foldjet_engine.kernels.mpnn_decoder_preact.triton import decoder_message
        from foldjet_engine.kernels.mpnn_transition.triton import residual_transition

        message, transition = self.node_message, self.node_transition
        projection = cast(PackedDecoderProjection, message.input_projection)
        hidden = message.hidden_projection
        batch, length = node_states.shape[:2]
        flat_indices = neighbor_indices if batch == 1 else _flat_neighbor_indices(neighbor_indices, batch, length)
        reduced, bias_scale, *handle = decoder_message(
            node_states.contiguous(),
            edge_states,
            sequence_features.contiguous(),
            encoder_nodes.contiguous(),
            flat_indices,
            projection.weight,
            projection.bias,
            _per_edge(future_mask),
            _per_edge(past_mask),
            hidden.weight,
            hidden.bias,
            _per_edge(edge_mask),
            self.neighbor_scale,
            pass_edge_states=pass_edge_states,
        )
        # the message's output projection, dropout, residual and norm, then the transition and the residue mask: one kernel
        autocast_bf16 = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        norm = transition.norm
        node_states = residual_transition(
            node_states,
            transition.expand_projection.weight,
            transition.expand_projection.bias,
            transition.output_projection.weight,
            transition.output_projection.bias,
            norm.weight,
            norm.bias,
            eps=norm.eps,
            probability=transition.dropout.p if transition.training else 0.0,
            row_mask=residue_mask,
            out_dtype=torch.float32 if autocast_bf16 else node_states.dtype,
            message=reduced,
            message_weight=message.output_projection.weight,
            message_bias=message.output_projection.bias,
            message_scale=bias_scale,
            message_gamma=message.norm.weight,
            message_beta=message.norm.bias,
        )
        return (node_states, handle[0]) if pass_edge_states else node_states
