"""The token alphabet of ESM-IF1 (``Alphabet.from_architecture("invariant_gvp")`` of facebookresearch/esm, MIT) and the legacy
coordinate / confidence batching its ``CoordBatchConverter`` does, without the ``esm`` package (no biotite, no fairseq)."""

from __future__ import annotations

import math

import torch

#: ``esm.constants.proteinseq_toks["toks"]``
STANDARD = ("L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O", ".", "-")
_PREPEND = ("<null_0>", "<pad>", "<eos>", "<unk>")
_APPEND = ("<mask>", "<cath>", "<af2>")


def _build() -> list[str]:
    toks = [*_PREPEND, *STANDARD]
    toks.extend(f"<null_{i + 1}>" for i in range((8 - len(toks) % 8) % 8))
    toks.extend(_APPEND)
    return toks


#: Token strings by index (35 entries).
TOKENS: tuple[str, ...] = tuple(_build())
INDEX: dict[str, int] = {t: i for i, t in enumerate(TOKENS)}
PAD = INDEX["<pad>"]
MASK = INDEX["<mask>"]
CATH = INDEX["<cath>"]
UNK = INDEX["<unk>"]
#: The twenty amino acids, in the order of the one-letter codes (token indices of ``AMINO_ACIDS``).
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def encode(sequence: str) -> list[int]:
    """Token indices of a one-letter sequence (unknown letters are ``<unk>``)."""
    return [INDEX.get(c, UNK) for c in sequence]


def decode(tokens) -> str:
    """The one-letter string of token indices (special tokens print as their name)."""
    return "".join(TOKENS[int(t)] for t in tokens)


def pack_coordinates(
    coordinates: list[torch.Tensor], confidence: list[torch.Tensor | float | None] | None = None, length: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The encoder inputs of ``CoordBatchConverter.__call__``: ``coords [B, T, 3, 3]`` (N, CA, C), ``confidence [B, T]`` and
    ``padding_mask [B, T]`` with ``T = max(L) + 2``.

    One ``inf`` row is put before and after each backbone (the original's "legacy reasons": non-finite, so no coordinates, but not padding),
    shorter backbones and anything up to ``length`` are NaN-padded; a residue whose N x-coordinate is NaN is padding. A residue with a
    non-finite coordinate has confidence -1, padding too.
    """
    batch = len(coordinates)
    longest = max(c.shape[0] for c in coordinates) + 2
    total = longest if length is None else max(length, longest)
    coords = torch.full((batch, total, 3, 3), float("nan"), dtype=torch.float32)
    conf = torch.full((batch, total), -1.0, dtype=torch.float32)
    for i, c in enumerate(coordinates):
        n = c.shape[0]
        coords[i, 0] = math.inf
        coords[i, n + 1] = math.inf
        coords[i, 1 : n + 1] = c.to(torch.float32)
        value = None if confidence is None else confidence[i]
        if value is None:
            value = 1.0
        row = torch.full((n,), float(value)) if not isinstance(value, torch.Tensor) else value.to(torch.float32)
        conf[i, 1 : n + 1] = row
        conf[i, 0] = -1.0
        conf[i, n + 1] = -1.0
    padding_mask = torch.isnan(coords[:, :, 0, 0])
    coord_mask = torch.isfinite(coords.sum(-2).sum(-1))
    conf = conf * coord_mask + (-1.0) * padding_mask
    return coords, conf, padding_mask
