"""Share the LigandMPNN atom-atom stack between residues that see the same ligand atoms (teacher-forced inference only).

The atom-atom layers (the original's ``y_context_encoder_layers``) read no residue state and are permutation-equivariant in the atoms, and a
masked slot neither sends a message nor keeps a state. Residues whose valid context atoms are the same SET (element and coordinates, in any
order) therefore have the same atom states up to that permutation. :func:`share_ligand_context` finds those groups once, outside the
compiled / captured region; :class:`~foldjet_engine.modules.mpnn.ligand.LigandMPNN` runs the atom-pair features and the atom layers once per
distinct set and gathers each residue's atom states back through the permutation.
"""

from __future__ import annotations

import functools
import random

import torch

#: Smallest padded number of distinct sets, and the largest padded fraction of the residue rows at which sharing is still returned.
MIN_SETS = 8
MAX_FRACTION = 0.75


@functools.lru_cache(maxsize=16)
def _hash_weights(atoms: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed odd 64-bit multipliers: ``[4]`` for one atom (element, x, y, z), ``[atoms * 4]`` for a residue's canonical atom list."""
    generator = random.Random(0x11D)
    weights = [generator.getrandbits(63) * 2 + 1 - 2**63 for _ in range(4 + atoms * 4)]
    weights = torch.tensor(weights, dtype=torch.int64, device=device)
    return weights[:4], weights[4:]


def share_ligand_context(
    ligand_coordinates: torch.Tensor,
    ligand_types: torch.Tensor,
    ligand_mask: torch.Tensor,
    *,
    min_sets: int = MIN_SETS,
    max_fraction: float = MAX_FRACTION,
) -> dict[str, torch.Tensor]:
    """Group the ``B * L`` residue rows by their set of valid ligand atoms.

    Args are the model's own ligand inputs (``[B, L, M, 3]``, ``[B, L, M]``, ``[B, L, M]``). Returns the extra keyword arguments of
    :class:`~foldjet_engine.modules.mpnn.ligand.LigandMPNN` -- ``model(**inputs, **share_ligand_context(...))``:

    * ``ligand_set_atoms [U, M]`` (int64): for each distinct set, the flat ``[B * L * M]`` slots of one residue that has it, in canonical
      atom order (masked slots last). ``U`` is the number of distinct sets rounded up to a power of two (at least ``min_sets``), so that
      compiled and captured code sees few shapes; the padding rows repeat the first set and are never read.
    * ``ligand_atom_index [B, L, M]`` (int64): the flat ``[U * M]`` position that holds the state of each residue slot.

    Returns ``{}`` (run the model as usual) when ``U`` would exceed ``max_fraction * B * L``. Two atoms are the same only if element and
    coordinates are bit-identical (atoms picked from one ligand array are); the grouping is verified exactly, hashing only proposes it.
    The indices belong to these tensors: compute them again whenever the ligand inputs change. Runs on the inputs' device and reads the
    number of sets back to the host, so call it outside ``torch.compile`` and CUDA-graph capture.
    """
    batch, length, atoms = ligand_mask.shape
    rows = batch * length
    if rows == 0 or min_sets > max_fraction * rows:
        return {}
    device = ligand_mask.device
    with torch.no_grad():
        valid = ligand_mask.reshape(rows, atoms) > 0
        coordinates = ligand_coordinates.reshape(rows, atoms, 3).contiguous()
        bits = coordinates.view(torch.int64) if coordinates.dtype == torch.float64 else coordinates.float().view(torch.int32)
        # one atom as (element, x, y, z); a masked slot is the same atom (-1, 0, 0, 0) whatever it holds
        atom = torch.cat((ligand_types.reshape(rows, atoms, 1).long(), bits.long()), dim=-1)  # [rows, M, 4]
        atom = torch.where(valid[..., None], atom, _masked_atom(device))
        atom_weights, row_weights = _hash_weights(atoms, device)
        key = (atom * atom_weights).sum(-1)
        # canonical order of a residue's atoms: by key, masked slots last (equal keys are equal atoms, up to a collision)
        key = torch.where(valid, key >> 1, torch.iinfo(torch.int64).max)
        order = torch.argsort(key, dim=1)  # canonical position -> slot
        canonical = torch.gather(atom, 1, order[..., None].expand(-1, -1, 4)).reshape(rows, atoms * 4)
        distinct, group = torch.unique((canonical * row_weights).sum(1), return_inverse=True)
        count = distinct.numel()
        padded = max(min_sets, 1 << (count - 1).bit_length())
        if padded > max_fraction * rows:
            return {}
        # one residue of every set (any of them: they hold the same atoms)
        first = group.new_empty(count).scatter_(0, group, torch.arange(rows, device=device))
        if not torch.equal(canonical.index_select(0, first.index_select(0, group)), canonical):  # a 64-bit collision: do not share
            return {}
        set_atoms = first[:, None] * atoms + order.index_select(0, first)
        set_atoms = torch.cat((set_atoms, set_atoms[:1].expand(padded - count, -1)))
        position = torch.arange(atoms, device=device).expand(rows, -1)
        slot_position = torch.empty_like(order).scatter_(1, order, position)  # slot -> canonical position
        atom_index = (group[:, None] * atoms + slot_position).reshape(batch, length, atoms)
    return {"ligand_set_atoms": set_atoms.contiguous(), "ligand_atom_index": atom_index.contiguous()}


@functools.lru_cache(maxsize=4)
def _masked_atom(device: torch.device) -> torch.Tensor:
    return torch.tensor((-1, 0, 0, 0), dtype=torch.int64, device=device)


__all__ = ["MAX_FRACTION", "MIN_SETS", "share_ligand_context"]
