"""ProteinMPNN (backbone features, encoder, teacher-forced decoder, output projection) and its training objective.

The model of ProteinMPNN (J. Dauparas et al., Science 378, 49-56, 2022; https://github.com/dauparas/ProteinMPNN,
MIT, Copyright (c) 2022 Justas Dauparas), with its parameter names; the engine adds the kernels. Notice and licence:
``licenses/THIRD_PARTY_NOTICES.md``, ``licenses/ProteinMPNN-LICENSE.txt``.

_functional.py  initialiser, MPNNLayerNorm, neighbour gathers, the packed projection by blocks
features.py     RelativePositionEmbedding, BackboneFeatures (the KNN graph and its edge features), CABackboneFeatures (the Calpha-only model's)
layers.py       packed projections (PackedDecoderProjection.decode_step(): the autoregressive decoding step's own form of the decoder
                projection, query row and neighbour tables apart), node / edge message updates, the residual transition, encoder and
                decoder layers
module.py       the decoding masks, MPNNEncoder, MPNNDecoder, ProteinMPNN
ligand.py       LigandMPNN: the ligand-atom features, the ligand message layers, the scoring model (ligand_dauparas.py: released weights)
ligand_share.py inference: run the atom-atom stack once per distinct set of context atoms (share_ligand_context)
loss.py         the item-balanced cross entropy
"""

from foldjet_engine.modules.mpnn.features import BackboneFeatures, CABackboneFeatures, NeighborGraph
from foldjet_engine.modules.mpnn.ligand import LigandContextFeatures, LigandMessageLayer, LigandMPNN, LigandMPNNConfig
from foldjet_engine.modules.mpnn.ligand_share import share_ligand_context
from foldjet_engine.modules.mpnn.loss import ItemBalancedLoss, ItemBalancedLossStatistics, item_balanced_cross_entropy
from foldjet_engine.modules.mpnn.module import EncodedMPNN, ProteinMPNN, ProteinMPNNConfig, build_decoding_masks

__all__ = [
    "BackboneFeatures",
    "CABackboneFeatures",
    "EncodedMPNN",
    "ItemBalancedLoss",
    "ItemBalancedLossStatistics",
    "LigandContextFeatures",
    "LigandMPNN",
    "LigandMPNNConfig",
    "LigandMessageLayer",
    "NeighborGraph",
    "ProteinMPNN",
    "ProteinMPNNConfig",
    "build_decoding_masks",
    "item_balanced_cross_entropy",
    "share_ligand_context",
]
