"""Public ``BackendModule`` library for AlphaFold 3-style structure prediction and protein design.

Every module provides a ``"pytorch"`` reference backend alongside interchangeable accelerated backends
(``"cuda"``, ``"triton"``, ``"cueq"``, ``"anthropic"``, and opt-in ``"engine-fp8"``).

Use :func:`list_modules`, :func:`describe_modules`, and :func:`get_module` to discover available modules
programmatically, or run ``foldjet-engine modules`` from the CLI. See ``docs/module_reference.md`` for
the full per-module API reference.
"""

from typing import TypeGuard

from foldjet_engine.errors import KernelBuildError
from foldjet_engine.modules.atom_dit import (
    AtomDiT,
    AtomDiTBoltz2,
    AtomDiTChai1,
    AtomDiTESMFold2,
    AtomDiTESMFold2Pair,
    AtomDiTMiniWorld,
    AtomDiTOpenFold3,
    AtomDiTProtenix,
    AtomDiTRoseTTAFold3,
    SWA3DRoPEAttention,
    SWAAtomTransformer,
)
from foldjet_engine.modules.attention import (
    AttentionPairBias,
    AugmentedAttentionPairBias,
    BiasOnlyAttention,
    FlatQKNormAugmentedAttention,
    UngatedAugmentedAttention,
)
from foldjet_engine.modules.backbone_update import BackboneFrameUpdate, backbone_update
from foldjet_engine.modules.dit_stack import AtomDiTStack, TokenDiTStack, from_shared_pair
from foldjet_engine.modules.embedder import InputFeatureEmbedder
from foldjet_engine.modules.esm3 import AddLayerNorm, GeometricAttentionCore, QKNormRotary, RotaryQK, SwiGLUGate
from foldjet_engine.modules.init import apply_init, describe_init
from foldjet_engine.modules.ipa import InvariantPointAttention, load_af2_multimer_state_dict
from foldjet_engine.modules.msa import (
    MSAColumnAttention,
    MSAColumnGlobalAttention,
    MSAPairWeightedAveraging,
    MSARowAttentionWithPairBias,
    OuterProduct,
    OuterProductMean,
    load_af2_msa_attention_state_dict,
    msa_attention_transition,
)
from foldjet_engine.modules.norm import AdaptiveLayerNorm, AdaptiveRMSNorm, IdentityAdaptiveLayerNorm, LayerNorm, RMSNorm
from foldjet_engine.modules.pair_embed import PairEmbedAdaLN, PairEmbedCA, PairEmbedGeom
from foldjet_engine.modules.pair_geometry import PairGeometry, pair_geometry
from foldjet_engine.modules.pair_input import TemplatePairInput, template_pair_input
from foldjet_engine.modules.pair_prologue import PairPrologueCast, pair_prologue_cast
from foldjet_engine.modules.pairformer import Pairformer, PairformerBlock, PairformerConfig
from foldjet_engine.modules.primitives import BackendModule, BackendUnsupported, Dropout, Linear, MasterWeights, MPLinear
from foldjet_engine.modules.reduced_pair_attention import ReducedPairAttention, reduced_pair_attention
from foldjet_engine.modules.residual import ParallelResidual, parallel_residual
from foldjet_engine.modules.rfd4 import RFD4AttentionBlock, RFD4PairUpdate, RFD4Trunk, RFD4TrunkConfig, load_rfd4_trunk_state_dict
from foldjet_engine.modules.sampler_ops import AlignEuler, AugmentNoise, PoolAtoms
from foldjet_engine.modules.smooth_lddt import SmoothLddtLoss
from foldjet_engine.modules.stream import StreamAddCast, stream_add_cast
from foldjet_engine.modules.token_dit import (
    TokenDiT,
    TokenDiTBoltz2,
    TokenDiTChai1,
    TokenDiTMiniWorld,
    TokenDiTMiniWorldBiasOnly,
    TokenDiTProtenix,
    TokenDiTRoseTTAFold3,
)
from foldjet_engine.modules.token_pair_init import TokenPairInit
from foldjet_engine.modules.transition import ConditionedTransition, Transition, TransitionAF2, UpGatedConditionedTransition
from foldjet_engine.modules.triangle import (
    BidirectionalTriangleAttention,
    BidirectionalTriangleMultiplication,
    TriangleAttention,
    TriangleAttentionAF2,
    TriangleAttentionAF3,
    TriangleAttentionChai1,
    TriangleAttentionChai1Confidence,
    TriangleAttentionRF3,
    TriangleMultiplication,
    TriangleMultiplicationAF2,
    TriangleMultiplicationRF3,
)

__all__ = [
    "AdaptiveLayerNorm",
    "AdaptiveRMSNorm",
    "AddLayerNorm",
    "AlignEuler",
    "AtomDiT",
    "AtomDiTBoltz2",
    "AtomDiTChai1",
    "AtomDiTESMFold2",
    "AtomDiTESMFold2Pair",
    "AtomDiTMiniWorld",
    "AtomDiTOpenFold3",
    "AtomDiTProtenix",
    "AtomDiTRoseTTAFold3",
    "AtomDiTStack",
    "AttentionPairBias",
    "AugmentNoise",
    "AugmentedAttentionPairBias",
    "BackboneFrameUpdate",
    "BackendModule",
    "BackendUnsupported",
    "BiasOnlyAttention",
    "BidirectionalTriangleAttention",
    "BidirectionalTriangleMultiplication",
    "ConditionedTransition",
    "Dropout",
    "FlatQKNormAugmentedAttention",
    "GeometricAttentionCore",
    "IdentityAdaptiveLayerNorm",
    "InputFeatureEmbedder",
    "InvariantPointAttention",
    "KernelBuildError",
    "LayerNorm",
    "Linear",
    "MPLinear",
    "MSAColumnAttention",
    "MSAColumnGlobalAttention",
    "MSAPairWeightedAveraging",
    "MSARowAttentionWithPairBias",
    "MasterWeights",
    "OuterProduct",
    "OuterProductMean",
    "PairEmbedAdaLN",
    "PairEmbedCA",
    "PairEmbedGeom",
    "PairGeometry",
    "PairPrologueCast",
    "Pairformer",
    "PairformerBlock",
    "PairformerConfig",
    "ParallelResidual",
    "PoolAtoms",
    "QKNormRotary",
    "RFD4AttentionBlock",
    "RFD4PairUpdate",
    "RFD4Trunk",
    "RFD4TrunkConfig",
    "RMSNorm",
    "ReducedPairAttention",
    "RotaryQK",
    "SWA3DRoPEAttention",
    "SWAAtomTransformer",
    "SmoothLddtLoss",
    "StreamAddCast",
    "SwiGLUGate",
    "TemplatePairInput",
    "TokenDiT",
    "TokenDiTBoltz2",
    "TokenDiTChai1",
    "TokenDiTMiniWorld",
    "TokenDiTMiniWorldBiasOnly",
    "TokenDiTProtenix",
    "TokenDiTRoseTTAFold3",
    "TokenDiTStack",
    "TokenPairInit",
    "Transition",
    "TransitionAF2",
    "TriangleAttention",
    "TriangleAttentionAF2",
    "TriangleAttentionAF3",
    "TriangleAttentionChai1",
    "TriangleAttentionChai1Confidence",
    "TriangleAttentionRF3",
    "TriangleMultiplication",
    "TriangleMultiplicationAF2",
    "TriangleMultiplicationRF3",
    "UngatedAugmentedAttention",
    "UpGatedConditionedTransition",
    "apply_init",
    "backbone_update",
    "describe_init",
    "describe_modules",
    "from_shared_pair",
    "get_module",
    "list_modules",
    "load_af2_msa_attention_state_dict",
    "load_af2_multimer_state_dict",
    "load_rfd4_trunk_state_dict",
    "msa_attention_transition",
    "pair_geometry",
    "pair_prologue_cast",
    "parallel_residual",
    "reduced_pair_attention",
    "stream_add_cast",
    "template_pair_input",
]


def _is_backend_module(obj: object) -> TypeGuard[type[BackendModule]]:
    return isinstance(obj, type) and issubclass(obj, BackendModule) and obj is not BackendModule


def describe_modules() -> dict[str, tuple[str, ...]]:
    """Return ``{class_name: backends_tuple}`` for every exported :class:`BackendModule`."""
    out: dict[str, tuple[str, ...]] = {}
    ns = globals()
    for name in sorted(__all__):
        obj = ns.get(name)
        if _is_backend_module(obj):
            out[name] = tuple(obj.backends)
    return out


def list_modules(backend: str | None = None) -> tuple[str, ...]:
    """Return exported :class:`BackendModule` names, optionally filtered by ``backend``."""
    table = describe_modules()
    if backend is None:
        return tuple(table)
    known_backends = sorted({b for backends in table.values() for b in backends})
    if backend not in known_backends:
        msg = f"Unknown backend {backend!r} (valid backends: {', '.join(known_backends)})."
        raise ValueError(msg)
    return tuple(name for name, backends in table.items() if backend in backends)


def get_module(name: str) -> type[BackendModule]:
    """Look up an exported :class:`BackendModule` class by name, suggesting close matches on typos."""
    ns = globals()
    obj = ns.get(name)
    if _is_backend_module(obj):
        return obj
    import difflib

    known = list(describe_modules())
    close = difflib.get_close_matches(name, known, n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    msg = f"Unknown foldjet_engine module {name!r}.{hint} Call foldjet_engine.modules.list_modules() to see all {len(known)} modules."
    raise KeyError(msg)
