"""Model-level ops. Every module is a :class:`~foldjet_engine.modules.primitives.BackendModule`: its ``"pytorch"`` backend is the
reference (the single source of truth) every kernel backend is checked against.

One file per op family; a folder only where a family needs several files:

    primitives.py  the backend mechanism and the layers the ops compose (Linear, Dropout, MPLinear, MasterWeights, master_linear, ...)
    functional.py  pure functions of the model math (gates, rotary, the sampler's Kabsch / churn / Euler glue, smooth LDDT)
    norm.py        LayerNorm, RMSNorm, AdaptiveLayerNorm, IdentityAdaptiveLayerNorm, AdaptiveRMSNorm
    transition.py  Transition (+ AF2: the ReLU MLP), ConditionedTransition, UpGatedConditionedTransition
    msa.py         OuterProduct, OuterProductMean, MSAPairWeightedAveraging, and AlphaFold 2's MSA attentions:
                   MSARowAttentionWithPairBias, MSAColumnAttention, MSAColumnGlobalAttention
    triangle.py    TriangleAttention (+ AF2 / AF3 / RF3 / Chai1 / Chai1Confidence), TriangleMultiplication (+ AF2 / RF3), the
                   bidirectional blocks
    pairformer.py  PairformerBlock, Pairformer, PairformerConfig
    mpnn/          ProteinMPNN (features, layers, model, loss)
    attention.py   AttentionPairBias, AugmentedAttentionPairBias (+ FlatQKNorm / Ungated variants), BiasOnlyAttention
    token_dit.py   TokenDiT (selector) + one block class per model: TokenDiTProtenix (also AF3) / Boltz2 / RoseTTAFold3 / Chai1 /
                   MiniWorld / MiniWorldBiasOnly
    atom_dit.py    AtomDiT (selector) + one block class per model: AtomDiTOpenFold3 (also AF3) / Boltz2 / RoseTTAFold3 / Chai1 / Protenix /
                   ESMFold2 / MiniWorld, SWA3DRoPEAttention, SWAAtomTransformer
    dit_stack.py   TokenDiTStack / AtomDiTStack (n blocks of one model, run in order), from_shared_pair (a released stack's shared pair
                   norm)
    residual.py    ParallelResidual / parallel_residual (the fused residual add of parallel branches: x + sum_i (y_i - x))
    rfd4.py        RFD4Trunk, RFD4AttentionBlock, RFD4PairUpdate (RFD4-Proteina's flow-model trunk, upstream parameter names)
    embedder.py    InputFeatureEmbedder
    smooth_lddt.py SmoothLddtLoss (the diffusion loss, AF3 Algorithm 27)
    stream.py      StreamAddCast / stream_add_cast (an fp32 residual stream's add fused with the next operation's bf16 cast)
    pair_input.py  TemplatePairInput / template_pair_input (Genie 3: the template-conditioned pair input, broadcast sum and zero pad in one pass)
    pair_prologue.py PairPrologueCast / pair_prologue_cast (an fp32 pair stream plus the two per-token projections of the single stream, fused with the bf16 cast)
    reduced_pair_attention.py ReducedPairAttention / reduced_pair_attention (Genie 3 reduced IPA: pair-bias attention and pair read-out in one pass over the fp32 pair stream)
    backbone_update.py BackboneFrameUpdate / backbone_update (a structure layer's frame update: the 6-column Linear, the unit quaternion and the frame composition in one kernel)
    pair_geometry.py PairGeometry / pair_geometry (Genie 3's Frenet frames, quaternions, pair quaternion and distance bins of the noisy trace in two kernels)
    sampler_ops.py AugmentNoise, AlignEuler, PoolAtoms (the diffusion sampler's glue and the atom encoder's pooling)
    esm3.py        RotaryQK, SwiGLUGate, GeometricAttentionCore, QKNormRotary, AddLayerNorm (the ESM3 trunk block's rotary embedding of q / k, SwiGLU gate, geometric-attention core, the fused q / k LayerNorm + rotary and the fused residual add + LayerNorm; no parameters)
    esm_if1/       ESMIF1, ESMIF1DecoderStep (ESM-IF1 inverse folding: GVP encoder, Transformer decoder, the decoding step as a backend module)
    apnovo/        APNovoDenoiser (AlphaProtein Novo's denoiser, upstream Flax parameter names)
    pair_embed.py  PairEmbedAdaLN, PairEmbedGeom, PairEmbedCA (La-Proteina's pair embeddings: the denoiser's pair builder, the
                   autoencoder's encoder / decoder pair)
    token_pair_init.py  TokenPairInit (the input feature embedder's token-pair initialisation: left + right + relative-position and
                   bond Linears)
    ipa.py         InvariantPointAttention (AlphaFold 2 / AlphaFold-Multimer structure module: the point attention with the frames)
    boltz_step_rows.py  AtomEncoderIn, AtomTokenPool, AtomGatherAdd, AtomPositionHead (a Boltz-2 / BoltzGen diffusion step's atom <-> token row transfers; no parameters)
    mini_triangle.py  MiniTriangularUpdate (BoltzGen's bi-directional triangular update)
    token_distance.py TokenDistanceEncoder (BoltzGen's per-backbone-atom distance pair feature)
    rfd4_ae.py, rfd4_embed.py, rfd4_heads.py, rfd4_seqfeat.py  the H100 kernel connections of RFD4-Proteina's AE encoder, pair builder, output heads / losses and
                   per-token features (functions that attach to upstream's modules, not classes)
    dit_variant_cuda.py, _anthropic.py, _cueq.py  the A100 'cuda' paths of the Boltz-2 / RoseTTAFold3 / Chai-1 block variants; the loaders of the "anthropic" and "cueq" backends
    init.py        apply_init / describe_init: parameter initialisation from presets (init_presets/*.yaml) and config (docs/init.md)
"""

from foldjet_engine.kernels._nvcc import KernelBuildError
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


def describe_modules() -> dict[str, tuple[str, ...]]:
    """Return ``{class_name: backends_tuple}`` for every exported :class:`BackendModule`."""
    out: dict[str, tuple[str, ...]] = {}
    ns = globals()
    for name in sorted(__all__):
        obj = ns.get(name)
        if isinstance(obj, type) and issubclass(obj, BackendModule) and obj is not BackendModule:
            out[name] = tuple(obj.backends)
    return out


def list_modules(backend: str | None = None) -> tuple[str, ...]:
    """Return exported :class:`BackendModule` names, optionally filtered by ``backend``."""
    table = describe_modules()
    if backend is None:
        return tuple(table)
    return tuple(name for name, backends in table.items() if backend in backends)


def get_module(name: str) -> type[BackendModule]:
    """Look up an exported :class:`BackendModule` class by name, suggesting close matches on typos."""
    ns = globals()
    obj = ns.get(name)
    if isinstance(obj, type) and issubclass(obj, BackendModule) and obj is not BackendModule:
        return obj
    import difflib

    known = list(describe_modules())
    close = difflib.get_close_matches(name, known, n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    msg = f"Unknown foldjet_engine module {name!r}.{hint} Call foldjet_engine.modules.list_modules() to see all {len(known)} modules."
    raise KeyError(msg)
