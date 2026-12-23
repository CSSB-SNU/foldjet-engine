"""AlphaProtein-Novo denoiser on the engine kernels (``kernels/apnovo_step``): every kernel against float64, and the ``cuda`` backend of the prepared
denoiser against the ``pytorch`` backend and against the generic float64 network (the accuracy standard, not bit identity)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.gpu


def _rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a.double() - ref.double()).pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt().clamp_min(1e-12))


def _ln64(x, w=None, b=None):
    x = x.double()
    mean = x.mean(-1, keepdim=True)
    var = ((x * x).mean(-1, keepdim=True) - mean * mean).clamp_min(0)
    y = (x - mean) * torch.rsqrt(var + 1e-5)
    y = y if w is None else y * w.double()
    return y if b is None else y + b.double()


@pytest.mark.parametrize("rows", [1, 128, 515])
def test_modulation_and_layernorm(rows):
    from foldjet_engine.kernels import apnovo_step as K

    g = torch.Generator(device="cuda").manual_seed(0)
    act = torch.randn(rows, 512, device="cuda", generator=g) * 3 + 1
    m = torch.randn(rows, 3072, device="cuda", generator=g)
    for off in (0, 1024, 2048):
        ref = torch.sigmoid(m[:, off : off + 512].double()) * _ln64(act) + m[:, off + 512 : off + 1024].double()
        assert _rms(K.mod_ln(act.clone(), None, m, off), ref) < 1e-5
    x = torch.randn(rows, 158, device="cuda", generator=g)
    w, b = torch.randn(158, device="cuda", generator=g), torch.randn(158, device="cuda", generator=g)
    assert _rms(K.ln_rows(x, w, b), _ln64(x, w, b)) < 1e-5
    assert _rms(K.ln_rows(x, None, None), _ln64(x)) < 1e-5
    delta = torch.randn(rows, 512, device="cuda", generator=g)
    a2 = act.clone()
    h = K.mod_ln(a2, delta, m, 1024)
    assert torch.equal(a2, act + delta)
    assert _rms(h, torch.sigmoid(m[:, 1024:1536].double()) * _ln64(a2) + m[:, 1536:2048].double()) < 1e-5


@pytest.mark.parametrize("rows", [1, 64, 515])
def test_swiglu(rows):
    from foldjet_engine.kernels import apnovo_step as K

    t = torch.randn(rows, 2048, device="cuda")
    ref = F.silu(t[:, :1024].double()) * t[:, 1024:].double()
    assert _rms(K.swiglu(t), ref) < 1e-5


@pytest.mark.parametrize(
    "length,keys",
    [(64, 64), (128, 128), (192, 192), (256, 256), (320, 320), (384, 384), (448, 448), (512, 512), (128, 8), (96, 1), (64, 40)],
)
def test_attention_matches_the_reference(length, keys):
    from foldjet_engine.kernels import apnovo_step as K
    from foldjet_engine.modules.apnovo.model import attention

    g = torch.Generator(device="cuda").manual_seed(2)
    B, H, D = 2, 8, 32
    scale = D**-0.5
    low = torch.finfo(torch.bfloat16).min
    mask = torch.ones(B, keys, device="cuda")
    mask[:, keys - keys // 4 :] = 0
    if keys == 1:
        mask[:] = 0  # every key masked: a uniform row, not NaN
    kbias = torch.where(mask > 0, 0.0, low).to(torch.bfloat16)[:, None, None, :]
    pair = torch.randn(B, H, length, keys, device="cuda", generator=g).to(torch.bfloat16)
    bias = (pair + kbias).contiguous()
    p = torch.randn(B, length, 4, H, D, device="cuda", generator=g)
    got = K.attn_self(p, bias, scale) if length == keys else None
    if got is not None:
        # every tensor-core configuration (1: default .. 4: sixteen warps; 0 is the CUDA-core kernel) against the same float64 reference below
        alts = [K.attn_self(p, bias, scale, cfg) for cfg in range(5)]
        q, k, v, gate = (p[:, :, i] for i in range(4))
        avg = attention(
            q.double().to(torch.bfloat16).float().double(),
            k.to(torch.bfloat16).double(),
            v.to(torch.bfloat16).double(),
            pair.double() + kbias.double(),
            mask.double(),
            scale,
        )
        ref = avg.double().to(torch.bfloat16).double() * torch.sigmoid(gate.double())
        for out in [got, *alts]:
            assert _rms(out.view(B, length, H, D), ref) < 5e-3
    pc = torch.randn(B, length, 2, H, D, device="cuda", generator=g)
    kv = torch.randn(2, B, H, keys, D, device="cuda", generator=g).to(torch.bfloat16)
    cb = kbias.expand(B, H, length, keys)
    got = K.attn_cross(pc, kv, cb, scale)
    q = pc[:, :, 0].to(torch.bfloat16).double()
    k, v = kv[0].permute(0, 2, 1, 3).double(), kv[1].permute(0, 2, 1, 3).double()
    avg = attention(q, k, v, cb.double(), mask.double(), scale)
    ref = avg.double().to(torch.bfloat16).double() * torch.sigmoid(pc[:, :, 1].double())
    assert _rms(got.view(B, length, H, D), ref) < 5e-3
    assert torch.isfinite(got).all()


def _input(B: int, L: int, K: int, device):
    from foldjet_engine.modules.apnovo import DenoiserInput
    from foldjet_engine.modules.apnovo.model import ATOMS

    g = torch.Generator(device=device).manual_seed(3)

    def f(*s):
        return torch.randn(*s, device=device, generator=g)

    def i(hi, *s):
        return torch.randint(0, hi, s, device=device, generator=g)

    am = (torch.rand(B, L, ATOMS, device=device, generator=g) > 0.5).float()
    am[..., 0] = 1
    um = (torch.rand(B, K, ATOMS, device=device, generator=g) > 0.5).float()
    um[..., 0] = 1
    um[:, K - 1] = 0  # one padded motif row
    return DenoiserInput(
        atom_positions=f(B, L, ATOMS, 3) * 5,
        atom_mask=am,
        aatype=i(21, B, L),
        residue_index=torch.arange(L, device=device).expand(B, L).contiguous(),
        chain_index=torch.zeros(B, L, dtype=torch.long, device=device),
        sequence_mask=torch.ones(B, L, device=device),
        fixed_atom_mask=(am * (torch.rand(B, L, ATOMS, device=device, generator=g) > 0.8)),
        fixed_seq_mask=torch.zeros(B, L, device=device),
        crop_cond_aatype=i(21, B, L),
        crop_cond_positions=f(B, L, ATOMS, 3),
        self_cond_positions=f(B, L, ATOMS, 3) * 5,
        ligand_charge=torch.zeros(B, L, device=device),
        ligand_hybridization=torch.full((B, L), -1, dtype=torch.long, device=device),
        t_struct=torch.full((B,), 3.0, device=device),
        t_seq=torch.full((B,), 0.5, device=device),
        unindexed_positions=f(B, K, ATOMS, 3),
        unindexed_atom_mask=um,
        unindexed_aatype=i(21, B, K),
        unindexed_aatype_mask=torch.ones(B, K, device=device),
        unindexed_res_id=torch.arange(K, device=device).expand(B, K).contiguous(),
        unindexed_chain=torch.zeros(B, K, dtype=torch.long, device=device),
    )


def _cast(x, dtype):
    from foldjet_engine.modules.apnovo import DenoiserInput

    return DenoiserInput(**{k: (v.to(dtype) if v is not None and v.is_floating_point() else v) for k, v in vars(x).items()})


@pytest.mark.parametrize("batch,length", [(1, 64), (2, 128), (6, 128)])  # 64, 256 and 768 rows
def test_cuda_backend_against_pytorch_and_float64(batch, length):
    from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser

    torch.manual_seed(0)
    cfg = APNovoConfig(blocks=4, fourier_weight=tuple(torch.randn(256).tolist()), fourier_bias=tuple(torch.rand(256).tolist()))
    model = APNovoDenoiser(cfg).cuda().eval().requires_grad_(False)
    for p in model.parameters():
        p.normal_(0, 0.05)
    ref = APNovoDenoiser(APNovoConfig(**{**cfg.__dict__, "use_bf16": False})).cuda().double().eval().requires_grad_(False)
    ref.load_state_dict({k: v.double() for k, v in model.state_dict().items()}, strict=False)
    x = _input(batch, length, 8, "cuda")
    with torch.no_grad():
        truth = ref(_cast(x, torch.float64))
        model.prepare(backend="pytorch")
        pt = model(x)
        model.set_backend("cuda")
        assert model.unsupported(x) is None
        cu = model(x)
    for attr in ("coords", "aatype_logits", "motif_logits"):
        t = getattr(truth, attr)
        e_cuda, e_pt = _rms(getattr(cu, attr), t), _rms(getattr(pt, attr), t)
        assert e_cuda <= 1.5 * e_pt + 1e-4, (attr, e_cuda, e_pt)
        assert torch.isfinite(getattr(cu, attr)).all()


@pytest.mark.parametrize("batch,length", [(1, 128), (1, 256)])
def test_tensor_core_attention_inside_the_denoiser(batch, length):
    """The denoiser with the tensor-core self-attention (the default) stays within the accuracy of the CUDA-core kernel, also inside a captured graph."""
    from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser
    from foldjet_engine.modules.apnovo import model as M

    torch.manual_seed(0)
    cfg = APNovoConfig(blocks=4, fourier_weight=tuple(torch.randn(256).tolist()), fourier_bias=tuple(torch.rand(256).tolist()))
    model = APNovoDenoiser(cfg).cuda().eval().requires_grad_(False)
    for p in model.parameters():
        p.normal_(0, 0.05)
    x = _input(batch, length, 8, "cuda")
    model.prepare(backend="cuda")
    saved = M._TC_ATTN[0]
    try:
        with torch.no_grad():
            tc = model(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = model(x)
            graph.replay()
            torch.cuda.synchronize()
            M._TC_ATTN[0] = 0
            cuda_core = model(x)
    finally:
        M._TC_ATTN[0] = saved
    for attr in ("coords", "aatype_logits", "motif_logits"):
        assert torch.equal(getattr(tc, attr), getattr(captured, attr)), attr
        assert _rms(getattr(tc, attr), getattr(cuda_core, attr)) < 2e-3, attr


def test_cuda_backend_refuses_what_it_cannot_run():
    from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser
    from foldjet_engine.modules.primitives import BackendUnsupported

    model = APNovoDenoiser(APNovoConfig(blocks=1), backend="cuda").cuda().eval()
    x = _input(1, 64, 8, "cuda")
    assert "prepare" in model.unsupported(x)
    with pytest.raises(BackendUnsupported):
        model(x)


@pytest.mark.parametrize("batch,length,keys", [(1, 64, 8), (2, 128, 5)])
def test_pair_logits_kernels_match_the_torch_embedding(batch, length, keys):
    """The one-launch pair streams + logits against the torch embedding they replace (bf16 logits: one rounding apart at most, masked keys equal)."""
    from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser

    torch.manual_seed(1)
    cfg = APNovoConfig(blocks=1, fourier_weight=tuple(torch.randn(256).tolist()), fourier_bias=tuple(torch.rand(256).tolist()))
    model = APNovoDenoiser(cfg).cuda().eval().requires_grad_(False)
    for p in model.parameters():
        p.normal_(0, 0.1)
    x = _input(batch, length, keys, "cuda")
    x.sequence_mask[:, -3:] = 0
    with torch.no_grad():
        model.prepare(backend="cuda")
        ref = model._embed_fast(x)
        got = model._embed_engine(x)
    for name, i in (("pl", 4), ("kl", 5)):
        a, b = got[i].float(), ref[i].float()
        masked = b < -1e30
        assert torch.equal(masked, a < -1e30), name
        assert _rms(a[~masked], b[~masked]) < 1e-2, (name, _rms(a[~masked], b[~masked]))
    assert torch.equal(got[6].float().expand_as(ref[6]), ref[6].float())


def _prepared_model(blocks: int = 2):
    from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser

    torch.manual_seed(0)
    cfg = APNovoConfig(blocks=blocks, fourier_weight=tuple(torch.randn(256).tolist()), fourier_bias=tuple(torch.rand(256).tolist()))
    model = APNovoDenoiser(cfg).cuda().eval().requires_grad_(False)
    for p in model.parameters():
        p.normal_(0, 0.05)
    model.prepare(backend="cuda")
    return model


def _with_motif(x, other):
    """``x`` with the unindexed-motif tensors of ``other`` copied into ``x``'s own memory (in place: what a captured graph's inputs get)."""
    for name in ("unindexed_positions", "unindexed_atom_mask", "unindexed_aatype", "unindexed_aatype_mask", "unindexed_res_id", "unindexed_chain"):
        getattr(x, name).copy_(getattr(other, name))
    return x


def test_rebind_static_in_place():
    """``rebind_static`` makes an older motif side hold another batch's, **in the same memory**, and the forward then serves it: the output equals the one a
    side bound to that batch gives, bit for bit, and the side's tensors keep their addresses (a captured graph reads them)."""
    model = _prepared_model()
    first, second = _input(2, 128, 8, "cuda"), _input(2, 128, 8, "cuda")
    g = torch.Generator(device="cuda").manual_seed(11)
    second.unindexed_positions = torch.randn(2, 8, second.unindexed_positions.shape[-2], 3, device="cuda", generator=g)
    second.unindexed_aatype = torch.randint(0, 21, (2, 8), device="cuda", generator=g)
    with torch.no_grad():
        old = model.bind_static(first)
        assert old is not None
        addresses = [old.kv.data_ptr(), old.kl.data_ptr(), old.khat.data_ptr(), old.cb._base.data_ptr()]
        new = model.bind_static(second)  # the slot now holds the second batch's side
        assert new is not None and old.compatible(new)
        want = model(second)  # served from ``new``
        assert model._static is new
        _with_motif(first, second)  # the graph's inputs now hold the second batch ...
        model.use_static(old)
        stale = model(first)  # ... but ``old`` is still signed for the first batch's tensors' contents: not served, so built on the fly (same result)
        assert _rms(stale.coords, want.coords) < 1e-5
        model.rebind_static(old, new, first)  # ... until it is rebound in place
        assert addresses == [old.kv.data_ptr(), old.kl.data_ptr(), old.khat.data_ptr(), old.cb._base.data_ptr()]
        assert old.sig == model._static_signature(first)
        for name in ("khat", "kl", "kv"):
            assert torch.equal(getattr(old, name), getattr(new, name))
        got = model(first)
        for attr in ("coords", "aatype_logits", "motif_logits"):
            assert torch.equal(getattr(got, attr), getattr(want, attr)), attr
        model.use_static(None)
        built = model(first)  # not bound at all: the same numbers
        for attr in ("coords", "aatype_logits"):
            assert _rms(getattr(built, attr), getattr(got, attr)) < 1e-5


def test_rebind_static_refuses_other_shapes_and_unbound():
    model = _prepared_model()
    a, b = _input(1, 128, 8, "cuda"), _input(1, 128, 16, "cuda")
    with torch.no_grad():
        side_a = model.bind_static(a)
        side_b = model.bind_static(b)
        assert not side_a.compatible(side_b)
        with pytest.raises(ValueError, match="rebind_static"):
            model.rebind_static(side_a, side_b, a)
        assert model.bind_static(None) is None  # unbinding gives nothing
        model.use_static(None)


@pytest.mark.parametrize("rows", [1, 128, 515])
def test_modulation_with_folded_bias_is_the_biased_product(rows):
    """``mod_ln_bias(act, delta, m, bias, off)`` equals ``mod_ln(act, delta, m + bias, off)`` bit for bit (the same fp32 sums), with and without the residual."""
    from foldjet_engine.kernels import apnovo_step as K

    g = torch.Generator(device="cuda").manual_seed(1)
    act = torch.randn(rows, 512, device="cuda", generator=g) * 3 + 1
    m = torch.randn(rows, 3072, device="cuda", generator=g)
    bias = torch.randn(3072, device="cuda", generator=g)
    delta = torch.randn(rows, 512, device="cuda", generator=g)
    for off in (0, 1024, 2048):
        for d in (None, delta):
            a1, a2 = act.clone(), act.clone()
            h1 = K.mod_ln(a1, d, m + bias, off)
            h2 = K.mod_ln_bias(a2, d, m, bias, off)
            assert torch.equal(h1, h2), (off, d is None)
            assert torch.equal(a1, a2)


@pytest.mark.parametrize("batch,length", [(1, 64), (6, 128)])
def test_conditioning_modulation_modes_agree(batch, length):
    """The four ways of making the blocks' conditioning modulation (``model._MQ_MODE``) give the same denoiser output bit for bit."""
    from foldjet_engine.modules.apnovo import APNovoConfig, APNovoDenoiser
    from foldjet_engine.modules.apnovo import model as M

    torch.manual_seed(0)
    cfg = APNovoConfig(blocks=4, fourier_weight=tuple(torch.randn(256).tolist()), fourier_bias=tuple(torch.rand(256).tolist()))
    model = APNovoDenoiser(cfg).cuda().eval().requires_grad_(False)
    for p in model.parameters():
        p.normal_(0, 0.05)
    x = _input(batch, length, 8, "cuda")
    outs = {}
    previous = M._MQ_MODE[0]
    try:
        with torch.no_grad():
            model.prepare(backend="cuda")
            for mode in (0, 1, 2, 3):
                M._MQ_MODE[0] = mode
                outs[mode] = model(x)
    finally:
        M._MQ_MODE[0] = previous
    for mode in (1, 2, 3):
        for attr in ("coords", "aatype_logits", "motif_logits"):
            assert torch.equal(getattr(outs[mode], attr), getattr(outs[0], attr)), (mode, attr)
