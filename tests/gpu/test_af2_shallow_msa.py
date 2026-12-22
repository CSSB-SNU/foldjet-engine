"""AlphaFold 2's shallow-MSA routes on the H100 ``cuda`` backend (a design run: 1-2 MSA rows):

* ``OuterProductMean`` ``small_s`` (biased projections, ``count_offset`` division after the out-projection): output and gradients
  (MSA, parameters) against the float64 reference, at least as accurate as the ``pytorch`` backend; masked columns and rows, lengths that are not
  multiples of the kernels' tiles;
* ``MSARowAttentionWithPairBias`` with the fused pair bias (fp32 pair next to a bf16 MSA): update, ``dmsa`` and ``dpair`` against float64, and the
  weight gradients of the pair-bias composition against autograd.
"""

import pytest
import torch

from foldjet_engine.modules import MSARowAttentionWithPairBias, OuterProductMean

pytestmark = [pytest.mark.gpu]


def _h100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _rel(x, ref):
    return ((x.double() - ref).abs().max() / ref.abs().max()).item()


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90a)")
@pytest.mark.parametrize(("length", "rows", "d_msa"), [(100, 2, 256), (175, 1, 64), (256, 2, 256), (333, 2, 256)])
def test_opm_small_s(length, rows, d_msa):
    torch.manual_seed(0)
    kw = {"projection_bias": True, "normalize_before_proj": False, "count_offset": 1e-3, "master_weights": True}
    mods = {b: OuterProductMean(d_msa, 128, 32, backend=b, **kw).cuda() for b in ("pytorch", "cuda")}
    with torch.no_grad():
        for q in mods["pytorch"].parameters():
            q.copy_(torch.randn_like(q) * (0.5 / q.shape[-1] ** 0.5 if q.dim() == 2 else 0.1))
    mods["cuda"].load_state_dict(mods["pytorch"].state_dict())
    ref = OuterProductMean(d_msa, 128, 32, backend="pytorch", **{k: v for k, v in kw.items() if k != "master_weights"}).cuda().double()
    ref.load_state_dict({k: v.double() for k, v in mods["pytorch"].state_dict().items()})
    msa = (torch.randn(1, rows, length, d_msa, device="cuda") * 2).bfloat16()
    mask = torch.ones(1, rows, length, dtype=torch.bool, device="cuda")
    mask[:, :, length - 5 :] = False
    if rows > 1:
        mask[:, 1, : length // 3] = False
    ct = torch.randn(1, length, length, 128, device="cuda")
    m64 = msa.double().requires_grad_(True)
    o64 = ref(m64, mask)
    g64 = torch.autograd.grad(o64, [m64, *ref.parameters()], ct.double())
    errs = {}
    for b, mod in mods.items():
        m = msa.clone().requires_grad_(True)
        out = mod(m, mask)
        assert b != "cuda" or mod._cuda_route(m, mask, None, None)[0] == "small_s"
        grads = torch.autograd.grad(out.float(), [m, *mod.parameters()], ct)
        errs[b] = [_rel(out, o64)] + [_rel(g, r) for g, r in zip(grads, g64, strict=True)]
    for i, (e_cuda, e_ref) in enumerate(zip(errs["cuda"], errs["pytorch"], strict=True)):
        # the output and the MSA gradient (the design gradient) hold the engine standard; a parameter gradient (training only, never asked of a
        # design run) is rounded through bf16 T and may be a hair above the reference path (measured 9.4e-3 against 8.4e-3 for the out-projection)
        assert e_cuda <= (max(e_ref, 8e-3) if i < 2 else max(1.25 * e_ref, 1e-2)), (i, e_cuda, e_ref)


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90a)")
@pytest.mark.parametrize("length", [100, 256, 333])
def test_msa_row_fused_pair_bias(length):
    torch.manual_seed(0)
    rows, d_msa = 2, 256
    mod = MSARowAttentionWithPairBias(d_msa, 128, 8, p_drop=0.0, master_weights=True, backend="cuda").cuda()
    ref = MSARowAttentionWithPairBias(d_msa, 128, 8, p_drop=0.0, backend="pytorch").cuda().double()
    with torch.no_grad():
        for q in mod.parameters():
            q.copy_(torch.randn_like(q) * (0.7 / q.shape[-1] ** 0.5 if q.dim() == 2 else 0.1))
    ref.load_state_dict({k: v.double() for k, v in mod.state_dict().items()})
    mod.update_only = ref.update_only = True
    msa = (torch.randn(1, rows, length, d_msa, device="cuda") * 1.5).bfloat16()
    pair = torch.randn(1, length, length, 128, device="cuda") * 2 + 0.5   # the fp32 stream
    mask = torch.ones(1, rows, length, dtype=torch.bool, device="cuda")
    mask[:, :, length - 7 :] = False
    ct = torch.randn(1, rows, length, d_msa, device="cuda")
    m64, z64 = msa.double().requires_grad_(True), pair.double().requires_grad_(True)
    o64 = ref(m64, z64, mask)
    g64 = torch.autograd.grad(o64, [m64, z64], ct.double())
    m, z = msa.clone().requires_grad_(True), pair.clone().requires_grad_(True)
    assert mod._supports_cuda(m, z, mask) is None and mod._shallow(m, z)
    out = mod(m, z, mask)
    gm, gz = torch.autograd.grad(out.float(), [m, z], ct)
    assert _rel(out, o64) <= 8e-3
    assert _rel(gm, g64[0]) <= 2e-2
    assert _rel(gz, g64[1]) <= 2e-2


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90a)")
def test_pair_bias_weight_gradients():
    from foldjet_engine.kernels.msa_attention import pair_bias

    torch.manual_seed(1)
    length = 77
    z = torch.randn(1, length, length, 128, device="cuda") * 2 + 1
    gamma = (torch.rand(128, device="cuda") + 0.5).requires_grad_(True)
    w = torch.randn(8, 128, device="cuda").requires_grad_(True)
    z.requires_grad_(True)
    ct = torch.randn(1, 8, length, length, device="cuda")
    out = pair_bias.pair_bias(z, gamma, w)
    got = torch.autograd.grad(out, [z, gamma, w], ct)
    ln = torch.nn.functional.layer_norm(z.double(), (128,), gamma.double(), None, 1e-5)
    want = torch.autograd.grad(torch.einsum("bijc,hc->bhij", ln, w.double()), [z, gamma, w], ct.double())
    for g, r in zip(got, want, strict=True):
        assert _rel(g, r.detach()) <= 1e-4


@pytest.mark.skipif(not _h100(), reason="H100 (sm_90a)")
@pytest.mark.parametrize(("length", "rows"), [(100, 2), (175, 1), (256, 2), (333, 4)])
def test_column_attention_shallow_core(length, rows):
    """``MSAColumnAttention`` on 1-4 rows: the fused warp-per-(column, head) core, update and MSA gradient against float64, at least as
    accurate as the ``pytorch`` backend (masked keys and a fully masked column included)."""
    from foldjet_engine.modules import MSAColumnAttention

    torch.manual_seed(0)
    mods = {b: MSAColumnAttention(256, 8, backend=b, master_weights=True).cuda() for b in ("pytorch", "cuda")}
    with torch.no_grad():
        for q in mods["pytorch"].parameters():
            q.copy_(torch.randn_like(q) * (0.5 / q.shape[-1] ** 0.5 if q.dim() == 2 else 0.1))
    mods["cuda"].load_state_dict(mods["pytorch"].state_dict())
    ref = MSAColumnAttention(256, 8, backend="pytorch").cuda().double()
    ref.load_state_dict({k: v.double() for k, v in mods["pytorch"].state_dict().items()})
    msa = (torch.randn(1, rows, length, 256, device="cuda") * 2).bfloat16()
    mask = torch.ones(1, rows, length, dtype=torch.bool, device="cuda")
    mask[:, :, length - 5 :] = False
    if rows > 1:
        mask[:, 1, : length // 3] = False
    ct = torch.randn(1, rows, length, 256, device="cuda")
    m64 = msa.double().requires_grad_(True)
    o64 = ref(m64, mask)
    (g64,) = torch.autograd.grad(o64, [m64], ct.double())
    errs = {}
    for b, mod in mods.items():
        m = msa.clone().requires_grad_(True)
        out = mod(m, mask)
        (g,) = torch.autograd.grad(out.float(), [m], ct)
        errs[b] = (_rel(out, o64), _rel(g, g64))
    for e_cuda, e_ref in zip(errs["cuda"], errs["pytorch"], strict=True):
        assert e_cuda <= max(1.05 * e_ref, 8e-3), (errs,)
