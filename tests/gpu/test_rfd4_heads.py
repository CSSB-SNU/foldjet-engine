"""RFD4 output heads and training losses (``kernels/rfd4_heads``) against fp64.

Heads: three RMSNorm(w_k) + Linear(W_k) heads on one input, the third detached; against fp64, with upstream's bf16 recipe (RMSNorm
output in bf16, bf16 Linear) as the yardstick (output, input gradient, every weight gradient). Losses: upstream's formulas
(flow matching with velocity outputs on both modes with a loss weight, signed volume, sequence and insertion cross entropy, the
log-only values) written out in fp64 on the same bf16 network outputs; the kernels compute in fp32."""

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 only"
)


def _err(x, ref):
    d = x.double() - ref
    return (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt().clamp_min(1e-30)).item(), d.abs().max().item()


def _check(name, eng, rec, ref, factor=3.0):
    er, em = _err(eng, ref)
    rr, rm = _err(rec, ref)
    assert er <= factor * rr + 1e-6, f"{name}: rms {er:.3e} vs recipe {rr:.3e}"
    assert em <= factor * rm + 1e-5, f"{name}: max {em:.3e} vs recipe {rm:.3e}"


@pytest.mark.parametrize("rows,d", [(300, 256), (1024, 768)])
def test_heads(rows, d):
    from foldjet_engine.kernels.rfd4_heads.cuda import ops

    g = torch.Generator(device="cuda").manual_seed(0)
    widths = [3, 32, 147]
    s = torch.randn(rows, d, device="cuda", generator=g).to(torch.bfloat16)
    ws = [(1 + 0.2 * torch.randn(d, device="cuda", generator=g)).requires_grad_(True) for _ in widths]
    Ws = [(torch.randn(o, d, device="cuda", generator=g) / math.sqrt(d)).requires_grad_(True) for o in widths]
    gs = [torch.randn(rows, o, device="cuda", generator=g) for o in widths]
    eps = 1e-5

    def run(x, w_list, W_list, dtype, recipe):
        outs = []
        for k in range(3):
            xin = x if k < 2 else x.detach()
            if recipe:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    nrm = torch.nn.functional.rms_norm(xin, (d,), w_list[k], eps).to(torch.bfloat16)
                    outs.append(torch.nn.functional.linear(nrm, W_list[k]))
            else:
                r = torch.rsqrt(xin.pow(2).mean(-1, keepdim=True) + eps)
                outs.append((xin * r * w_list[k]) @ W_list[k].t())
        return outs

    s64 = s.double().requires_grad_(True)
    w64 = [w.detach().double().requires_grad_(True) for w in ws]
    W64 = [w.detach().double().requires_grad_(True) for w in Ws]
    o64 = run(s64, w64, W64, torch.float64, False)
    sum((o * gg.double()).sum() for o, gg in zip(o64, gs, strict=False)).backward()
    sr = s.clone().requires_grad_(True)
    wr = [w.detach().clone().requires_grad_(True) for w in ws]
    Wr = [w.detach().clone().requires_grad_(True) for w in Ws]
    orr = run(sr, wr, Wr, None, True)
    sum((o.float() * gg).sum() for o, gg in zip(orr, gs, strict=False)).backward()
    se = s.clone().requires_grad_(True)
    oe = ops.heads(se, eps, ws, Ws, 2)
    sum((o.float() * gg).sum() for o, gg in zip(oe, gs, strict=False)).backward()
    for k in range(3):
        _check(f"y{k}", oe[k], orr[k], o64[k].detach())
        _check(f"dW{k}", Ws[k].grad, Wr[k].grad, W64[k].grad)
        _check(f"dw{k}", ws[k].grad, wr[k].grad, w64[k].grad)
    _check("ds", se.grad, sr.grad, s64.grad)


def _reference(v_ca, v_ll, logit, ins, b):
    """Upstream's compute_loss formulas in fp64 (v_* / logit / ins: fp64 leaves)."""
    pad, icc, sll, res, lw = b["pad"], b["icc"], b["sll"], b["res"], b["lw"].double()
    emit = pad & ~icc
    emit_m = {"bb_ca": emit, "local_latents": emit & sll}
    sup_m = {k: m & res for k, m in emit_m.items()}
    out = {}
    pred_ca = None
    for mode, v in (("bb_ca", v_ca), ("local_latents", v_ll)):
        t = b["t"][mode].double()[:, None, None]
        x1p = (b["xt"][mode].double() + (1 - t) * v) * emit_m[mode][..., None]
        if mode == "bb_ca":
            pred_ca = x1p
        sup = sup_m[mode]
        nres = sup.sum(-1).clamp(min=1)
        err = (b["x1"][mode].double() - x1p) * sup[..., None]
        w = lw * sup
        out[mode] = (err.pow(2) * w[..., None]).sum((-1, -2)) / nres / ((1 - t[:, 0, 0]) ** 2 + 1e-5)
    # sequence
    cond = b["seqc"] != b["mask_tok"]
    loss_mask = sup_m["local_latents"] & ~cond
    tgt = b["target"]
    safe = torch.where(loss_mask, tgt, torch.zeros_like(tgt))
    ce_tok = torch.nn.functional.cross_entropy(logit.reshape(-1, logit.shape[-1]), safe.reshape(-1), reduction="none").view(safe.shape)
    nv = loss_mask.sum(-1)
    snv = torch.where(nv > 0, nv, torch.ones_like(nv))
    ce = (ce_tok * loss_mask).sum(-1) / snv
    tt = b["t"]["local_latents"]
    active = ((tt >= 0.0) & (tt <= 1.0) & (nv > 0)).double()
    out["sequence_prediction"] = ce * active * 0.7
    out["sequence_prediction_ce_justlog"] = ce * active
    pred = logit.argmax(-1)
    out["sequence_prediction_accuracy_justlog"] = (((pred == tgt) & loss_mask).sum(-1) / snv) * active
    # insertion
    src = b["src"].long()
    has = (src >= 0).any(-1).double()
    key = pad & (src < 0)
    neg = float(torch.tensor(-1e9, dtype=torch.bfloat16))
    lm = ins.masked_fill(~key[:, None, :], neg)
    n = lm.shape[-1]
    cei = torch.nn.functional.cross_entropy(lm.reshape(-1, n), src.reshape(-1), reduction="none", ignore_index=-1).view(src.shape)
    un = src >= 0
    nvi = un.double().sum(-1)
    snvi = torch.where(nvi > 0, nvi, torch.ones_like(nvi))
    li = cei.sum(-1) / snvi * has
    out["insertion_prediction"] = li
    out["insertion_ce_justlog"] = li.sum() / has.sum().clamp_min(1) * torch.ones_like(li)
    out["insertion_accuracy_justlog"] = ((lm.argmax(-1) == src) & un).double().sum() / un.double().sum().clamp_min(1) * torch.ones_like(li)
    # signed volume
    supv = sup_m["bb_ca"] & (lw > 0)
    tet = b["tet"]
    bi = torch.arange(pred_ca.shape[0], device=tet.device)[:, None, None]
    has_t = tet[..., 0] >= 0
    tc = tet.clamp_min(0)
    p = pred_ca[bi, tc]
    r = b["x1"]["bb_ca"].double()[bi, tc]
    el = has_t & supv & supv[bi, tc].all(-1) & torch.isfinite(r).all((-1, -2))
    p = torch.where(el[..., None, None], p, 0.0)
    r = torch.where(el[..., None, None], r, 0.0)
    pv = p[..., :3, :] - p[..., 3:4, :]
    rv = r[..., :3, :] - r[..., 3:4, :]
    nz = torch.linalg.vector_norm(rv, dim=-1).clamp_min(0.01).prod(-1)
    refv = (rv[..., 0, :] * torch.linalg.cross(rv[..., 1, :], rv[..., 2, :])).sum(-1)
    predv = (pv[..., 0, :] * torch.linalg.cross(pv[..., 1, :], pv[..., 2, :])).sum(-1)
    nref = refv / nz
    el = el & (nref.abs() >= 0.1)
    score = refv.sign() * predv / nz
    margin = (nref.abs() * 0.5).clamp_max(0.2)
    pen = torch.relu(margin - score).square()
    out["signed_volume"] = 2.5 * torch.where(el, pen, 0.0).sum(-1) / el.sum(-1).clamp_min(1)
    return out


def test_losses():
    from foldjet_engine.kernels.rfd4_heads.cuda import ops

    g = torch.Generator(device="cuda").manual_seed(3)
    dev = "cuda"
    B, n, dl, C = 3, 48, 32, 147

    def rnd(*shape):
        return torch.randn(*shape, device=dev, generator=g)

    pad = torch.ones(B, n, dtype=torch.bool, device=dev)
    pad[1, 40:] = False
    pad[2, 30:] = False
    b = {
        "pad": pad,
        "icc": torch.rand(B, n, device=dev, generator=g) < 0.15,
        "sll": torch.rand(B, n, device=dev, generator=g) < 0.8,
        "res": torch.rand(B, n, device=dev, generator=g) < 0.9,
        "lw": 1 + 2.5 * (torch.rand(B, n, device=dev, generator=g) < 0.2).float(),
        "t": {"bb_ca": torch.rand(B, device=dev, generator=g), "local_latents": torch.rand(B, device=dev, generator=g)},
        "xt": {"bb_ca": rnd(B, n, 3), "local_latents": rnd(B, n, dl)},
        "x1": {"bb_ca": rnd(B, n, 3), "local_latents": rnd(B, n, dl)},
        "target": torch.randint(0, C, (B, n), device=dev, generator=g),
        "seqc": torch.where(torch.rand(B, n, device=dev, generator=g) < 0.3, 5, 31),
        "mask_tok": 31,
        "src": torch.full((B, n), -1, dtype=torch.int32, device=dev),
        "tet": torch.full((B, n, 4), -1, dtype=torch.int64, device=dev),
    }
    b["lw"][0, 3] = 0.0
    b["src"][0, 5] = 10; b["src"][0, 6] = 12; b["src"][2, 3] = 20; b["src"][2, 4] = 3
    for i in range(6):   # tetrahedra in example 0 and 2
        b["tet"][0, 10 + i] = torch.tensor([i, i + 20, i + 30, 10 + i])
        b["tet"][2, i] = torch.tensor([i + 6, i + 12, i + 18, i])
    for k in ("icc",):
        b[k][0, :40] = False
    b["res"][0, :40] = True
    b["sll"][0, :40] = True
    v_ca = rnd(B, n, 3).to(torch.bfloat16)
    v_ll = rnd(B, n, dl).to(torch.bfloat16)
    logit = (2 * rnd(B, n, C)).to(torch.bfloat16)
    ins = (3 * rnd(B, n, n)).to(torch.bfloat16)
    emit = (b["pad"] & ~b["icc"])
    v_ca = v_ca * emit[..., None]
    v_ll = v_ll * (emit & b["sll"])[..., None]
    logit = logit * b["pad"][..., None]
    grads = {k: torch.rand(B, device=dev, generator=g) for k in ("bb_ca", "local_latents", "sequence_prediction",
                                                                   "insertion_prediction", "signed_volume")}
    # fp64 reference
    leaves64 = [x.double().requires_grad_(True) for x in (v_ca, v_ll, logit, ins)]
    ref = _reference(*leaves64, b)
    sum((ref[k] * gg.double()).sum() for k, gg in grads.items()).backward()
    # engine
    leaves = [x.clone().requires_grad_(True) for x in (v_ca, v_ll, logit, ins)]
    fl = lambda x: x.float().contiguous()
    dense = [fl(b["xt"]["bb_ca"]), fl(b["x1"]["bb_ca"]), fl(b["xt"]["local_latents"]), fl(b["x1"]["local_latents"]),
             fl(b["t"]["bb_ca"]), fl(b["t"]["local_latents"]), b["pad"], b["icc"].contiguous(), b["sll"].contiguous(),
             b["res"].contiguous(), fl(b["lw"]), b["target"], b["seqc"].contiguous(), b["tet"]]
    spec = {"pad": b["pad"], "dense": dense, "f": [0.0, 1.0, 0.7, 2.5], "iv": [31, 1, 1], "src": b["src"]}
    l_ca, l_ll, l_seq, l_ins, l_sv, seq_ce, seq_acc, ins_ce, ins_acc = ops.losses(*leaves, spec)
    eng = {"bb_ca": l_ca, "local_latents": l_ll, "sequence_prediction": l_seq, "insertion_prediction": l_ins, "signed_volume": l_sv,
           "sequence_prediction_ce_justlog": seq_ce, "sequence_prediction_accuracy_justlog": seq_acc,
           "insertion_ce_justlog": ins_ce, "insertion_accuracy_justlog": ins_acc}
    assert ref["signed_volume"].abs().sum() > 0 and ref["insertion_prediction"].abs().sum() > 0
    for k, v in eng.items():
        torch.testing.assert_close(v.double(), ref[k].detach(), rtol=2e-4, atol=1e-5, msg=k)
    sum((eng[k] * gg).sum() for k, gg in grads.items()).backward()
    for name, le, l64 in zip(("v_ca", "v_ll", "logit", "ins"), leaves, leaves64, strict=False):
        er, _em = _err(le.grad, l64.grad)
        assert er < 1e-2, f"d{name}: rms {er:.3e} (bf16 gradients)"
