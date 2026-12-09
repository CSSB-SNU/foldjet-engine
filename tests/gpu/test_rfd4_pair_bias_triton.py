"""RFD4-Proteina's attention pair bias on one Triton pass (``kernels/rfd4_pair_bias/triton``): logits and gradients against an fp64 gold,
no worse than upstream's bf16 path, over several seeds; the training logits are fp32."""

import pytest
import torch
import torch.nn.functional as F

from foldjet_engine.kernels.rfd4_pair_bias.triton.main import pair_bias, supported

C, H = 384, 12
SEEDS = range(4)
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def upstream(z, w, W):
    x = F.rms_norm(z, (C,), w, 1e-5).to(z.dtype)  # the release's RMSNorm keeps the activation dtype
    return F.linear(x, W).permute(0, 3, 1, 2)


def case(seed, n, batch, heads=H):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    z = rnd(batch, n, n, C).bfloat16()
    return z, 1 + 0.1 * rnd(C), rnd(heads, C) / C**0.5, rnd(batch, heads, n, n)


def rms(a, gold):
    return ((a.double() - gold).pow(2).mean().sqrt() / gold.pow(2).mean().sqrt()).item()


@pytest.mark.parametrize("n, batch, heads", [(96, 1, 12), (67, 2, 12), (256, 1, 24)])
def test_training_against_fp64(n, batch, heads):
    ratios = {}
    for seed in SEEDS:
        z, w, W, dl = case(seed, n, batch, heads)
        assert supported(z, heads)
        res = {}
        for name, fn, dtype in (("gold", upstream, torch.float64), ("ref", upstream, torch.bfloat16), ("got", None, torch.bfloat16)):
            x = z.to(dtype, copy=True).requires_grad_()
            ps = [p.to(torch.float64 if name == "gold" else torch.float32, copy=True).requires_grad_() for p in (w, W)]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name == "ref"):
                y = pair_bias(x, *ps, 1e-5, True) if name == "got" else fn(x, *ps)
            if name == "got":
                assert y.dtype == torch.float32
            y.backward(dl.to(y.dtype))
            res[name] = dict(y=y.detach(), dz=x.grad, dw=ps[0].grad, dW=ps[1].grad)
        for k in res["gold"]:
            gold = res["gold"][k].double()
            ratios.setdefault(k, []).append(rms(res["got"][k], gold) / rms(res["ref"][k], gold))
    mean = {k: sum(v) / len(v) for k, v in ratios.items()}
    print({k: round(v, 3) for k, v in mean.items()})
    assert max(mean.values()) < 1.1, mean


def test_inference_logits_against_fp64():
    for seed in SEEDS:
        z, w, W, _ = case(seed, 96, 1)
        gold = upstream(z.double(), w.double(), W.double())
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref = upstream(z, w, W)
            got = pair_bias(z, w, W, 1e-5, False)
        assert got.dtype == torch.bfloat16
        assert rms(got, gold) < 1.05 * rms(ref, gold)
