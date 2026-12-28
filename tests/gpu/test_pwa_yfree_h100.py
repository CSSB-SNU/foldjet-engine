"""PWA inference on H100 without y = LN(msa) in global memory (``pwa_train.Y_FREE_INFER``: the gate pass normalises the msa rows in its
register fragments, ``pwa_ln_rows.cuh``) against the route that writes and reloads y and against fp64, on every kernel that takes it."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.gpu]

_H100 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
needs_h100 = pytest.mark.skipif(not _H100, reason="H100 (sm_90)")

H, C, D, DZ = 8, 32, 64, 128


def _case(n: int, s: int, outlier: bool):
    from foldjet_engine.modules.msa import MSAPairWeightedAveraging

    torch.manual_seed(n + s)
    mod = MSAPairWeightedAveraging(D, DZ, H, C, backend="cuda").cuda().eval()
    with torch.no_grad():
        for name, p in mod.named_parameters():  # the zero-initialised gate / output weights would hide the update
            p.copy_(
                torch.randn_like(p) / p.shape[1] ** 0.5
                if p.dim() == 2
                else torch.randn_like(p) * 0.3 + (0.0 if name.endswith("bias") else 1.0)
            )
    msa = torch.randn(1, s, n, D, device="cuda") * 2
    if outlier:  # one large channel and a large mean: the row statistics lose the most digits there
        msa[..., 5] *= 100
        msa += 20
    pair = (torch.randn(1, n, n, DZ, device="cuda") * 2).bfloat16()
    mask = torch.ones(1, n, dtype=torch.bool, device="cuda")
    mask[:, n - 5 :] = False
    return mod, msa.bfloat16(), pair, mask


def _fp64(mod, msa, pair, mask):
    def ln(x, norm):
        x = x.double()
        y = (x - x.mean(-1, keepdim=True)) * (x.var(-1, unbiased=False, keepdim=True) + norm.eps).rsqrt() * norm.weight.double()
        return y if getattr(norm, "bias", None) is None else y + norm.bias.double()

    w = (ln(pair[0], mod.ln_pair) @ mod.to_bias.weight.double().T).masked_fill(~mask[0][None, :, None], float("-inf")).softmax(1)
    out = []
    for m in msa[0].split(32):
        y = ln(m, mod.ln_msa)
        v = (y @ mod.to_value.weight.double().T).unflatten(-1, (H, C))
        o = torch.einsum("ijh,sjhc->sihc", w, v).flatten(-2) * torch.sigmoid(y @ mod.to_gate.weight.double().T)
        out.append(m.double() + o @ mod.to_out.weight.double().T)
    return torch.cat(out)


@needs_h100
@pytest.mark.parametrize("outlier", [False, True])
@pytest.mark.parametrize(
    ("n", "s", "kernel"),
    [
        (64, 1024, "fwd64"),
        (128, 64, "fwd3"),
        (256, 384, "fwd3"),
        (256, 6, "fwd3"),
        (320, 128, "fwd64"),
        (448, 384, "fwd64"),
        (512, 384, "gate64"),
        (576, 64, "gate64"),
        (768, 128, "gate64"),
    ],
)
def test_yfree_matches_fp64(n: int, s: int, kernel: str, outlier: bool, monkeypatch) -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k(True)
    assert P._y_free(k, n, s)
    route = "fwd64" if P._native64(k, n, s) else "gate64" if P._gate64(k, n, s) else "fwd3"
    assert route == kernel
    mod, msa, pair, mask = _case(n, s, outlier)

    def run():
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            return mod(msa, pair, mask)[0]

    new = run().clone()
    monkeypatch.setattr(P, "Y_FREE_INFER", False)
    base = run().clone()
    monkeypatch.setattr(P, "Y_FREE_INFER", True)
    # the row statistics add in another order: only rare roundings to the neighbouring bf16 value may differ
    assert float((new != base).double().mean()) < 1e-3
    ref = _fp64(mod, msa, pair, mask)
    err_new, err_base = ((x.double() - ref).norm() / ref.norm() for x in (new, base))
    max_new, max_base = ((x.double() - ref).abs().max() for x in (new, base))
    print(
        f"L{n} S{s} {kernel} outlier {outlier}: rel rms {float(err_new):.5e} (y written {float(err_base):.5e}) max {float(max_new):.3e} ({float(max_base):.3e})"
    )
    assert err_new <= err_base * 1.001
    assert max_new <= max_base * 1.1
    # a graph replay repeats the eager call
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        out = run()
    for _ in range(3):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, new)


@needs_h100
def test_routes_that_keep_y() -> None:
    from foldjet_engine.kernels.integrations import pwa_train as P

    k = P._k(True)
    assert not P._y_free(k, 192, 64)  # pwa_fwd_odd reads y
    assert not P._y_free(k, 512, 6)  # S % 4: pwa_gateout reads y
    assert not P._y_free(k, 64, 384)  # slower there
