"""Hash the outputs / gradients of APB and MSAPairWeightedAveraging (cuda backend) at 128-multiples: run once per source tree, diff the json.
usage: python bitcheck.py OUT.json"""
import hashlib, json, sys, torch
from foldjet_engine.measure import config as C
from foldjet_engine.modules.attention import AttentionPairBias
from foldjet_engine.modules.msa import MSAPairWeightedAveraging

def h(t):
    return hashlib.sha1(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]

def build(mod):
    mod = mod.cuda().float(); C.randomize(mod, torch.Generator(device="cuda").manual_seed(0))
    return C.cast(mod, "master").set_backend("cuda")

def run(m, inp, train):
    m.train(train); inp = {k: (v.detach().clone().requires_grad_(train and v.is_floating_point()) if torch.is_tensor(v) else v) for k, v in inp.items()}
    torch.manual_seed(5)
    with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(**inp)
    r = [h(out)]
    if train:
        out.float().square().sum().backward()
        r += [h(v.grad) for v in inp.values() if torch.is_tensor(v) and v.grad is not None] + [h(p.grad) for p in m.parameters() if p.grad is not None]
        m.zero_grad(set_to_none=True)
    return r

res = {}
for L in (128, 256, 384, 512, 640):
    for train in (False, True):
        for name, mod, kw in (("apb16", lambda: AttentionPairBias(d_single=384, d_pair=128, n_head=16), {"depth": None}),
                              ("apb_fp", lambda: AttentionPairBias(d_single=384, d_pair=256, n_head=16), {"depth": None}),
                              ("pwa32", lambda: MSAPairWeightedAveraging(d_msa=64, d_pair=128, n_head=8, d_hidden=32, p_drop=0.15), {"depth": 64}),
                              ("pwa8", lambda: MSAPairWeightedAveraging(d_msa=128, d_pair=256, n_head=8, d_hidden=8, p_drop=0.25), {"depth": 64})):
            m = build(mod())
            inp = m.make_inputs(length=L, samples=1, dtype=torch.bfloat16, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1), **kw)
            res[f"{name}-{L}-{'train' if train else 'eval'}"] = run(m, inp, train)
json.dump(res, open(sys.argv[1], "w"), indent=1)
print("done", len(res))
