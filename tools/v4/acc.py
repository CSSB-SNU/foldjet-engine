"""fp64 rms/max accuracy of the cuda MSAPairWeightedAveraging forward, ODD_TAIL on/off, at odd 64-multiples and the 128-multiples next to them."""
import copy
import sys

import torch

from foldjet_engine.kernels.integrations import pwa_train as PT
from foldjet_engine.measure import config as C
from foldjet_engine.modules.msa import MSAPairWeightedAveraging

lens = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [128, 192, 256, 320, 384, 448, 512, 576, 640]
S = int(sys.argv[2]) if len(sys.argv) > 2 else 32


def stats(a, ref):
    d = (a.double() - ref)
    return float(d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()), float(d.abs().max() / ref.abs().max())


m0 = MSAPairWeightedAveraging(d_msa=64, d_pair=128, n_head=8, d_hidden=32, p_drop=0.0).cuda().float()
C.randomize(m0, torch.Generator(device="cuda").manual_seed(0))
m = C.cast(copy.deepcopy(m0), "master")
ref_m = copy.deepcopy(m0).double()
ref_m.set_backend("pytorch")
ref_m.eval()
m.set_backend("cuda")
m.eval()
print("L odd_tail  rms_vs_fp64  max_vs_fp64")
for L in lens:
    g = torch.Generator(device="cuda").manual_seed(1)
    inp = m.make_inputs(length=L, samples=1, depth=S, dtype=torch.bfloat16, device="cuda", generator=g)
    with torch.no_grad():
        ref = ref_m(**{k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in inp.items()})
        for flag in (False, True):
            PT.ODD_TAIL = flag
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(**inp)
            r, mx = stats(out, ref)
            print(f"{L} {flag} {r:.4e} {mx:.4e}", flush=True)
