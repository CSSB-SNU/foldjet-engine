"""Outputs of the ligand message backward kernel under explicit launch configs (jit function launched directly), against the PyTorch recompute.

usage: python ligand_cfg_probe.py [atoms=25] [has_x2=0]
"""

import sys

import torch
import triton

from foldjet_engine.kernels.mpnn_ligand_message.triton import main as mm
from foldjet_engine.modules.mpnn import ligand as lg

atoms = int(sys.argv[1]) if len(sys.argv) > 1 else 25
has_x2 = bool(int(sys.argv[2])) if len(sys.argv) > 2 else False
groups, W = int(sys.argv[3]) if len(sys.argv) > 3 else 64, 128
g = torch.Generator(device="cuda")
g.manual_seed(0)
r = lambda *s, sc=0.5: sc * torch.randn(*s, device="cuda", generator=g)  # noqa: E731
x1, x2 = r(groups * atoms, W).bfloat16(), r(groups * atoms, W).bfloat16() if has_x2 else torch.empty(1, device="cuda", dtype=torch.bfloat16)
base, w1, w2, b2 = r(groups, W), r(W, 384 if has_x2 else 256, sc=0.05), r(W, W, sc=0.05), r(W)
mask = (torch.rand(groups * atoms, device="cuda", generator=g) < 0.8).float()
gout = r(groups, W)

# reference: PyTorch recompute under autograd (fp32)
leaves = [t.clone().requires_grad_(True) for t in (x1.float(), base, w1, w2, b2)]
ref_out = lg._message_reduce_reference(leaves[0], x2.float().reshape(-1, W).reshape(groups, atoms, W) if has_x2 else None, leaves[1], mask.reshape(groups, atoms), leaves[2], leaves[3], leaves[4], 30.0) if False else None
x1r = x1.float().reshape(groups, atoms, W).clone().requires_grad_(True)
x2r = x2.float().reshape(groups, atoms, W).clone().requires_grad_(True) if has_x2 else None
baser = base.clone().requires_grad_(True)
out = lg._message_reduce_reference(x1r, x2r, baser, mask.reshape(groups, atoms), w1, w2, b2, 30.0)
out.backward(gout)
ref = {"dx1": x1r.grad.reshape(-1, W), "dbase": baser.grad}

programs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
gpt_pad = 16
for bm, bk, nw, ns in [(64, 32, 8, 1), (32, 32, 4, 1), (32, 16, 4, 1), (64, 64, 8, 1)]:
    dpre = torch.empty(groups * atoms, W, device="cuda", dtype=torch.bfloat16)
    dx1 = torch.empty_like(dpre)
    dx2 = torch.empty_like(dpre) if has_x2 else torch.empty(1, device="cuda", dtype=torch.bfloat16)
    dbase = torch.full((groups, W), float("nan"), device="cuda")
    dpre.fill_(float("nan")); dx1.fill_(float("nan"))
    dw2 = torch.zeros(programs, W, W, device="cuda")
    db2 = torch.zeros(programs, W, device="cuda")
    grid = (min(programs, triton.cdiv(groups, bm // atoms)),)
    mm._message_bwd_kernel.fn[grid](
        x1, x2, base, mask, w1, w2, b2, gout, dpre, dx1, dx2, dbase, dw2, db2, groups, 30.0, 0,
        M=atoms, HAS_X2=has_x2, W1_STRIDE=w1.shape[1], BLOCK_M=bm, BLOCK_K=bk, GPT_PAD=gpt_pad, num_warps=nw, num_stages=ns,
    )
    f = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()  # noqa: E731
    print(f"BM={bm} BK={bk} w={nw} s={ns}: dbase rel err {f(dbase, ref['dbase']):.3e}  dx1 rel err {f(dx1, ref['dx1']):.3e}  dbase finite {torch.isfinite(dbase).all().item()}  max|dbase| {dbase.abs().max().item():.3e}")
